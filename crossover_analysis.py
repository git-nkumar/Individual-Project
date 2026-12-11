from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

from src.generator import generate_synthetic_problem
from src.models import PolicyPreset
from src.solvers.cp_sat import CPSATSolver
from src.solvers.sa import SimulatedAnnealingSolver


@dataclass
class BatchSweepRecord:
    num_participants: int
    num_meetings: int
    # Keyed by config label -> (avg_time_ms, avg_objective, all_feasible)
    metrics: Dict[str, Tuple[float, float, bool]]
    # Keyed by SA config label -> (avg_gap_pct_vs_best_cp, is_acceptable)
    sa_quality: Dict[str, Tuple[float, bool]]
    recommended_config: str


def run_dense_multi_seed_sweep(
    max_acceptable_gap_pct: float = 5.0,
    cp_timeouts: Tuple[float, float] = (5.0, 10.0),
    sa_coolings: Tuple[float, float] = (0.995, 0.9995),
    sa_timeouts: Tuple[float, float] = (2.0, 5.0),
    seeds: Tuple[int, ...] = (42, 100, 2026),
) -> List[BatchSweepRecord]:
    """
    Evaluates 19 batch sizes (10 to 100 meetings in steps of 5) averaged across
    multiple random seeds to eliminate single-seed noise and locate exact switch points.
    """
    meeting_counts = list(range(10, 105, 5))  # 10, 15, 20, ..., 100 (19 points)
    grid = [(max(12, int(round(m * 0.85))), m) for m in meeting_counts]

    cp_labels = [f"CP-SAT ({t:.0f}s)" for t in cp_timeouts]
    sa_configs = [
        (f"SA (c={c}, t={t:.0f}s)", c, t)
        for c in sa_coolings
        for t in sa_timeouts
    ]

    records: List[BatchSweepRecord] = []

    print("=" * 112)
    print(
        f"{'Batch':<10} | {'Best CP Obj':>11} | {'CP(5s) ms':>9} | "
        f"{'Fastest Acceptable SA (<= ' + str(max_acceptable_gap_pct) + '% gap)':<42} | {'Optimal Choice'}"
    )
    print("=" * 112)

    for num_p, num_m in grid:
        # Accumulators across seeds
        time_acc: Dict[str, List[float]] = {lbl: [] for lbl in cp_labels + [x[0] for x in sa_configs]}
        obj_acc: Dict[str, List[float]] = {lbl: [] for lbl in cp_labels + [x[0] for x in sa_configs]}
        feas_acc: Dict[str, List[bool]] = {lbl: [] for lbl in cp_labels + [x[0] for x in sa_configs]}

        for s in seeds:
            problem = generate_synthetic_problem(
                num_participants=num_p,
                num_meetings=num_m,
                days=5,
                preset=PolicyPreset.BALANCED,
                seed=s,
            )

            for label, t_lim in zip(cp_labels, cp_timeouts):
                sol = CPSATSolver().solve(problem, time_limit_sec=t_lim)
                time_acc[label].append(sol.solve_time_ms)
                obj_acc[label].append(sol.weighted_objective)
                feas_acc[label].append(sol.is_feasible)

            for label, cool, t_lim in sa_configs:
                sol = SimulatedAnnealingSolver(seed=s, cooling_rate=cool).solve(
                    problem, time_limit_sec=t_lim
                )
                time_acc[label].append(sol.solve_time_ms)
                obj_acc[label].append(sol.weighted_objective)
                feas_acc[label].append(sol.is_feasible)

        metrics: Dict[str, Tuple[float, float, bool]] = {}
        for lbl in time_acc:
            avg_t = sum(time_acc[lbl]) / len(seeds)
            avg_o = sum(obj_acc[lbl]) / len(seeds)
            all_f = all(feas_acc[lbl])
            metrics[lbl] = (avg_t, avg_o, all_f)

        best_cp_label = max(cp_labels, key=lambda lbl: metrics[lbl][1])
        best_cp_obj = metrics[best_cp_label][1]
        cp5_time = metrics[cp_labels[0]][0]

        sa_quality: Dict[str, Tuple[float, bool]] = {}
        acceptable_candidates: List[Tuple[float, str]] = []

        for label, _, _ in sa_configs:
            sa_t, sa_o, sa_f = metrics[label]
            gap_pct = (
                ((best_cp_obj - sa_o) / best_cp_obj) * 100.0
                if best_cp_obj > 0
                else 0.0
            )
            is_acc = sa_f and (gap_pct <= max_acceptable_gap_pct)
            sa_quality[label] = (round(gap_pct, 2), is_acc)

            if is_acc:
                acceptable_candidates.append((sa_t, label))

        # Determine Pareto-optimal choice (minimize time subject to <= max_acceptable_gap_pct)
        valid_pool: List[Tuple[float, str]] = []
        for lbl in cp_labels:
            cp_t, cp_o, cp_f = metrics[lbl]
            cp_gap = ((best_cp_obj - cp_o) / best_cp_obj) * 100.0 if best_cp_obj > 0 else 0.0
            if cp_f and cp_gap <= max_acceptable_gap_pct:
                valid_pool.append((cp_t, lbl))
        valid_pool.extend(acceptable_candidates)
        valid_pool.sort(key=lambda x: x[0])

        recommended = valid_pool[0][1] if valid_pool else best_cp_label

        if acceptable_candidates:
            acceptable_candidates.sort(key=lambda x: x[0])
            best_sa_time, best_sa_label = acceptable_candidates[0]
            best_sa_gap = sa_quality[best_sa_label][0]
            sa_summary = f"{best_sa_label} [{best_sa_time:.0f}ms, gap {best_sa_gap:.2f}%]"
        else:
            sa_summary = "None within threshold"

        rec = BatchSweepRecord(
            num_participants=num_p,
            num_meetings=num_m,
            metrics=metrics,
            sa_quality=sa_quality,
            recommended_config=recommended,
        )
        records.append(rec)

        print(
            f"{f'{num_p}p/{num_m}m':<10} | {best_cp_obj:>11.4f} | {cp5_time:>7.0f}ms | "
            f"{sa_summary:<42} | {recommended}"
        )

    print("=" * 112)
    return records


def save_csv_and_plot(
    records: List[BatchSweepRecord],
    max_acceptable_gap_pct: float = 5.0,
    cp_timeouts: Tuple[float, float] = (5.0, 10.0),
    sa_coolings: Tuple[float, float] = (0.995, 0.9995),
    sa_timeouts: Tuple[float, float] = (2.0, 5.0),
) -> None:
    """Exports the 19-point multi-seed sweep to CSV and renders a high-resolution chart."""
    cp_labels = [f"CP-SAT ({t:.0f}s)" for t in cp_timeouts]
    sa_labels = [f"SA (c={c}, t={t:.0f}s)" for c in sa_coolings for t in sa_timeouts]
    all_labels = cp_labels + sa_labels

    with open("crossover_dense_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["participants", "meetings", "recommended_config"]
        for lbl in all_labels:
            header.extend([f"{lbl}_time_ms", f"{lbl}_obj"])
        for lbl in sa_labels:
            header.extend([f"{lbl}_gap_pct", f"{lbl}_accepted"])
        writer.writerow(header)

        for r in records:
            row = [r.num_participants, r.num_meetings, r.recommended_config]
            for lbl in all_labels:
                t_ms, obj, _ = r.metrics[lbl]
                row.extend([round(t_ms, 2), round(obj, 4)])
            for lbl in sa_labels:
                gap, acc = r.sa_quality[lbl]
                row.extend([gap, acc])
            writer.writerow(row)

    meetings = [r.num_meetings for r in records]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9.5), sharex=True)

    cp_styles = [
        {"color": "#1f77b4", "linestyle": "-", "marker": "o"},
        {"color": "#0b3c5d", "linestyle": "--", "marker": "D"},
    ]
    sa_styles = [
        {"color": "#ff7f0e", "linestyle": "-", "marker": "s"},
        {"color": "#d62728", "linestyle": ":", "marker": "^"},
        {"color": "#2ca02c", "linestyle": "-", "marker": "P"},
        {"color": "#9467bd", "linestyle": "-.", "marker": "X"},
    ]

    # --- Top Panel: Solve Time (ms) ---
    for lbl, st in zip(cp_labels, cp_styles):
        times = [r.metrics[lbl][0] for r in records]
        ax1.plot(meetings, times, label=lbl, linewidth=2.2, **st)

    for lbl, st in zip(sa_labels, sa_styles):
        times = [r.metrics[lbl][0] for r in records]
        ax1.plot(meetings, times, label=lbl, linewidth=1.8, **st)

    ax1.set_ylabel("Mean Solve Time (ms)")
    ax1.set_title("Dense 19-Point Multi-Seed Solver Sweep (10 to 100 Meetings)")
    ax1.set_xticks(meetings)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(ncol=2, fontsize=9)

    # --- Bottom Panel: Weighted Objective + Acceptance Filter ---
    best_cp_objs = [max(r.metrics[lbl][1] for lbl in cp_labels) for r in records]
    threshold_objs = [obj * (1.0 - max_acceptable_gap_pct / 100.0) for obj in best_cp_objs]

    ax2.fill_between(
        meetings,
        threshold_objs,
        best_cp_objs,
        color="#1f77b4",
        alpha=0.12,
        label=f"Accepted Band (<= {max_acceptable_gap_pct:.0f}% gap vs Best CP-SAT)",
    )

    for lbl, st in zip(cp_labels, cp_styles):
        objs = [r.metrics[lbl][1] for r in records]
        ax2.plot(meetings, objs, label=lbl, linewidth=2.2, **st)

    for lbl, st in zip(sa_labels, sa_styles):
        objs = [r.metrics[lbl][1] for r in records]
        ax2.plot(meetings, objs, color=st["color"], linestyle=st["linestyle"], alpha=0.55, linewidth=1.5)

        acc_x = [r.num_meetings for r in records if r.sa_quality[lbl][1]]
        acc_y = [r.metrics[lbl][1] for r in records if r.sa_quality[lbl][1]]
        rej_x = [r.num_meetings for r in records if not r.sa_quality[lbl][1]]
        rej_y = [r.metrics[lbl][1] for r in records if not r.sa_quality[lbl][1]]

        ax2.scatter(acc_x, acc_y, color=st["color"], marker=st["marker"], s=55, zorder=5, label=f"{lbl} [Accepted]")
        if rej_x:
            ax2.scatter(
                rej_x, rej_y, facecolors="none", edgecolors=st["color"],
                marker=st["marker"], s=55, linewidths=1.5, zorder=5
            )

    ax2.set_xlabel("Batch Size (Number of Meetings)")
    ax2.set_ylabel("Mean Weighted Objective [0.0 - 1.0]")
    ax2.set_xticks(meetings)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(ncol=2, fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig("crossover_dense_plot.png", dpi=220)
    print("\nSaved 'crossover_dense_results.csv' and 'crossover_dense_plot.png'.")


if __name__ == "__main__":
    GAP_THRESHOLD_PCT = 5.0
    # Use seeds=(42,) for a fast ~2-min run, or seeds=(42, 100, 2026) for smoothed 3-seed averages (~6 mins)
    records = run_dense_multi_seed_sweep(
        max_acceptable_gap_pct=GAP_THRESHOLD_PCT,
        seeds=(42, 100, 2026),
    )
    save_csv_and_plot(records, max_acceptable_gap_pct=GAP_THRESHOLD_PCT)