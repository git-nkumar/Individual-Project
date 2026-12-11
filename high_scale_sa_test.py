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
class HighScaleRecord:
    num_participants: int
    num_meetings: int
    metrics: Dict[str, Tuple[float, float, bool]]
    sa_quality: Dict[str, Tuple[float, bool]]
    recommended_config: str


def run_high_scale_sa_sweep(
    max_acceptable_gap_pct: float = 5.0,
    seeds: Tuple[int, ...] = (42, 100, 2026),
) -> List[HighScaleRecord]:
    """
    Tests whether slower-cooling SA (c=0.9998) with 7s-8s budgets stays within <=5%
    of CP-SAT (10s) on heavy batches (50 to 100 meetings) while remaining faster.
    """
    meeting_counts = [50, 60, 70, 80, 90, 100]
    grid = [(max(12, int(round(m * 0.85))), m) for m in meeting_counts]

    cp_configs = [
        ("CP-SAT (5s)", 5.0),
        ("CP-SAT (10s)", 10.0),
    ]
    sa_configs = [
        ("SA (c=0.9995, t=5s)", 0.9995, 5.0),
        ("SA (c=0.9998, t=7s)", 0.9998, 7.0),
        ("SA (c=0.9998, t=8s)", 0.9998, 8.0),
    ]

    cp_labels = [x[0] for x in cp_configs]
    sa_labels = [x[0] for x in sa_configs]
    all_labels = cp_labels + sa_labels

    records: List[HighScaleRecord] = []

    print("=" * 112)
    print(
        f"{'Batch':<10} | {'CP(10s) Obj':>11} | {'CP(10s) ms':>10} | "
        f"{'Fastest Acceptable SA (<= ' + str(max_acceptable_gap_pct) + '% gap)':<44} | {'Winner'}"
    )
    print("=" * 112)

    for num_p, num_m in grid:
        time_acc: Dict[str, List[float]] = {lbl: [] for lbl in all_labels}
        obj_acc: Dict[str, List[float]] = {lbl: [] for lbl in all_labels}
        feas_acc: Dict[str, List[bool]] = {lbl: [] for lbl in all_labels}

        for s in seeds:
            problem = generate_synthetic_problem(
                num_participants=num_p,
                num_meetings=num_m,
                days=5,
                preset=PolicyPreset.BALANCED,
                seed=s,
            )

            for label, t_lim in cp_configs:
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

        metrics: Dict[str, Tuple[float, float, bool]] = {
            lbl: (
                sum(time_acc[lbl]) / len(seeds),
                sum(obj_acc[lbl]) / len(seeds),
                all(feas_acc[lbl]),
            )
            for lbl in all_labels
        }

        best_cp_label = max(cp_labels, key=lambda lbl: metrics[lbl][1])
        best_cp_obj = metrics[best_cp_label][1]
        cp10_time = metrics["CP-SAT (10s)"][0]

        sa_quality: Dict[str, Tuple[float, bool]] = {}
        acceptable_candidates: List[Tuple[float, str]] = []

        for label in sa_labels:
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

        valid_pool: List[Tuple[float, str]] = []
        for lbl in cp_labels:
            cp_t, cp_o, cp_f = metrics[lbl]
            cp_gap = ((best_cp_obj - cp_o) / best_cp_obj) * 100.0 if best_cp_obj > 0 else 0.0
            if cp_f and cp_gap <= max_acceptable_gap_pct:
                valid_pool.append((cp_t, lbl))
        valid_pool.extend(acceptable_candidates)
        valid_pool.sort(key=lambda x: x[0])

        winner = valid_pool[0][1] if valid_pool else best_cp_label

        if acceptable_candidates:
            acceptable_candidates.sort(key=lambda x: x[0])
            best_sa_t, best_sa_lbl = acceptable_candidates[0]
            best_sa_gap = sa_quality[best_sa_lbl][0]
            sa_summary = f"{best_sa_lbl} [{best_sa_t:.0f}ms, gap {best_sa_gap:.2f}%]"
        else:
            sa_summary = "None within 5% gap"

        records.append(
            HighScaleRecord(
                num_participants=num_p,
                num_meetings=num_m,
                metrics=metrics,
                sa_quality=sa_quality,
                recommended_config=winner,
            )
        )

        print(
            f"{f'{num_p}p/{num_m}m':<10} | {best_cp_obj:>11.4f} | {cp10_time:>8.0f}ms | "
            f"{sa_summary:<44} | {winner}"
        )

    print("=" * 112)
    return records


def save_csv_and_plot(
    records: List[HighScaleRecord],
    max_acceptable_gap_pct: float = 5.0,
) -> None:
    cp_labels = ["CP-SAT (5s)", "CP-SAT (10s)"]
    sa_labels = ["SA (c=0.9995, t=5s)", "SA (c=0.9998, t=7s)", "SA (c=0.9998, t=8s)"]
    all_labels = cp_labels + sa_labels

    with open("high_scale_sa_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["participants", "meetings", "winner"]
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
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)

    styles = {
        "CP-SAT (5s)": {"color": "#1f77b4", "linestyle": "-", "marker": "o"},
        "CP-SAT (10s)": {"color": "#0b3c5d", "linestyle": "--", "marker": "D"},
        "SA (c=0.9995, t=5s)": {"color": "#9467bd", "linestyle": "-.", "marker": "X"},
        "SA (c=0.9998, t=7s)": {"color": "#2ca02c", "linestyle": "-", "marker": "P"},
        "SA (c=0.9998, t=8s)": {"color": "#ff7f0e", "linestyle": "--", "marker": "s"},
    }

    for lbl in all_labels:
        times = [r.metrics[lbl][0] for r in records]
        ax1.plot(meetings, times, label=lbl, linewidth=2.0, **styles[lbl])

    ax1.set_ylabel("Mean Solve Time (ms)")
    ax1.set_title("High-Scale Solver Comparison (50 to 100 Meetings): Can Slow-Cooling SA Beat CP-SAT (10s)?")
    ax1.set_xticks(meetings)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(ncol=2, fontsize=9)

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

    for lbl in cp_labels:
        objs = [r.metrics[lbl][1] for r in records]
        ax2.plot(meetings, objs, label=lbl, linewidth=2.2, **styles[lbl])

    for lbl in sa_labels:
        st = styles[lbl]
        objs = [r.metrics[lbl][1] for r in records]
        ax2.plot(meetings, objs, color=st["color"], linestyle=st["linestyle"], alpha=0.55, linewidth=1.6)

        acc_x = [r.num_meetings for r in records if r.sa_quality[lbl][1]]
        acc_y = [r.metrics[lbl][1] for r in records if r.sa_quality[lbl][1]]
        rej_x = [r.num_meetings for r in records if not r.sa_quality[lbl][1]]
        rej_y = [r.metrics[lbl][1] for r in records if not r.sa_quality[lbl][1]]

        ax2.scatter(acc_x, acc_y, color=st["color"], marker=st["marker"], s=65, zorder=5, label=f"{lbl} [Accepted]")
        if rej_x:
            ax2.scatter(
                rej_x, rej_y, facecolors="none", edgecolors=st["color"],
                marker=st["marker"], s=65, linewidths=1.5, zorder=5
            )

    ax2.set_xlabel("Batch Size (Number of Meetings)")
    ax2.set_ylabel("Mean Weighted Objective [0.0 - 1.0]")
    ax2.set_xticks(meetings)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(ncol=2, fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig("high_scale_sa_plot.png", dpi=220)
    print("\nSaved 'high_scale_sa_results.csv' and 'high_scale_sa_plot.png'.")


if __name__ == "__main__":
    records = run_high_scale_sa_sweep(max_acceptable_gap_pct=5.0, seeds=(42, 100, 2026))
    save_csv_and_plot(records, max_acceptable_gap_pct=5.0)