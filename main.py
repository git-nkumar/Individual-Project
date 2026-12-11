from __future__ import annotations

from src.generator import generate_synthetic_problem
from src.models import PolicyPreset
from src.solvers.cp_sat import CPSATSolver
from src.solvers.sa import SimulatedAnnealingSolver


def run_policy_benchmark() -> None:
    """Experiment 1: Compares solvers across the three admin policy presets."""
    solvers = [CPSATSolver(), SimulatedAnnealingSolver(seed=42, cooling_rate=0.9995)]

    print("\n=== EXPERIMENT 1: POLICY PRESET CALIBRATION (12 Participants, 10 Meetings) ===")
    print("=" * 84)
    print(f"{'Policy Preset':<16} | {'Solver':<32} | {'Time(ms)':>8} | {'Util':>6} | {'Fair':>6} | {'Obj':>6}")
    print("=" * 84)

    for preset in PolicyPreset:
        problem = generate_synthetic_problem(
            num_participants=12,
            num_meetings=10,
            days=5,
            preset=preset,
            seed=42,
        )
        for solver in solvers:
            limit = 10.0 if isinstance(solver, CPSATSolver) else 5.0
            sol = solver.solve(problem, time_limit_sec=limit)
            print(
                f"{preset.value:<16} | {sol.solver_name:<32} | {sol.solve_time_ms:>8.2f} | "
                f"{sol.total_utility:>6.4f} | {sol.min_participant_fairness:>6.4f} | {sol.weighted_objective:>6.4f}"
            )
    print("=" * 84)


def run_scalability_benchmark() -> None:
    """Experiment 2: Stress-tests solver runtime and feasibility up to 100 meetings."""
    solvers = [CPSATSolver(), SimulatedAnnealingSolver(seed=42, cooling_rate=0.9995)]
    scenarios = [
        ("Small (12p, 10m)", 12, 10),
        ("Medium (20p, 20m)", 20, 20),
        ("Large (30p, 35m)", 30, 35),
        ("XL (35p, 40m)", 35, 40),
        ("XXL (45p, 50m)", 45, 50),
        ("Heavy (65p, 75m)", 65, 75),
        ("Stress (85p, 100m)", 85, 100),
    ]

    print("\n=== EXPERIMENT 2: SCALABILITY STRESS TEST (Balanced Preset, 5-Day Horizon) ===")
    print("=" * 92)
    print(
        f"{'Batch Size':<18} | {'Solver':<32} | {'Feas':<5} | {'Time(ms)':>8} | {'Util':>6} | {'Fair':>6} | {'Obj':>6}"
    )
    print("=" * 92)

    for label, num_p, num_m in scenarios:
        problem = generate_synthetic_problem(
            num_participants=num_p,
            num_meetings=num_m,
            days=5,
            preset=PolicyPreset.BALANCED,
            seed=42,
        )
        for solver in solvers:
            limit = 10.0 if isinstance(solver, CPSATSolver) else 5.0
            sol = solver.solve(problem, time_limit_sec=limit)
            print(
                f"{label:<18} | {sol.solver_name:<32} | {str(sol.is_feasible):<5} | "
                f"{sol.solve_time_ms:>8.2f} | {sol.total_utility:>6.4f} | "
                f"{sol.min_participant_fairness:>6.4f} | {sol.weighted_objective:>6.4f}"
            )
    print("=" * 92)


if __name__ == "__main__":
    run_policy_benchmark()
    run_scalability_benchmark()