from __future__ import annotations

from src.generator import generate_synthetic_problem
from src.models import MeetingAssignment
from src.solvers.cp_sat import CPSATSolver
from src.solvers.sa import SimulatedAnnealingSolver
from src.validator import validate_hard_constraints


def test_detects_double_booking() -> None:
    problem = generate_synthetic_problem(num_participants=6, num_meetings=4, seed=10)
    # Find two meetings sharing at least one mandatory participant
    m0 = problem.meetings[0]
    m1 = next(
        m for m in problem.meetings[1:]
        if set(m.mandatory_participants) & set(m0.mandatory_participants)
    )
    valid_slots = CPSATSolver().get_valid_start_slots(problem, m0)
    shared_slot = next(
        t for t in valid_slots if t in CPSATSolver().get_valid_start_slots(problem, m1)
    )

    # Assign all meetings validly, then force m0 and m1 onto the exact same slot
    base_sol = CPSATSolver().solve(problem)
    bad_assignments = [
        MeetingAssignment(meeting_id=a.meeting_id, start_slot=shared_slot)
        if a.meeting_id in (m0.meeting_id, m1.meeting_id)
        else a
        for a in base_sol.assignments
    ]
    is_valid, violations = validate_hard_constraints(problem, bad_assignments)
    assert not is_valid
    assert any("Double-booking" in v for v in violations)


def test_detects_day_boundary_wrap() -> None:
    problem = generate_synthetic_problem(num_participants=4, num_meetings=2, seed=7)
    # Slot 31 is 16:45 on Day 1; a >=2-slot meeting starting at 31 wraps into Day 2
    bad_assignments = [
        MeetingAssignment(meeting_id=m.meeting_id, start_slot=31)
        for m in problem.meetings
    ]
    is_valid, violations = validate_hard_constraints(problem, bad_assignments)
    assert not is_valid
    assert any("wraps across a day boundary" in v for v in violations)


def test_solvers_satisfy_all_constraints_and_exact_dominates() -> None:
    problem = generate_synthetic_problem(num_participants=10, num_meetings=8, seed=42)
    cp_sol = CPSATSolver().solve(problem, time_limit_sec=5.0)
    sa_sol = SimulatedAnnealingSolver(seed=42).solve(problem, time_limit_sec=2.0)

    assert cp_sol.is_feasible
    assert sa_sol.is_feasible
    assert cp_sol.weighted_objective >= sa_sol.weighted_objective