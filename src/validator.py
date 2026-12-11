from __future__ import annotations

from typing import Dict, List, Tuple
from src.models import (
    Meeting,
    MeetingAssignment,
    ScheduleSolution,
    SchedulingProblem,
)


def validate_hard_constraints(
    problem: SchedulingProblem,
    assignments: List[MeetingAssignment],
) -> Tuple[bool, List[str]]:
    """
    Checks all hard constraints independently of any solver.
    Returns (is_valid, list_of_violation_messages).
    """
    violations: List[str] = []
    horizon = problem.horizon
    slots_per_day = horizon.slots_per_day
    total_slots = horizon.total_slots

    participant_map = {p.participant_id: p for p in problem.participants}
    assignment_map: Dict[str, MeetingAssignment] = {a.meeting_id: a for a in assignments}

    # Track each participant's booked intervals: pid -> list of (start, end, meeting_id)
    booked_intervals: Dict[str, List[Tuple[int, int, str]]] = {
        p.participant_id: [] for p in problem.participants
    }

    for meeting in problem.meetings:
        assign = assignment_map.get(meeting.meeting_id)
        if assign is None or assign.start_slot is None:
            violations.append(f"Meeting {meeting.meeting_id} is unscheduled.")
            continue

        start = assign.start_slot
        end = start + meeting.duration_slots

        # Rule 1: Horizon bounds
        if start < 0 or end > total_slots:
            violations.append(
                f"Meeting {meeting.meeting_id} [{start}, {end}) exceeds horizon [0, {total_slots})."
            )
            continue

        # Rule 2: No day-boundary wrap-around
        slot_in_day = start % slots_per_day
        if slot_in_day + meeting.duration_slots > slots_per_day:
            violations.append(
                f"Meeting {meeting.meeting_id} wraps across a day boundary at slot {start}."
            )
            continue

        # Rule 3 & 4: Check every mandatory participant's availability & overlaps
        for pid in meeting.mandatory_participants:
            participant = participant_map[pid]

            # Rule 3: Hard availability check across [start, end)
            if not all(participant.availability[start:end]):
                violations.append(
                    f"Participant {pid} is unavailable for {meeting.meeting_id} in [{start}, {end})."
                )

            # Rule 4: Half-open overlap check against already-booked meetings for pid
            for prev_start, prev_end, prev_mid in booked_intervals[pid]:
                if start < prev_end and prev_start < end:
                    violations.append(
                        f"Double-booking for {pid}: {meeting.meeting_id} [{start}, {end}) "
                        f"overlaps with {prev_mid} [{prev_start}, {prev_end})."
                    )

            booked_intervals[pid].append((start, end, meeting.meeting_id))

    return len(violations) == 0, violations


def evaluate_schedule(
    problem: SchedulingProblem,
    solver_name: str,
    solve_time_ms: float,
    assignments: List[MeetingAssignment],
) -> ScheduleSolution:
    """
    Validates hard constraints and computes normalized utility, Rawlsian max-min
    fairness, and the combined weighted objective.
    """
    is_valid, _violations = validate_hard_constraints(problem, assignments)

    # Format human-readable start times on each assignment
    formatted_assignments: List[MeetingAssignment] = []
    meeting_map = {m.meeting_id: m for m in problem.meetings}
    for assign in assignments:
        if assign.start_slot is not None:
            meeting = meeting_map[assign.meeting_id]
            formatted_assignments.append(
                MeetingAssignment(
                    meeting_id=assign.meeting_id,
                    start_slot=assign.start_slot,
                    end_slot=assign.start_slot + meeting.duration_slots,
                    formatted_time=problem.horizon.format_slot(assign.start_slot),
                )
            )
        else:
            formatted_assignments.append(assign)

    if not is_valid:
        return ScheduleSolution(
            solver_name=solver_name,
            is_feasible=False,
            solve_time_ms=round(solve_time_ms, 2),
            assignments=formatted_assignments,
        )

    participant_map = {p.participant_id: p for p in problem.participants}
    assignment_map = {a.meeting_id: a for a in formatted_assignments}

    # Track normalized [0, 1] slot scores earned by each participant
    participant_scores: Dict[str, List[float]] = {
        p.participant_id: [] for p in problem.participants
    }

    weighted_meeting_sum = 0.0
    total_priority_weight = 0.0

    for meeting in problem.meetings:
        assign = assignment_map[meeting.meeting_id]
        start = assign.start_slot
        assert start is not None
        end = start + meeting.duration_slots

        meeting_norm_scores: List[float] = []
        for pid in meeting.mandatory_participants:
            prefs = participant_map[pid].preferences[start:end]
            # Normalize each [-5, +5] slot score into [0.0, 1.0]
            norm_slots = [(score + 5) / 10.0 for score in prefs]
            participant_scores[pid].extend(norm_slots)
            meeting_norm_scores.extend(norm_slots)

        avg_meeting_sat = sum(meeting_norm_scores) / len(meeting_norm_scores)
        weighted_meeting_sum += meeting.priority * avg_meeting_sat
        total_priority_weight += meeting.priority

    total_utility = (
        weighted_meeting_sum / total_priority_weight if total_priority_weight > 0 else 1.0
    )

    # Per-participant average satisfaction -> take minimum for Rawlsian fairness
    per_participant_sat = [
        (sum(scores) / len(scores)) if len(scores) > 0 else 1.0
        for scores in participant_scores.values()
    ]
    min_fairness = min(per_participant_sat) if per_participant_sat else 1.0

    weights = problem.weights
    weighted_obj = (
        weights.alpha_utility * total_utility + weights.beta_fairness * min_fairness
    )

    return ScheduleSolution(
        solver_name=solver_name,
        is_feasible=True,
        solve_time_ms=round(solve_time_ms, 2),
        assignments=formatted_assignments,
        total_utility=round(total_utility, 4),
        min_participant_fairness=round(min_fairness, 4),
        weighted_objective=round(weighted_obj, 4),
    )