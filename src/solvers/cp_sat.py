from __future__ import annotations

import time
from typing import Dict, List, Tuple
from ortools.sat.python import cp_model

from src.models import MeetingAssignment, ScheduleSolution, SchedulingProblem
from src.solvers.base import BaseSolver
from src.validator import evaluate_schedule


class CPSATSolver(BaseSolver):
    """Exact Constraint Programming solver using Google OR-Tools CP-SAT."""

    @property
    def name(self) -> str:
        return "OR-Tools CP-SAT (Exact)"

    def solve(self, problem: SchedulingProblem, time_limit_sec: float = 5.0) -> ScheduleSolution:
        start_time = time.perf_counter()
        model = cp_model.CpModel()

        # 1. Pre-compute valid start slots for every meeting
        valid_slots_by_meeting: Dict[str, List[int]] = {}
        for meeting in problem.meetings:
            valid = self.get_valid_start_slots(problem, meeting)
            if not valid:
                # Immediately infeasible if any meeting has 0 valid start slots
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                empty = [MeetingAssignment(meeting_id=m.meeting_id) for m in problem.meetings]
                return evaluate_schedule(problem, self.name, elapsed_ms, empty)
            valid_slots_by_meeting[meeting.meeting_id] = valid

        # 2. Decision variables: x[(meeting_id, start_slot)] in {0, 1}
        x: Dict[Tuple[str, int], cp_model.IntVar] = {}
        for meeting in problem.meetings:
            mid = meeting.meeting_id
            for t in valid_slots_by_meeting[mid]:
                x[(mid, t)] = model.NewBoolVar(f"x_{mid}_{t}")

            # Hard Constraint A: Each meeting must be assigned to exactly one start slot
            model.AddExactlyOne(x[(mid, t)] for t in valid_slots_by_meeting[mid])

        # Hard Constraint B: No double-booking for any participant at any slot s
        total_slots = problem.horizon.total_slots
        for participant in problem.participants:
            pid = participant.participant_id
            p_meetings = [
                m for m in problem.meetings if pid in m.mandatory_participants
            ]
            if len(p_meetings) <= 1:
                continue

            for s in range(total_slots):
                active_vars_at_s = []
                for m in p_meetings:
                    for t in valid_slots_by_meeting[m.meeting_id]:
                        if t <= s < t + m.duration_slots:
                            active_vars_at_s.append(x[(m.meeting_id, t)])
                if len(active_vars_at_s) > 1:
                    model.AddAtMostOne(active_vars_at_s)

        # 3. Objective Function (scaled by SCALE = 10,000 for integer arithmetic)
        SCALE = 10_000
        participant_map = {p.participant_id: p for p in problem.participants}

        participant_terms: Dict[str, List[Tuple[cp_model.IntVar, int, int]]] = {
            p.participant_id: [] for p in problem.participants
        }
        utility_terms = []
        total_priority = sum(m.priority for m in problem.meetings) or 1

        for meeting in problem.meetings:
            mid = meeting.meeting_id
            dur = meeting.duration_slots
            num_att = len(meeting.mandatory_participants)

            for t in valid_slots_by_meeting[mid]:
                var = x[(mid, t)]
                meeting_slot_sum = 0

                for pid in meeting.mandatory_participants:
                    prefs = participant_map[pid].preferences[t : t + dur]
                    p_sum_scaled = sum(int(round(((sc + 5) / 10.0) * SCALE)) for sc in prefs)
                    meeting_slot_sum += p_sum_scaled
                    participant_terms[pid].append((var, p_sum_scaled, dur))

                avg_meeting_scaled = meeting_slot_sum // (dur * num_att)
                weighted_contrib = (meeting.priority * avg_meeting_scaled) // total_priority
                utility_terms.append(var * weighted_contrib)

        total_utility_var = model.NewIntVar(0, SCALE, "total_utility")
        model.Add(total_utility_var == sum(utility_terms))

        # Per-participant average satisfaction variables -> Rawlsian min_fairness_var
        p_sat_vars: List[cp_model.IntVar] = []
        for pid, terms in participant_terms.items():
            total_slots_for_p = sum(
                m.duration_slots for m in problem.meetings if pid in m.mandatory_participants
            )
            p_var = model.NewIntVar(0, SCALE, f"sat_{pid}")
            if total_slots_for_p == 0:
                model.Add(p_var == SCALE)
            else:
                weighted_sum = sum(var * contrib for var, contrib, _ in terms)
                model.Add(p_var * total_slots_for_p == weighted_sum)
            p_sat_vars.append(p_var)

        min_fairness_var = model.NewIntVar(0, SCALE, "min_fairness")
        if p_sat_vars:
            model.AddMinEquality(min_fairness_var, p_sat_vars)
        else:
            model.Add(min_fairness_var == SCALE)

        # Combine Utility & Fairness using PolicyWeights (scaled to integer percentages)
        alpha_int = int(round(problem.weights.alpha_utility * 100))
        beta_int = int(round(problem.weights.beta_fairness * 100))
        model.Maximize(alpha_int * total_utility_var + beta_int * min_fairness_var)

        # 4. Solve and extract chosen start slots
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit_sec
        status = solver.Solve(model)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        assignments: List[MeetingAssignment] = []
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            for meeting in problem.meetings:
                mid = meeting.meeting_id
                chosen_slot = next(
                    (t for t in valid_slots_by_meeting[mid] if solver.BooleanValue(x[(mid, t)])),
                    None,
                )
                assignments.append(MeetingAssignment(meeting_id=mid, start_slot=chosen_slot))
        else:
            assignments = [MeetingAssignment(meeting_id=m.meeting_id) for m in problem.meetings]

        return evaluate_schedule(problem, self.name, elapsed_ms, assignments)