from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional
from src.models import MeetingAssignment, ScheduleSolution, SchedulingProblem
from src.solvers.base import BaseSolver
from src.validator import evaluate_schedule


class SimulatedAnnealingSolver(BaseSolver):
    """Metaheuristic baseline using Simulated Annealing with penalty-guided search."""

    def __init__(self, seed: int = 42, initial_temp: float = 1.0, cooling_rate: float = 0.9995):
        self.seed = seed
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate

    @property
    def name(self) -> str:
        return "Simulated Annealing (Metaheuristic)"

    def _score_candidate(
        self,
        problem: SchedulingProblem,
        current_starts: Dict[str, int],
    ) -> tuple[int, float]:
        """
        Fast internal evaluation returning (overlap_count, penalized_score).
        Each participant double-booking subtracts 10.0 so feasibility always dominates.
        """
        participant_map = {p.participant_id: p for p in problem.participants}
        booked_slots: Dict[str, set[int]] = {p.participant_id: set() for p in problem.participants}
        participant_scores: Dict[str, List[float]] = {
            p.participant_id: [] for p in problem.participants
        }

        overlaps = 0
        weighted_meeting_sum = 0.0
        total_priority = sum(m.priority for m in problem.meetings) or 1

        for meeting in problem.meetings:
            start = current_starts[meeting.meeting_id]
            end = start + meeting.duration_slots
            meeting_slots = range(start, end)

            meeting_norm_scores: List[float] = []
            for pid in meeting.mandatory_participants:
                # Count how many 15-min slots in this meeting collide with already-booked slots
                collisions = len(booked_slots[pid].intersection(meeting_slots))
                overlaps += collisions
                booked_slots[pid].update(meeting_slots)

                prefs = participant_map[pid].preferences[start:end]
                norm_slots = [(sc + 5) / 10.0 for sc in prefs]
                participant_scores[pid].extend(norm_slots)
                meeting_norm_scores.extend(norm_slots)

            avg_meeting_sat = sum(meeting_norm_scores) / len(meeting_norm_scores)
            weighted_meeting_sum += meeting.priority * avg_meeting_sat

        total_utility = weighted_meeting_sum / total_priority
        per_p_sat = [
            (sum(sc) / len(sc)) if sc else 1.0 for sc in participant_scores.values()
        ]
        min_fairness = min(per_p_sat) if per_p_sat else 1.0

        w = problem.weights
        raw_obj = w.alpha_utility * total_utility + w.beta_fairness * min_fairness
        penalized_score = raw_obj - (10.0 * overlaps)
        return overlaps, penalized_score
    
    def solve(self, problem: SchedulingProblem, time_limit_sec: float = 5.0) -> ScheduleSolution:
        start_time = time.perf_counter()
        rng = random.Random(self.seed)

        # 1. Pre-compute valid start slots per meeting
        valid_slots: Dict[str, List[int]] = {}
        movable_meetings: List[str] = []
        for m in problem.meetings:
            slots = self.get_valid_start_slots(problem, m)
            if not slots:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                empty = [MeetingAssignment(meeting_id=mt.meeting_id) for mt in problem.meetings]
                return evaluate_schedule(problem, self.name, elapsed_ms, empty)
            valid_slots[m.meeting_id] = slots
            if len(slots) > 1:
                movable_meetings.append(m.meeting_id)

        # 2. Initial random assignment
        current: Dict[str, int] = {
            mid: rng.choice(slots) for mid, slots in valid_slots.items()
        }
        curr_overlaps, curr_score = self._score_candidate(problem, current)

        best_feasible: Optional[Dict[str, int]] = dict(current) if curr_overlaps == 0 else None
        best_feasible_score: float = curr_score if curr_overlaps == 0 else -float("inf")

        # 3. Simulated Annealing cooling loop
        temp = self.initial_temp
        while (time.perf_counter() - start_time) < time_limit_sec and temp > 1e-4:
            if not movable_meetings:
                break

            # Neighbor operator: pick 1 meeting and shift it to a different valid start slot
            mid = rng.choice(movable_meetings)
            old_slot = current[mid]
            new_slot = rng.choice(valid_slots[mid])
            if new_slot == old_slot:
                continue

            current[mid] = new_slot
            new_overlaps, new_score = self._score_candidate(problem, current)
            delta = new_score - curr_score

            # Accept if better, or probabilistically if worse (Metropolis criterion)
            if delta >= 0 or rng.random() < math.exp(delta / temp):
                curr_score = new_score
                if new_overlaps == 0 and new_score > best_feasible_score:
                    best_feasible = dict(current)
                    best_feasible_score = new_score
            else:
                current[mid] = old_slot  # Revert move

            temp *= self.cooling_rate

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        chosen = best_feasible if best_feasible is not None else current
        assignments = [
            MeetingAssignment(meeting_id=m.meeting_id, start_slot=chosen[m.meeting_id])
            for m in problem.meetings
        ]
        return evaluate_schedule(problem, self.name, elapsed_ms, assignments)