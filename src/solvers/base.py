from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List
from src.models import Meeting, ScheduleSolution, SchedulingProblem


class BaseSolver(ABC):
    """
    Abstract base class defining the Strategy Pattern interface for all
    scheduling algorithms (exact CP-SAT, Simulated Annealing, Genetic Algorithm).
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for benchmarking logs and reports."""
        ...

    @abstractmethod
    def solve(self, problem: SchedulingProblem, time_limit_sec: float = 5.0) -> ScheduleSolution:
        """Solves the given SchedulingProblem within time_limit_sec."""
        ...

    def get_valid_start_slots(self, problem: SchedulingProblem, meeting: Meeting) -> List[int]:
        """
        Pre-filters all discrete slots t where `meeting` can legally start
        without crossing a day boundary or hitting an unavailable mandatory attendee.
        """
        horizon = problem.horizon
        slots_per_day = horizon.slots_per_day
        total_slots = horizon.total_slots
        duration = meeting.duration_slots

        participant_map = {p.participant_id: p for p in problem.participants}
        attendees = [participant_map[pid] for pid in meeting.mandatory_participants]

        valid_slots: List[int] = []
        for t in range(total_slots - duration + 1):
            # Must fit within a single workday (no overnight wrap-around)
            if (t % slots_per_day) + duration > slots_per_day:
                continue

            # Every mandatory attendee must be available across [t, t + duration)
            if all(all(p.availability[t : t + duration]) for p in attendees):
                valid_slots.append(t)

        return valid_slots