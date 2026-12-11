from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional
import numpy as np
from pydantic import BaseModel, Field, model_validator


class PolicyPreset(str, Enum):
    """Admin policy weights balancing total utility vs. Rawlsian max-min fairness."""
    COMPANY_FIRST = "company_first"   # Prioritizes high-priority meetings & total utility
    BALANCED = "balanced"             # Equal weight between utility and min-participant fairness
    EMPLOYEE_FIRST = "employee_first" # Prioritizes worst-off participant satisfaction


class PolicyWeights(BaseModel):
    """Explicit numerical weights corresponding to a PolicyPreset."""
    alpha_utility: float = Field(default=0.5, ge=0.0, le=1.0)
    beta_fairness: float = Field(default=0.5, ge=0.0, le=1.0)

    @classmethod
    def from_preset(cls, preset: PolicyPreset) -> PolicyWeights:
        mapping = {
            PolicyPreset.COMPANY_FIRST: cls(alpha_utility=0.8, beta_fairness=0.2),
            PolicyPreset.BALANCED: cls(alpha_utility=0.5, beta_fairness=0.5),
            PolicyPreset.EMPLOYEE_FIRST: cls(alpha_utility=0.2, beta_fairness=0.8),
        }
        return mapping[preset]

class HorizonConfig(BaseModel):
    """Defines discrete 15-minute time indexing across a planning horizon."""
    days: int = Field(default=5, ge=1, le=31)
    work_start_hour: int = Field(default=9, ge=0, le=23)
    work_end_hour: int = Field(default=17, ge=1, le=24)
    slot_minutes: int = Field(default=15, pattern="^(15)$")

    @property
    def slots_per_day(self) -> int:
        return ((self.work_end_hour - self.work_start_hour) * 60) // self.slot_minutes

    @property
    def total_slots(self) -> int:
        return self.days * self.slots_per_day

    def format_slot(self, slot_idx: int) -> str:
        """Converts discrete slot index t into human-readable 'Day D HH:MM'."""
        day = (slot_idx // self.slots_per_day) + 1
        slot_in_day = slot_idx % self.slots_per_day
        total_minutes = self.work_start_hour * 60 + slot_in_day * self.slot_minutes
        hours, mins = divmod(total_minutes, 60)
        return f"Day {day} {hours:02d}:{mins:02d}"
    
class Participant(BaseModel):
    """Represents a meeting attendee with hard availability and [-5, +5] slot preferences."""
    participant_id: str
    name: str
    # Length == total_slots; True = free, False = hard-blocked (cannot schedule)
    availability: List[bool]
    # Length == total_slots; integer preference score in [-5, +5]
    preferences: List[int]

    @model_validator(mode="after")
    def validate_vectors(self) -> Participant:
        if len(self.availability) != len(self.preferences):
            raise ValueError("availability and preferences must have equal length.")
        if any(not (-5 <= p <= 5) for p in self.preferences):
            raise ValueError("preferences must be integers within [-5, +5].")
        return self
    
class Meeting(BaseModel):
    meeting_id: str
    title: str
    duration_slots: int = Field(ge=1, description="Number of contiguous 15-min slots")
    mandatory_participants: List[str] = Field(min_length=1)
    priority: int = Field(default=1, ge=1, le=5, description="1 (low) to 5 (critical)")

class SchedulingProblem(BaseModel):
    horizon: HorizonConfig
    participants: List[Participant]
    meetings: List[Meeting]
    weights: PolicyWeights = Field(default_factory=PolicyWeights)
    
    def availability_matrix(self) -> np.ndarray:
        return np.array([p.availability for p in self.participants], dtype=bool)

    def preference_matrix(self) -> np.ndarray:
        return np.array([p.preferences for p in self.participants], dtype=np.int64)

    def participant_index_map(self) -> Dict[str, int]:
        return {p.participant_id: idx for idx, p in enumerate(self.participants)}
    
class MeetingAssignment(BaseModel):
    meeting_id: str
    start_slot: Optional[int] = None
    end_slot: Optional[int] = None
    formatted_time: Optional[str] = None
    
class ScheduleSolution(BaseModel):
    solver_name: str
    is_feasible: bool
    solve_time_ms: float
    assignments: List[MeetingAssignment]
    total_utility: float = 0.0
    min_participant_fairness: float = 0.0
    weighted_objective: float = 0.0