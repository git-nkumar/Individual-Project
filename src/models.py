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