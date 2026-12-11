from __future__ import annotations

import random
from src.models import (
    HorizonConfig,
    Meeting,
    Participant,
    PolicyPreset,
    PolicyWeights,
    SchedulingProblem,
)


def _generate_day_preferences(rng: random.Random, chronotype: str) -> list[int]:
    """
    Creates 32 integer preference scores in [-5, +5] for a single 09:00-17:00 workday
    (15-minute slots: 0..31).
    """
    day_prefs: list[int] = []
    for slot in range(32):
        hour = 9 + (slot // 4)  # Maps slot 0..31 -> hour 9..16

        if chronotype == "morning":
            # Loves 09:00-12:00 (+3 to +5), dislikes late afternoon 15:00-17:00 (-2 to -5)
            base = 4 if hour < 12 else (0 if hour < 15 else -4)
        elif chronotype == "afternoon":
            # Dislikes early 09:00-11:00 (-4 to -2), prefers 13:00-16:00 (+3 to +5)
            base = -3 if hour < 11 else (1 if hour < 13 else 4)
        else:
            # Neutral: mildly positive mid-day, slightly dislikes very first/last hour
            base = -2 if hour in (9, 16) else 2

        # Add small +/- 1 variation and clamp strictly inside [-5, +5]
        score = max(-5, min(5, base + rng.choice([-1, 0, 1])))
        day_prefs.append(score)
    return day_prefs


def generate_synthetic_problem(
    num_participants: int = 10,
    num_meetings: int = 8,
    days: int = 5,
    busy_probability: float = 0.20,
    preset: PolicyPreset = PolicyPreset.BALANCED,
    seed: int = 42,
) -> SchedulingProblem:
    """Generates a deterministic multi-participant meeting scheduling instance."""
    rng = random.Random(seed)
    horizon = HorizonConfig(days=days)

    # 1. Build Participants with 5-day availability & [-5, +5] preference lists
    participants: list[Participant] = []
    for i in range(num_participants):
        chronotype = rng.choice(["morning", "afternoon", "neutral"])
        availability: list[bool] = []
        preferences: list[int] = []

        for _day in range(days):
            # Start with the whole day free, then place 1-2 realistic busy blocks (2-4 slots each)
            day_avail = [True] * horizon.slots_per_day
            num_blocks = rng.choice([1, 2])
            for _ in range(num_blocks):
                block_len = rng.choice([2, 3, 4])
                block_start = rng.randint(0, horizon.slots_per_day - block_len)
                for b in range(block_start, block_start + block_len):
                    day_avail[b] = False

            day_prefs = _generate_day_preferences(rng, chronotype)
            availability.extend(day_avail)
            preferences.extend(day_prefs)

        participants.append(
            Participant(
                participant_id=f"P{i:02d}",
                name=f"Participant_{i:02d}",
                availability=availability,
                preferences=preferences,
            )
        )

    # 2. Build Meeting Requests (30, 45, or 60 mins -> 2, 3, or 4 slots)
    participant_ids = [p.participant_id for p in participants]
    meetings: list[Meeting] = []
    for m in range(num_meetings):
        duration_slots = rng.choice([2, 3, 4])
        group_size = rng.randint(2, min(5, num_participants))
        attendees = sorted(rng.sample(participant_ids, k=group_size))
        priority = rng.randint(1, 5)

        meetings.append(
            Meeting(
                meeting_id=f"M{m:02d}",
                title=f"Meeting_{m:02d}",
                duration_slots=duration_slots,
                mandatory_participants=attendees,
                priority=priority,
            )
        )

    return SchedulingProblem(
        horizon=horizon,
        participants=participants,
        meetings=meetings,
        weights=PolicyWeights.from_preset(preset),
    )