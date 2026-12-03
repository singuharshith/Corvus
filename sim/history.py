"""Fourteen-day routine history generator.

Purpose: create labelled normal-life events for habit learning.
Inputs: start date and seed.
Outputs: deterministic list of HistoryEvent records.
"""

import random
from datetime import datetime, timedelta

from pydantic import BaseModel


class HistoryEvent(BaseModel):
    """One routine event in generated history."""

    ts: datetime
    zone: str
    actor_type: str
    attributes: dict[str, str]
    action: str
    dwell_s: int


def generate_history(start: datetime, seed: int = 42) -> list[HistoryEvent]:
    """Generate 14 days of resident, delivery, gardener, and wildlife activity."""
    rng = random.Random(seed)
    events: list[HistoryEvent] = []

    for day_offset in range(14):
        day = start + timedelta(days=day_offset)
        weekday = day.weekday()
        leave_min = 8 * 60 + 30 + rng.randint(-15, 15)
        return_min = 18 * 60 + 45 + rng.randint(-15, 15)

        events.append(
            HistoryEvent(
                ts=day + timedelta(minutes=leave_min),
                zone="driveway",
                actor_type="car",
                attributes={"color": "white", "make": "Honda", "model": "City"},
                action="leaving",
                dwell_s=300,
            )
        )
        events.append(
            HistoryEvent(
                ts=day + timedelta(minutes=return_min),
                zone="driveway",
                actor_type="car",
                attributes={"color": "white", "make": "Honda", "model": "City"},
                action="entering",
                dwell_s=300,
            )
        )

        if weekday in (1, 3):
            minute = 12 * 60 + rng.randint(-10, 10)
            events.append(
                HistoryEvent(
                    ts=day + timedelta(minutes=minute),
                    zone="driveway",
                    actor_type="van",
                    attributes={"color": "brown", "make": "Blue Dart"},
                    action="parked",
                    dwell_s=rng.randint(180, 360),
                )
            )

        if weekday in (0, 2, 4):
            for minute in (
                9 * 60 + 10 + rng.randint(-10, 10),
                12 * 60 + rng.randint(-10, 10),
            ):
                events.append(
                    HistoryEvent(
                        ts=day + timedelta(minutes=minute),
                        zone="garage",
                        actor_type="truck",
                        attributes={"color": "blue", "make": "Ford", "model": "F150"},
                        action="parked",
                        dwell_s=rng.randint(1200, 2400),
                    )
                )

        if weekday == 5:
            events.append(
                HistoryEvent(
                    ts=day + timedelta(hours=10),
                    zone="backyard",
                    actor_type="person",
                    attributes={"role": "gardener"},
                    action="working",
                    dwell_s=5400,
                )
            )

        if rng.random() < 0.25:
            events.append(
                HistoryEvent(
                    ts=day + timedelta(hours=19, minutes=rng.randint(0, 45)),
                    zone="backyard",
                    actor_type="animal",
                    attributes={"class": "cat", "color": "gray"},
                    action="walking",
                    dwell_s=180,
                )
            )

    return sorted(events, key=lambda event: event.ts)
