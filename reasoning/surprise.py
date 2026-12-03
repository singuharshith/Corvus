"""Negative-log-routine surprise score.

Purpose: quantify how unusual an event is relative to habits.
Inputs: entity class, attributes, zone, hour.
Outputs: bounded surprise score.
"""

from math import log2

from reasoning.habits import HabitModel


class SurpriseScorer:
    """Compute a simple -log2 probability approximation."""

    def __init__(self, habits: HabitModel) -> None:
        self.habits = habits

    def score(
        self,
        actor_type: str,
        attributes: dict[str, str],
        zone: str,
        hour: int,
    ) -> float:
        if not attributes.get("make") or attributes["make"] == "unknown":
            return 0.0
        zone_frequency = sum(
            count
            for (cls, _, candidate_zone, _), count in self.habits.counts.items()
            if cls == actor_type and candidate_zone == zone
        )
        if zone_frequency == 0:
            return 0.0
        frequency = self.habits.frequency(actor_type, attributes, zone, hour)
        if frequency == 0:
            return 1.0
        probability = max(1 / 1000, frequency / max(1, zone_frequency))
        return min(1.0, -log2(probability) / 10)
