"""Property routine habit model.

Purpose: learn routine event combinations from history.
Inputs: normalized routine event dictionaries.
Outputs: membership checks and frequency counts.
"""

from collections import Counter


class HabitModel:
    """Compact frequency model for class, attributes, zone, and hour."""

    def __init__(self) -> None:
        self.counts: Counter[tuple[str, str, str, int]] = Counter()

    def learn(self, events: list[dict]) -> None:
        for event in events:
            attributes = event["attributes"]
            key = (
                event["actor_type"],
                str(attributes.get("make", "unknown")),
                event["zone"],
                int(event["hour"]),
            )
            self.counts[key] += 1

    def frequency(self, actor_type: str, attributes: dict[str, str], zone: str, hour: int) -> int:
        make = str(attributes.get("make", "unknown"))
        return self.counts[(actor_type, make, zone, hour)]
