"""Alert cooldown and deduplication."""

from datetime import datetime


class AlertDeduper:
    """Suppress repeats of the same alert and zone inside a cooldown."""

    def __init__(self, cooldown_s: float = 300.0) -> None:
        self.cooldown_s = cooldown_s
        self.last: dict[tuple[str, str], datetime] = {}

    def accept(self, alert_type: str, zone: str, ts: datetime) -> bool:
        key = (alert_type, zone)
        if not self.would_accept(alert_type, zone, ts):
            return False
        self.last[key] = ts
        return True

    def would_accept(self, alert_type: str, zone: str, ts: datetime) -> bool:
        """Check cooldown eligibility without consuming the next alert slot."""
        previous = self.last.get((alert_type, zone))
        return previous is None or (ts - previous).total_seconds() >= self.cooldown_s
