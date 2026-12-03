"""Telemetry health checks.

Purpose: flag low battery, GPS uncertainty, and stale telemetry.
Inputs: Telemetry records and prior timestamps.
Outputs: structured flags and zone-confidence value.
"""

from datetime import datetime

from pydantic import BaseModel

from sim.schema import Telemetry


class TelemetryHealth(BaseModel):
    """Health result for one telemetry sample."""

    flags: list[str]
    zone_confidence: float
    alert_actions: list[str]


class TelemetryHealthChecker:
    """Apply explicit, auditable telemetry thresholds."""

    def __init__(self, low_battery_pct: float = 25.0, hdop_threshold: float = 2.5) -> None:
        self.low_battery_pct = low_battery_pct
        self.hdop_threshold = hdop_threshold

    def check(
        self,
        telemetry: Telemetry,
        previous: datetime | None = None,
        current: datetime | None = None,
    ) -> TelemetryHealth:
        """Return health flags and a confidence multiplier."""
        flags: list[str] = []
        actions: list[str] = []
        zone_confidence = 1.0

        if telemetry.battery < self.low_battery_pct:
            flags.append("low_battery")
            actions.append("recommend RTH")

        if telemetry.gps_hdop > self.hdop_threshold:
            flags.append("gps_unreliable")
            zone_confidence = min(zone_confidence, 0.4)

        if previous is not None and current is not None:
            gap_s = (current - previous).total_seconds()
            if gap_s > 90:
                flags.append("sensor_dropout")
                zone_confidence = min(zone_confidence, 0.5)
                actions.append("note telemetry data gap")

        return TelemetryHealth(
            flags=flags,
            zone_confidence=zone_confidence,
            alert_actions=actions,
        )
