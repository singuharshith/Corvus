"""Auditable predefined alert rules.

Purpose: produce floor-level alerts independently of learned habits.
Inputs: actor, zone, dwell, time, and battery.
Outputs: list of structured AlertCandidate records.
"""

from datetime import datetime
import re

from pydantic import BaseModel


class AlertCandidate(BaseModel):
    """One candidate alert before skeptic review."""

    alert_type: str
    severity: str
    zone: str
    evidence: str
    confidence: float


class RulesEngine:
    """Explicit, YAML-inspired rule implementation for P5."""

    def __init__(self, loiter_dwell_s: float = 300) -> None:
        if loiter_dwell_s < 0:
            raise ValueError("loiter_dwell_s must be non-negative")
        self.loiter_dwell_s = loiter_dwell_s

    def evaluate(
        self,
        person_cls: str,
        zone: str,
        action: str,
        dwell_s: float,
        ts: datetime,
        battery: float | None = None,
        restricted_hours: list[str] | None = None,
    ) -> list[AlertCandidate]:
        alerts: list[AlertCandidate] = []
        minute = ts.hour * 60 + ts.minute
        configured_hours = restricted_hours
        if configured_hours is None:
            configured_hours = ["22:00-05:00"]
        in_restricted = any(
            self._in_time_range(minute, hours)
            for hours in configured_hours
        )

        if person_cls == "person" and zone == "main_gate" and in_restricted:
            if dwell_s == 0:
                alerts.append(
                    AlertCandidate(
                        alert_type="R_RESTRICTED_PERSON",
                        severity="MEDIUM",
                        zone=zone,
                        evidence="Person first observed in the restricted main-gate zone",
                        confidence=0.9,
                    )
                )
            if dwell_s >= self.loiter_dwell_s:
                alerts.append(
                    AlertCandidate(
                        alert_type="loitering",
                        severity="HIGH",
                        zone=zone,
                        evidence=f"Person remained stationary at main gate for {dwell_s:.0f}s",
                        confidence=0.9,
                    )
                )
        if person_cls == "person" and zone == "north_fence":
            alert_type = "fence_climb" if action == "climbing" else "perimeter_person"
            alerts.append(
                AlertCandidate(
                    alert_type=alert_type,
                    severity="CRITICAL" if action == "climbing" else "HIGH",
                    zone=zone,
                    evidence=(
                        "Person observed climbing at north fence"
                        if action == "climbing"
                        else "Person observed inside the north-fence perimeter"
                    ),
                    confidence=0.95 if action == "climbing" else 0.9,
                )
            )
        if battery is not None and battery < 25:
            alerts.append(
                AlertCandidate(
                    alert_type="low_battery",
                    severity="HIGH",
                    zone="dock",
                    evidence=f"Battery at {battery:.1f}%",
                    confidence=1.0,
                )
            )
        return alerts

    @staticmethod
    def _in_time_range(minute: int, hours: str) -> bool:
        match = re.fullmatch(r"(\d{2}):(\d{2})-(\d{2}):(\d{2})", hours)
        if match is None:
            raise ValueError(f"Invalid restricted-hours range: {hours}")
        start_hour, start_minute, end_hour, end_minute = map(int, match.groups())
        if start_hour > 23 or end_hour > 23 or start_minute > 59 or end_minute > 59:
            raise ValueError(f"Invalid restricted-hours range: {hours}")
        start = start_hour * 60 + start_minute
        end = end_hour * 60 + end_minute
        if start == end:
            return True
        if start < end:
            return start <= minute < end
        return minute >= start or minute < end
