"""Normalized image-space zones and per-track dwell tracking."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from perception.detection import TrackedDetection


class ImageZone(BaseModel):
    """One named polygon in normalized image coordinates."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    polygon: list[tuple[float, float]] = Field(min_length=3)
    sensitivity: int = Field(ge=0, le=3)
    restricted_hours: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_polygon_and_hours(self) -> ImageZone:
        if any(not 0 <= x <= 1 or not 0 <= y <= 1 for x, y in self.polygon):
            raise ValueError("zone polygon points must be normalized to the range 0..1")
        if len(set(self.polygon)) < 3:
            raise ValueError("zone polygon must contain at least three distinct points")
        area = sum(
            self.polygon[index][0] * self.polygon[(index + 1) % len(self.polygon)][1]
            - self.polygon[(index + 1) % len(self.polygon)][0] * self.polygon[index][1]
            for index in range(len(self.polygon))
        )
        if area == 0:
            raise ValueError("zone polygon must have non-zero area")
        for hours in self.restricted_hours:
            if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d-(?:[01]\d|2[0-3]):[0-5]\d", hours):
                raise ValueError(f"invalid restricted-hours range: {hours}")
        return self


class ImageZoneConfig(BaseModel):
    """All image-space zones for one real clip."""

    model_config = ConfigDict(extra="forbid")

    zones: list[ImageZone] = Field(default_factory=list)
    status: Literal["DRAFT_NEEDS_USER_CONFIRMATION", "CONFIRMED"] = "CONFIRMED"

    @model_validator(mode="after")
    def validate_unique_names(self) -> ImageZoneConfig:
        names = [zone.name for zone in self.zones]
        if len(names) != len(set(names)):
            raise ValueError("zone names must be unique within a clip")
        return self


def load_image_zones(path: str | Path) -> list[ImageZone]:
    """Read and validate a zone YAML file."""
    with Path(path).open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"{path} must contain a YAML object with a 'zones' list")
    try:
        return ImageZoneConfig.model_validate(document).zones
    except ValueError as exc:
        raise ValueError(f"Invalid image-zone config {path}: {exc}") from exc


def point_in_polygon(x: float, y: float, polygon: Iterable[tuple[float, float]]) -> bool:
    """Return whether a normalized point is inside or on a polygon edge."""
    points = list(polygon)
    inside = False
    previous = points[-1]
    for current in points:
        x1, y1 = previous
        x2, y2 = current
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 and (
            min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9
        ):
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing_x:
                inside = not inside
        previous = current
    return inside


def assign_detection_zone(
    detection: TrackedDetection,
    width: int,
    height: int,
    zones: list[ImageZone],
) -> tuple[str, float]:
    """Assign the first containing polygon to a detection's bbox bottom-centre."""
    if width <= 0 or height <= 0:
        raise ValueError("frame width and height must be positive")
    x1, _, x2, y2 = detection.bbox
    center_x = min(1.0, max(0.0, ((x1 + x2) / 2) / width))
    bottom_y = min(1.0, max(0.0, y2 / height))
    for zone in zones:
        if point_in_polygon(center_x, bottom_y, zone.polygon):
            return zone.name, 1.0
    return "unknown", 0.0


class ZoneDwellTracker:
    """Measure continuous time observed in a zone for each clip-scoped track."""

    def __init__(self, max_observation_gap_s: float = 30.0) -> None:
        if max_observation_gap_s <= 0:
            raise ValueError("max_observation_gap_s must be greater than zero")
        self.max_observation_gap_s = max_observation_gap_s
        self.observations: dict[int, tuple[str, datetime, datetime]] = {}

    def observe(self, track_id: int, zone: str, ts: datetime) -> float:
        if zone == "unknown":
            self.observations.pop(track_id, None)
            return 0.0
        previous = self.observations.get(track_id)
        if previous is None:
            start = ts
        else:
            previous_zone, previous_start, previous_ts = previous
            gap_s = (ts - previous_ts).total_seconds()
            if (
                previous_zone != zone
                or gap_s < 0
                or gap_s > self.max_observation_gap_s
            ):
                start = ts
            else:
                start = previous_start
        self.observations[track_id] = (zone, start, ts)
        return max(0.0, (ts - start).total_seconds())


def annotate_zones(
    detections: list[TrackedDetection],
    width: int,
    height: int,
    ts: datetime,
    zones: list[ImageZone],
    dwell_tracker: ZoneDwellTracker,
) -> list[TrackedDetection]:
    """Attach image-zone and dwell metadata to each tracked detection."""
    result: list[TrackedDetection] = []
    for detection in detections:
        zone, confidence = assign_detection_zone(detection, width, height, zones)
        dwell_s = dwell_tracker.observe(detection.track_id, zone, ts)
        result.append(
            detection.model_copy(
                update={
                    "zone": zone,
                    "zone_confidence": confidence,
                    "dwell_s": dwell_s,
                }
            )
        )
    return result
