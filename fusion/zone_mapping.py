"""Zone tagging for drone pose and camera footprint.

Purpose: map an observed ground point to a configured property zone.
Inputs: x/y coordinates, optional drone heading and gimbal pitch.
Outputs: zone identifier or "unknown".
"""

from math import cos, radians, sin
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PROPERTY = yaml.safe_load((ROOT / "config" / "property.yaml").read_text(encoding="utf-8"))


def point_in_polygon(x: float, y: float, polygon: list[list[float]]) -> bool:
    """Return whether a 2D point is inside a polygon using a ray crossing test."""
    inside = False
    j = len(polygon) - 1
    for i, vertex in enumerate(polygon):
        xi, yi = vertex
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def zone_for_point(
    x: float,
    y: float,
    alt: float | None = None,
    heading: float = 0.0,
    gimbal_pitch: float | None = None,
) -> str:
    """Map the camera footprint center to a property zone."""
    observed_x, observed_y = x, y
    if alt is not None and gimbal_pitch is not None:
        pitch_distance = alt * 0.35
        observed_x = x + cos(radians(heading)) * pitch_distance
        observed_y = y + sin(radians(heading)) * pitch_distance
    for zone_id, zone in PROPERTY["zones"].items():
        if point_in_polygon(observed_x, observed_y, zone["polygon"]):
            return zone_id
    return zone_assignment(observed_x, observed_y)[0]


def _distance_to_segment_sq(
    x: float,
    y: float,
    start: list[float],
    end: list[float],
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return (x - start[0]) ** 2 + (y - start[1]) ** 2
    projection = max(
        0.0,
        min(1.0, ((x - start[0]) * dx + (y - start[1]) * dy) / length_sq),
    )
    closest_x = start[0] + projection * dx
    closest_y = start[1] + projection * dy
    return (x - closest_x) ** 2 + (y - closest_y) ** 2


def zone_assignment(x: float, y: float) -> tuple[str, float]:
    """Return exact or nearest in-bound zone with confidence for transit gaps."""
    zones = PROPERTY["zones"]
    for zone_id, zone in zones.items():
        if point_in_polygon(x, y, zone["polygon"]):
            return zone_id, 1.0

    all_points = [
        point
        for zone in zones.values()
        for point in zone["polygon"]
    ]
    if not (
        min(point[0] for point in all_points) <= x <= max(point[0] for point in all_points)
        and min(point[1] for point in all_points) <= y <= max(point[1] for point in all_points)
    ):
        return "unknown", 0.0

    nearest_zone = "unknown"
    nearest_distance_sq = float("inf")
    for zone_id, zone in zones.items():
        polygon = zone["polygon"]
        distance_sq = min(
            _distance_to_segment_sq(x, y, polygon[index], polygon[(index + 1) % len(polygon)])
            for index in range(len(polygon))
        )
        if distance_sq < nearest_distance_sq:
            nearest_zone = zone_id
            nearest_distance_sq = distance_sq

    confidence = max(0.25, 1.0 - nearest_distance_sq**0.5 / 12.0)
    return nearest_zone, confidence


def zone_center(zone_id: str) -> tuple[float, float]:
    """Return the polygon bounding-box center for a scenario actor location."""
    polygon = PROPERTY["zones"][zone_id]["polygon"]
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
