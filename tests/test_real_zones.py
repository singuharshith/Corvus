"""Tests for normalized real-video zones and dwell tracking."""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError
import yaml

from app.zone_editor import save_zone, update_manifest_zones
from perception.detection import TrackedDetection
from perception.image_zones import (
    ImageZone,
    ImageZoneConfig,
    ZoneDwellTracker,
    assign_detection_zone,
    point_in_polygon,
)


def _detection(
    bbox: tuple[float, float, float, float] = (20, 20, 80, 70),
    track_id: int = 1,
) -> TrackedDetection:
    return TrackedDetection(
        cls="car",
        detector_class="car",
        bbox=bbox,
        confidence=0.9,
        track_id=track_id,
    )


def test_zone_uses_bbox_bottom_centre_and_includes_edges():
    gate = ImageZone(
        name="main_gate",
        polygon=[(0.3, 0.65), (0.5, 0.65), (0.5, 0.75), (0.3, 0.75)],
        sensitivity=3,
        restricted_hours=["22:00-05:00"],
    )
    driveway = ImageZone(
        name="driveway",
        polygon=[(0.25, 0.65), (0.55, 0.65), (0.55, 0.75), (0.25, 0.75)],
        sensitivity=1,
    )

    assert assign_detection_zone(_detection(), 120, 100, [gate, driveway]) == (
        "main_gate",
        1.0,
    )
    assert point_in_polygon(0.3, 0.7, gate.polygon)
    assert assign_detection_zone(_detection((0, 0, 10, 10)), 120, 100, [gate]) == (
        "unknown",
        0.0,
    )


def test_zone_config_rejects_out_of_range_points_and_duplicate_names():
    with pytest.raises(ValidationError, match="normalized"):
        ImageZone(
            name="bad",
            polygon=[(0, 0), (2, 0), (0, 1)],
            sensitivity=0,
        )
    valid = ImageZone(
        name="gate",
        polygon=[(0, 0), (1, 0), (0, 1)],
        sensitivity=1,
    )
    with pytest.raises(ValidationError, match="unique"):
        ImageZoneConfig(zones=[valid, valid])


def test_dwell_counts_timestamps_and_resets_on_zone_change_or_gap():
    tracker = ZoneDwellTracker(max_observation_gap_s=5)
    start = datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc)

    assert tracker.observe(4, "main_gate", start) == 0
    assert tracker.observe(4, "main_gate", start + timedelta(seconds=3)) == 3
    assert tracker.observe(4, "driveway", start + timedelta(seconds=4)) == 0
    assert tracker.observe(4, "driveway", start + timedelta(seconds=11)) == 0


def test_zone_editor_saves_and_replaces_clip_zone_yaml(tmp_path):
    config_path = tmp_path / "zones" / "sample.yaml"
    original = ImageZone(
        name="main_gate",
        polygon=[(0.1, 0.1), (0.4, 0.1), (0.4, 0.4)],
        sensitivity=3,
        restricted_hours=["22:00-05:00"],
    )
    updated = ImageZone(
        name="main_gate",
        polygon=[(0.2, 0.2), (0.5, 0.2), (0.5, 0.5)],
        sensitivity=2,
    )

    save_zone(original, config_path)
    save_zone(updated, config_path)

    loaded = ImageZoneConfig.model_validate(
        yaml.safe_load(config_path.read_text(encoding="utf-8"))
    )
    assert len(loaded.zones) == 1
    assert loaded.zones[0].sensitivity == 2
    assert loaded.zones[0].polygon == updated.polygon


def test_zone_editor_updates_manifest_zone_names(tmp_path):
    manifest_path = tmp_path / "clips.yaml"
    manifest_path.write_text(
        yaml.safe_dump({"clips": [{"name": "sample", "zones": []}]}),
        encoding="utf-8",
    )
    config_path = tmp_path / "zones" / "sample.yaml"
    save_zone(
        ImageZone(
            name="main_gate",
            polygon=[(0.1, 0.1), (0.4, 0.1), (0.4, 0.4)],
            sensitivity=2,
        ),
        config_path,
    )

    update_manifest_zones(manifest_path, "sample", config_path)

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert manifest["clips"][0]["zones"] == ["main_gate"]
