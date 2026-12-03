"""P4 entity tracking tests."""

from datetime import datetime

from memory.entities import EntityTracker


def test_two_truck_visits_are_counted_separately():
    tracker = EntityTracker(visit_gap_s=1800)
    first = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10),
        cls="truck",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="garage",
    )
    tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10, 30),
        cls="truck",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="garage",
    )
    second = tracker.observe(
        ts=datetime(2026, 3, 16, 12, 0),
        cls="truck",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="garage",
    )
    assert first.entity_id == second.entity_id
    assert tracker.visit_count(first.entity_id) == 2


def test_different_truck_attributes_are_tentative_new_entity():
    tracker = EntityTracker()
    known = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10),
        cls="truck",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="garage",
    )
    lookalike = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 12),
        cls="truck",
        attributes={"color": "blue", "make": "Chevrolet", "model": "Silverado"},
        zone="garage",
    )
    assert known.entity_id != lookalike.entity_id
    assert lookalike.identity_status == "tentative"


def test_known_entity_match_is_confirmed():
    tracker = EntityTracker()
    first = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10),
        cls="truck",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="garage",
    )
    second = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 11),
        cls="truck",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="garage",
    )
    assert first.entity_id == second.entity_id
    assert second.identity_status == "confirmed"


def test_sample_log_format():
    tracker = EntityTracker()
    tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10),
        cls="truck",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="garage",
    )
    entity_id = next(iter(tracker.entities))
    assert tracker.sample_log(entity_id) == "Blue Ford F150 spotted at garage, 09:10."


def test_s10_demo_reports_two_visits():
    from memory.demo_s10 import run_demo

    log, visits = run_demo()
    assert visits == 2
    assert "F150" in log
    assert "garage" in log


def test_new_tracker_id_reidentifies_matching_entity_and_records_two_visits():
    tracker = EntityTracker(visit_gap_s=60)
    attributes = {"color": "blue", "make": "Ford", "model": "F150"}
    first = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10),
        cls="truck",
        attributes=attributes,
        zone="garage",
        track_id="clip-a:1",
    )
    second = tracker.observe(
        ts=datetime(2026, 3, 16, 12, 0),
        cls="truck",
        attributes=attributes,
        zone="garage",
        track_id="clip-a:4",
    )
    assert first.entity_id == second.entity_id
    assert tracker.visit_count(first.entity_id) == 2
    assert tracker.entities[first.entity_id].track_ids == {"clip-a:1", "clip-a:4"}


def test_vlm_attributes_enrich_track_marker_for_later_reidentification():
    tracker = EntityTracker(visit_gap_s=60)
    first = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10),
        cls="car",
        attributes={"track_marker": "1"},
        zone="driveway",
        track_id="clip-a:1",
    )
    tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10, 5),
        cls="car",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="driveway",
        track_id="clip-a:1",
    )
    second = tracker.observe(
        ts=datetime(2026, 3, 16, 12, 0),
        cls="car",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="driveway",
        track_id="clip-a:2",
    )

    assert first.entity_id == second.entity_id
    assert tracker.visit_count(first.entity_id) == 2
    assert "track_marker" not in tracker.entities[first.entity_id].attributes


def test_unknown_attributes_do_not_split_an_otherwise_matching_entity():
    tracker = EntityTracker(visit_gap_s=60)
    first = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10),
        cls="truck",
        attributes={"color": "blue", "make": "Ford", "model": "F150"},
        zone="garage",
    )
    second = tracker.observe(
        ts=datetime(2026, 3, 16, 9, 10, 10),
        cls="truck",
        attributes={"color": "unknown", "make": "Ford", "model": "F150"},
        zone="garage",
    )

    assert first.entity_id == second.entity_id
    assert tracker.visit_count(first.entity_id) == 1
