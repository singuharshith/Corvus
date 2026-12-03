"""P1 property and simulator tests."""

from datetime import datetime

from fusion.telemetry_health import TelemetryHealthChecker
from fusion.zone_mapping import zone_for_point
from sim.history import generate_history
from sim.scenario_runner import run_scenario
from sim.schema import Telemetry


def test_zone_mapping_identifies_main_gate():
    assert zone_for_point(18.0, 43.0) == "main_gate"


def test_zone_mapping_returns_unknown_outside_property():
    assert zone_for_point(-20.0, -20.0) == "unknown"


def test_low_battery_health_flag():
    health = TelemetryHealthChecker().check(
        Telemetry(x=5.0, y=5.0, alt=20.0, heading=0.0, gimbal_pitch=-60.0, battery=20.0, gps_hdop=0.8)
    )
    assert "low_battery" in health.flags


def test_high_hdop_marks_zone_unreliable():
    health = TelemetryHealthChecker().check(
        Telemetry(x=18.0, y=43.0, alt=20.0, heading=0.0, gimbal_pitch=-60.0, battery=80.0, gps_hdop=5.0)
    )
    assert "gps_unreliable" in health.flags
    assert health.zone_confidence < 1.0


def test_scenario_generation_is_deterministic(tmp_path):
    first = run_scenario("scenarios/S02_midnight_loiter.yaml", tmp_path / "first")
    second = run_scenario("scenarios/S02_midnight_loiter.yaml", tmp_path / "second")
    assert first == second
    assert all(frame.frame_id.startswith("F") for frame in first)


def test_s06_battery_timeline_interpolates_across_ground_truth_boundary(tmp_path):
    frames = run_scenario("scenarios/S06_low_battery.yaml", tmp_path / "s06")

    assert frames[120].telemetry.battery == 27.0
    assert frames[150].telemetry.battery == 25.0
    assert frames[151].telemetry.battery < 25.0


def test_s07_gps_drift_starts_inside_pre_registered_window(tmp_path):
    frames = run_scenario("scenarios/S07_gps_drift.yaml", tmp_path / "s07")

    assert frames[0].telemetry.gps_hdop < 5
    assert frames[60].telemetry.gps_hdop < 5
    assert frames[90].ts.hour == 10 and frames[90].ts.minute == 15
    assert frames[90].telemetry.gps_hdop >= 5


def test_history_has_fourteen_days():
    history = generate_history(datetime(2026, 3, 1), seed=42)
    assert len({event.ts.date() for event in history}) == 14


def test_history_generation_is_deterministic():
    start = datetime(2026, 3, 1)
    assert generate_history(start, seed=42) == generate_history(start, seed=42)
