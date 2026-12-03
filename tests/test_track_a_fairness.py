"""Focused tests for strict/tolerant Track A metric reporting."""

from eval.matcher import AlertPrediction
from eval.track_a_fairness import _error_breakdown, _metric_summary


def _prediction(ts: str) -> AlertPrediction:
    return AlertPrediction(
        alert_type="low_battery",
        severity="HIGH",
        zone="dock",
        frame_id="S06:F001",
        ts=ts,
        frame_index=1,
    )


def test_v2_boundary_error_is_strict_fp_fn_but_tolerant_match():
    scenario = {"id": "S06_low_battery"}
    expected = {
        "S06_low_battery": [
            {
                "type": "low_battery",
                "zone": "dock",
                "window_start_ts": "2026-03-11T06:20:00",
                "window_end_ts": "2026-03-11T06:25:00",
            }
        ]
    }
    predictions = {"S06_low_battery": [_prediction("2026-03-11T06:25:10")]}

    strict = _metric_summary([scenario], predictions, expected, tolerance_s=0)
    tolerant = _metric_summary([scenario], predictions, expected, tolerance_s=10)
    strict_errors = _error_breakdown(
        "v2", [scenario], predictions, expected, tolerance_s=0
    )

    assert strict["metrics"]["false_positive_alerts"] == 1
    assert strict["metrics"]["missed_events"] == 1
    assert tolerant["metrics"]["detected_events"] == 1
    assert tolerant["metrics"]["false_positive_alerts"] == 0
    assert [row["kind"] for row in strict_errors] == ["FP", "FN"]
    assert all("06:25:10" in row["cause"] for row in strict_errors)


def test_scenario_with_no_events_or_alerts_has_undefined_ratios():
    result = _metric_summary(
        [{"id": "S13_heldout_animal_night"}],
        {"S13_heldout_animal_night": []},
        {"S13_heldout_animal_night": []},
        tolerance_s=10,
    )

    metrics = result["scenarios"][0]["metrics"]
    assert metrics["event_level_recall"] is None
    assert metrics["alert_level_precision"] is None
