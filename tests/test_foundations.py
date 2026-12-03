"""P0 foundation tests."""

from pathlib import Path

import yaml

from eval.matcher import AlertMatcher, AlertPrediction
from eval.metrics import AlertMetrics, score_alert_events


ROOT = Path(__file__).resolve().parents[1]


def test_required_scenario_catalogue_exists():
    required = {f"S{i:02d}" for i in range(1, 11)}
    scenario_ids = {
        path.stem.split("_", 1)[0]
        for path in (ROOT / "scenarios").glob("*.yaml")
    }
    assert required <= scenario_ids


def test_scenarios_parse_and_have_ground_truth():
    for path in sorted((ROOT / "scenarios").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["id"] == path.stem
        assert "actors" in data
        assert "ground_truth" in data
        assert "alerts" in data["ground_truth"]
        assert "not_alerts" in data["ground_truth"]


def test_config_files_parse():
    for name in ("default", "property", "rules", "hypotheses"):
        data = yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text(encoding="utf-8"))
        assert isinstance(data, dict)
    default = yaml.safe_load(
        (ROOT / "config" / "default.yaml").read_text(encoding="utf-8")
    )
    assert default["evaluation"]["match_tolerance_s"] == default["frame_interval_s"]
    assert default["vlm"]["model_id"] == "qwen/qwen3.8-27b"


def test_matcher_matches_expected_alert():
    prediction = AlertPrediction(
        alert_type="loitering",
        severity="HIGH",
        zone="main_gate",
        frame_id="F001",
        ts="2026-03-07T00:01:10",
    )
    match = AlertMatcher().match(
        [prediction],
        [{"type": "loitering", "severity": "HIGH", "zone": "main_gate"}],
    )[0]
    assert match.matched


def test_matcher_can_match_distinct_alerts_from_the_same_frame():
    predictions = [
        AlertPrediction(
            alert_type="casing",
            severity="HIGH",
            zone="main_gate",
            frame_id="F001",
            ts="2026-03-08T00:02:00",
        ),
        AlertPrediction(
            alert_type="R_RESTRICTED_PERSON",
            severity="MEDIUM",
            zone="main_gate",
            frame_id="F001",
            ts="2026-03-08T00:02:00",
        ),
    ]
    matches = AlertMatcher().match(
        predictions,
        [
            {"type": "casing", "zone": "main_gate"},
            {"type": "R_RESTRICTED_PERSON", "zone": "main_gate"},
        ],
    )

    assert [match.matched for match in matches] == [True, True]


def test_metrics_precision_recall_and_f1_are_bounded():
    metrics = AlertMetrics(tp=8, fp=2, fn=2)
    assert 0 <= metrics.precision <= 1
    assert 0 <= metrics.recall <= 1
    assert 0 <= metrics.f1 <= 1


def test_global_tolerance_matches_boundary_alert_and_counts_redundancy():
    predictions = [
        AlertPrediction(
            alert_type="low_battery",
            severity="HIGH",
            zone="dock",
            frame_id="F001",
            ts="2026-03-11T06:25:00",
        ),
        AlertPrediction(
            alert_type="low_battery",
            severity="HIGH",
            zone="dock",
            frame_id="F002",
            ts="2026-03-11T06:25:10",
        ),
    ]
    event = {
        "type": "low_battery",
        "zone": "dock",
        "window_start_ts": "2026-03-11T06:20:00",
        "window_end_ts": "2026-03-11T06:25:00",
    }

    strict = score_alert_events(predictions, [event])
    tolerant = score_alert_events(predictions, [event], tolerance_s=10)

    assert strict.detected_events == 1
    assert strict.matching_alerts == 1
    assert strict.false_positive_alerts == 1
    assert tolerant.detected_events == 1
    assert tolerant.matching_alerts == 2
    assert tolerant.redundant_alerts == 1
    assert tolerant.alert_level_precision == 1


def test_heldout_suite_is_separate_and_has_four_distinct_seeds():
    heldout = sorted((ROOT / "scenarios" / "heldout").glob("S*.yaml"))
    assert len(heldout) == 4
    configs = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in heldout]
    assert len({config["seed"] for config in configs}) == 4
    assert any(config["actors"][0]["class"] == "truck" for config in configs)
    assert any(
        config["actors"][0]["class"] == "animal"
        and config["noise"]["light"] == "night"
        for config in configs
    )
