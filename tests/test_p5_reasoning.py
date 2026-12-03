"""P5 reasoning and alert tests."""

from datetime import datetime

from reasoning.rules import RulesEngine
from reasoning.habits import HabitModel
from reasoning.surprise import SurpriseScorer
from reasoning.hypotheses import HypothesisBoard
from reasoning.skeptic import Skeptic
from reasoning.dedupe import AlertDeduper
from reasoning.active_perception import ActivePerception
from reasoning.dossier import build_dossier


def test_midnight_loiter_rule_requires_sufficient_dwell():
    engine = RulesEngine()
    assert not engine.evaluate(person_cls="person", zone="main_gate", action="standing", dwell_s=120, ts=datetime(2026, 3, 7, 0, 1), battery=71)
    alerts = engine.evaluate(person_cls="person", zone="main_gate", action="standing", dwell_s=300, ts=datetime(2026, 3, 7, 0, 1), battery=71)
    assert any(alert.alert_type == "loitering" for alert in alerts)


def test_restricted_person_alerts_on_sighting_then_escalates_after_dwell():
    engine = RulesEngine()
    first_sighting = engine.evaluate(
        person_cls="person",
        zone="main_gate",
        action="standing",
        dwell_s=0,
        ts=datetime(2026, 3, 7, 0, 1),
        battery=71,
    )
    after_dwell = engine.evaluate(
        person_cls="person",
        zone="main_gate",
        action="standing",
        dwell_s=300,
        ts=datetime(2026, 3, 7, 0, 6),
        battery=71,
    )

    assert [alert.alert_type for alert in first_sighting] == ["R_RESTRICTED_PERSON"]
    assert [alert.alert_type for alert in after_dwell] == ["loitering"]


def test_loiter_dwell_is_configurable_without_changing_the_default():
    assert RulesEngine().loiter_dwell_s == 300
    engine = RulesEngine(loiter_dwell_s=60)
    alerts = engine.evaluate(
        person_cls="person",
        zone="main_gate",
        action="standing",
        dwell_s=60,
        ts=datetime(2026, 3, 7, 0, 2),
        battery=71,
    )
    assert [alert.alert_type for alert in alerts] == ["loitering"]


def test_cat_at_night_is_not_person_alert():
    engine = RulesEngine()
    alerts = engine.evaluate(person_cls="animal", zone="backyard", action="walking", dwell_s=300, ts=datetime(2026, 3, 7, 1, 0), battery=71)
    assert alerts == []


def test_low_battery_rule():
    engine = RulesEngine()
    alerts = engine.evaluate(person_cls="other", zone="dock", action="unknown", dwell_s=0, ts=datetime(2026, 3, 7, 6, 20), battery=23)
    assert any(alert.alert_type == "low_battery" for alert in alerts)


def test_configured_restricted_hours_replace_the_default_window():
    engine = RulesEngine()
    within_window = engine.evaluate(
        person_cls="person",
        zone="main_gate",
        action="standing",
        dwell_s=300,
        ts=datetime(2026, 3, 7, 12, 1),
        restricted_hours=["12:00-13:00"],
    )
    outside_window = engine.evaluate(
        person_cls="person",
        zone="main_gate",
        action="standing",
        dwell_s=300,
        ts=datetime(2026, 3, 7, 13, 1),
        restricted_hours=["12:00-13:00"],
    )

    assert [alert.alert_type for alert in within_window] == ["loitering"]
    assert outside_window == []


def test_habit_surprise_flags_blue_truck_at_three_am():
    habit = HabitModel()
    habit.learn([
        {"actor_type": "truck", "attributes": {"color": "blue", "make": "Ford", "model": "F150"}, "zone": "garage", "hour": 9},
        {"actor_type": "truck", "attributes": {"color": "blue", "make": "Ford", "model": "F150"}, "zone": "garage", "hour": 12},
    ])
    surprise = SurpriseScorer(habit).score("truck", {"color": "blue", "make": "Ford", "model": "F150"}, "garage", 3)
    assert surprise > 0.5


def test_unknown_vehicle_make_is_not_treated_as_surprising():
    habit = HabitModel()
    habit.learn(
        [
            {
                "actor_type": "truck",
                "attributes": {"make": "Ford"},
                "zone": "garage",
                "hour": 12,
            }
        ]
    )
    assert SurpriseScorer(habit).score("truck", {"make": "unknown"}, "garage", 3) == 0


def test_cold_start_without_zone_baseline_is_not_surprising():
    assert SurpriseScorer(HabitModel()).score(
        "truck",
        {"make": "Ford"},
        "garage",
        3,
    ) == 0


def test_casing_hypothesis_rises_with_repeated_visits():
    board = HypothesisBoard()
    board.observe(repeated_gate_visit=True, approach_retreat=True, night=True)
    assert board.lead().name == "casing"


def test_skeptic_suppresses_cat_without_person_evidence():
    skeptic = Skeptic()
    candidate = {"type": "loitering", "person": False, "confidence": 0.7}
    assert skeptic.review(candidate)["suppress"]


def test_deduper_suppresses_duplicate_in_cooldown():
    deduper = AlertDeduper(cooldown_s=300)
    assert deduper.accept("loitering", "main_gate", datetime(2026, 3, 7, 0, 1))
    assert not deduper.accept("loitering", "main_gate", datetime(2026, 3, 7, 0, 3))


def test_active_perception_recommends_better_view_for_low_confidence():
    assert "closer" in ActivePerception().recommend(0.4, "person").lower()


def test_dossier_contains_evidence_frame_ids():
    dossier = build_dossier("loitering", "main_gate", ["F001", "F002"], "Person remained stationary.")
    assert dossier["evidence_frame_ids"] == ["F001", "F002"]


def test_p5_scenario_smoke_categories():
    from reasoning.scenario_run import run_p5_scenarios

    results = run_p5_scenarios()
    assert "S02_midnight_loiter" in results
    assert "S03_slow_casing" in results
    assert "S04_lookalike_truck" in results
    assert "S05_cat_at_night" in results
    assert "S06_low_battery" in results
    assert any(alert["alert_type"] == "loitering" for alert in results["S02_midnight_loiter"])
    assert any(alert["alert_type"] == "casing" for alert in results["S03_slow_casing"])
    assert not any("loitering" in alert["alert_type"] for alert in results["S05_cat_at_night"])
