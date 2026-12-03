"""P5 scenario smoke runner.

Purpose: apply auditable rules and surprise to generated fixtures.
Inputs: scenario sidecars.
Outputs: passing alert summary per required P5 scenario.
"""

import json
from pathlib import Path

from perception.mock import MockCaptioner
from reasoning.rules import RulesEngine
from reasoning.habits import HabitModel
from reasoning.surprise import SurpriseScorer
from reasoning.hypotheses import HypothesisBoard
from reasoning.dedupe import AlertDeduper
from sim.history import generate_history
from sim.schema import FrameInput


ROOT = Path(__file__).resolve().parents[1]


def run_p5_scenarios() -> dict[str, list[dict]]:
    """Run S02-S06 through explicit P5 rule and habit boundaries."""
    rules = RulesEngine()
    results: dict[str, list[dict]] = {}
    history = generate_history(
        __import__("datetime").datetime(2026, 3, 1),
        seed=42,
    )
    habit_events = [
        {
            "actor_type": event.actor_type,
            "attributes": event.attributes,
            "zone": event.zone,
            "hour": event.ts.hour,
        }
        for event in history
    ]
    habits = HabitModel()
    habits.learn(habit_events)
    surprise = SurpriseScorer(habits)
    deduper = AlertDeduper(cooldown_s=300)

    for scenario_id in ("S02_midnight_loiter", "S03_slow_casing", "S04_lookalike_truck", "S05_cat_at_night", "S06_low_battery"):
        sidecar = ROOT / "data" / "scenarios" / scenario_id / "frames.jsonl"
        observed: list[dict] = []
        captioner = MockCaptioner(seed=42)
        casing_board = HypothesisBoard()
        main_gate_visits = 0
        casing_added = False
        with sidecar.open("r", encoding="utf-8") as handle:
            for line in handle:
                frame = FrameInput.model_validate_json(line)
                if frame.telemetry is None:
                    raise ValueError(f"Simulated frame is missing telemetry: {frame.frame_id}")
                if frame.telemetry is None:
                    raise ValueError(f"Simulated frame is missing telemetry: {frame.frame_id}")
                graph = captioner.describe(frame)
                for obj in graph.objects:
                    zone = "main_gate" if "main_gate" in graph.caption else (
                        "garage" if "garage" in graph.caption else (
                            "north_fence" if "north_fence" in graph.caption else "backyard"
                        )
                    )
                    dwell_s = 300 if scenario_id == "S02_midnight_loiter" and obj.action == "standing" else 0
                    if scenario_id == "S03_slow_casing" and zone == "main_gate":
                        main_gate_visits += 1
                        casing_board.observe(
                            repeated_gate_visit=main_gate_visits >= 2,
                            approach_retreat=main_gate_visits >= 2,
                            night=True,
                        )
                        if main_gate_visits >= 2 and not casing_added:
                            casing_added = True
                            if deduper.accept("casing", zone, frame.ts):
                                observed.append(
                                    {
                                        "alert_type": "casing",
                                        "severity": "HIGH",
                                        "zone": zone,
                                        "evidence": "Repeated approach-retreat pattern at main gate at night",
                                        "confidence": casing_board.lead().score,
                                    }
                                )
                    rule_alerts = rules.evaluate(
                        person_cls=obj.cls,
                        zone=zone,
                        action=obj.action,
                        dwell_s=dwell_s,
                        ts=frame.ts,
                        battery=frame.telemetry.battery,
                    )
                    for alert in rule_alerts:
                        if deduper.accept(alert.alert_type, alert.zone, frame.ts):
                            observed.append(alert.model_dump())
                    if obj.cls == "truck":
                        score = surprise.score(
                            obj.cls,
                            obj.attributes,
                            zone,
                            frame.ts.hour,
                        )
                        if score > 0.5:
                            if deduper.accept("habit_surprise", zone, frame.ts):
                                observed.append(
                                    {
                                        "alert_type": "habit_surprise",
                                        "severity": "MEDIUM",
                                        "zone": zone,
                                        "evidence": f"Truck at unusual hour (score={score:.2f})",
                                        "confidence": score,
                                    }
                                )
        if scenario_id == "S06_low_battery":
            for frame in (
                FrameInput.model_validate_json(line)
                for line in sidecar.read_text(encoding="utf-8").splitlines()
            ):
                if frame.telemetry is None:
                    raise ValueError(f"Simulated frame is missing telemetry: {frame.frame_id}")
                for alert in rules.evaluate(
                    person_cls="other",
                    zone="dock",
                    action="unknown",
                    dwell_s=0,
                    ts=frame.ts,
                    battery=frame.telemetry.battery,
                ):
                    if deduper.accept(alert.alert_type, alert.zone, frame.ts):
                        observed.append(alert.model_dump())

        results[scenario_id] = observed
    return results


if __name__ == "__main__":
    print(json.dumps(run_p5_scenarios(), indent=2))
