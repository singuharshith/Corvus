"""Demonstrate S10 entity association and visit counting."""

import json
from pathlib import Path

from memory.entities import EntityTracker
from perception.mock import MockCaptioner
from sim.schema import FrameInput


ROOT = Path(__file__).resolve().parents[1]


def run_demo() -> tuple[str, int]:
    """Process S10 sidecar frames and report the Blue Ford F150 visit count."""
    tracker = EntityTracker(visit_gap_s=900)
    captioner = MockCaptioner(seed=10, miss_rate=0.06, attribute_error_rate=0.06)
    sidecar = ROOT / "data" / "scenarios" / "S10_two_visits_truck" / "frames.jsonl"
    entity_id: str | None = None

    with sidecar.open("r", encoding="utf-8") as handle:
        for line in handle:
            frame = FrameInput.model_validate_json(line)
            graph = captioner.describe(frame)
            for obj in graph.objects:
                if obj.cls == "truck":
                    zone = "garage" if "garage" in graph.caption.lower() else "unknown"
                    observation = tracker.observe(
                        ts=frame.ts,
                        cls=obj.cls,
                        attributes=obj.attributes,
                        zone=zone,
                    )
                    entity_id = observation.entity_id

    if entity_id is None:
        raise RuntimeError("S10 demo produced no truck entity; inspect mock noise or sidecar.")
    return tracker.sample_log(entity_id), tracker.visit_count(entity_id)


if __name__ == "__main__":
    log, visits = run_demo()
    print(json.dumps({"log": log, "visits": visits}, indent=2))
