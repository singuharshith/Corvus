"""Verify provenance is retained by all persisted evidence record types."""

import json

from memory.db import FrameDatabase
from perception.schema import DetectedObject, SceneGraph
from sim.schema import FrameInput


def test_frames_alerts_entities_and_agent_answers_store_provenance():
    database = FrameDatabase(":memory:")
    frame = FrameInput(
        frame_id="gate:F000001",
        ts="2026-12-01T22:00:00+00:00",
        image="frames/F000001.jpg",
        frame_text="",
        source="real",
    )
    graph = SceneGraph(
        frame_id=frame.frame_id,
        ts=frame.ts,
        objects=[
            DetectedObject(
                local_id="track-1",
                cls="person",
                attributes={"clothing": "unknown"},
                action="standing",
                confidence=0.9,
                zone="main_gate",
            )
        ],
        ambient={"light": "night"},
        visible_text=[],
        caption="A person is standing at the gate.",
        source="real_vlm",
        latency_ms=3,
    )
    database.index_frame(
        frame,
        graph,
        zone="main_gate",
        provenance="real_vlm",
    )
    database.record_entity_observation(
        entity_id="gate:E0001",
        cls="person",
        attributes={"clothing": "unknown"},
        first_seen=frame.ts.isoformat(),
        last_seen=frame.ts.isoformat(),
        visit_count=1,
        frame_id=frame.frame_id,
        track_id="gate:1",
        zone="main_gate",
        ts=frame.ts.isoformat(),
        visit_number=1,
        provenance="real_detector",
    )
    database.add_alert(
        alert_id="gate:loitering:1",
        alert_type="loitering",
        severity="HIGH",
        zone="main_gate",
        ts=frame.ts.isoformat(),
        frame_id=frame.frame_id,
        detail="Person observed in a restricted zone.",
        provenance="real_vlm",
    )
    database.record_agent_interaction(
        question="show all person events",
        answer="A person was present.",
        citations=[frame.frame_id],
        tool_used="search_by_object",
        provenance="real_llm",
        ts=frame.ts.isoformat(),
    )

    frame_detail = database.get_frame(frame.frame_id)
    assert frame_detail is not None
    object_provenance = database.connection.execute(
        "SELECT provenance FROM objects WHERE frame_id = ?",
        (frame.frame_id,),
    ).fetchone()["provenance"]
    entity_provenance = database.connection.execute(
        "SELECT provenance FROM entity_observations WHERE frame_id = ?",
        (frame.frame_id,),
    ).fetchone()["provenance"]
    entity_record_provenance = database.connection.execute(
        "SELECT provenance FROM entities WHERE entity_id = ?",
        ("gate:E0001",),
    ).fetchone()["provenance"]
    alert_provenance = database.list_alerts()[0]["provenance"]
    interaction = database.connection.execute(
        "SELECT provenance, citations_json FROM agent_interactions"
    ).fetchone()

    assert frame_detail["provenance"] == "real_vlm"
    assert object_provenance == "real_vlm"
    assert entity_provenance == "real_detector"
    assert entity_record_provenance == "real_detector"
    assert alert_provenance == "real_vlm"
    assert interaction["provenance"] == "real_llm"
    assert json.loads(interaction["citations_json"]) == [frame.frame_id]
    database.close()
