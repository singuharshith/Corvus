"""Convenience frame index pipeline.

Purpose: caption and index one frame while preserving every metadata row.
Inputs: FrameInput and Captioner.
Outputs: SceneGraph and keyframe decision.
"""

from fusion.zone_mapping import zone_assignment
from memory.db import FrameDatabase
from memory.keyframe import KeyframeGate
from perception.embedder import Embedder
from perception.captioner import Captioner
from perception.schema import SceneGraph
from memory.vectors import VectorStore

from sim.schema import FrameInput


def index_frame(
    database: FrameDatabase,
    captioner: Captioner,
    embedder: Embedder,
    gate: KeyframeGate,
    frame: FrameInput,
    vector_store: VectorStore | None = None,
    zone: str | None = None,
    zone_confidence: float | None = None,
    graph: SceneGraph | None = None,
    alert_trigger: bool = False,
    keyframe_gating: bool = True,
) -> tuple[SceneGraph, bool]:
    """Describe and index one frame; only keyframes receive vector entries."""
    graph = graph or captioner.describe(frame)
    embedding = embedder.embed(graph.caption)
    if zone is None:
        if frame.telemetry is None:
            resolved_zone, resolved_confidence = "unknown", 0.0
        else:
            resolved_zone, resolved_confidence = zone_assignment(
                frame.telemetry.x,
                frame.telemetry.y,
            )
    else:
        resolved_zone = zone
        resolved_confidence = 1.0 if zone_confidence is None else zone_confidence
    tuple_value = "|".join(
        sorted(
            f"{obj.cls}:{resolved_zone}:{obj.action}"
            for obj in graph.objects
        )
    ) or f"empty:{resolved_zone}:none"
    scene_set_value = "|".join(
        sorted(f"{obj.cls}:{obj.action}" for obj in graph.objects)
    ) or "empty:none"
    keyframe = (
        gate.accept(
            tuple_value,
            embedding,
            frame.ts,
            alert_trigger=alert_trigger,
            frame_id=frame.frame_id,
            scene_set=scene_set_value,
            zone=resolved_zone,
        )
        if keyframe_gating
        else True
    )
    key_ref = frame.frame_id if keyframe else gate.last_keyframe_id
    database.index_frame(
        frame,
        graph,
        zone=resolved_zone,
        zone_confidence=resolved_confidence,
        keyframe=keyframe,
        key_ref=key_ref,
    )
    if keyframe and vector_store is not None:
        vector_store.add(frame.frame_id, embedding)
    elif vector_store is not None:
        vector_store.remove(frame.frame_id)
    return graph, keyframe
