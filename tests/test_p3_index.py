"""P3 frame indexing and keyframe tests."""

from datetime import datetime, timedelta

from memory.db import FrameDatabase
from memory.keyframe import KeyframeGate
from memory.queries import FrameQueryService
from memory.vectors import VectorStore
from perception.mock import MockCaptioner
from sim.schema import FrameInput, Telemetry


def frame(frame_id: str, ts: datetime, text: str) -> FrameInput:
    return FrameInput(
        frame_id=frame_id,
        ts=ts,
        image=f"frames/{frame_id}.png",
        frame_text=text,
        telemetry=Telemetry(
            x=18,
            y=43,
            alt=22,
            heading=180,
            gimbal_pitch=-60,
            battery=71,
            gps_hdop=0.8,
        ),
    )


def test_object_query_finds_truck_frames(tmp_path):
    db = FrameDatabase(tmp_path / "corvus.db")
    input_frame = frame("F001", datetime(2026, 3, 16, 9, 10), "Blue Ford F150 truck parked at garage.")
    graph = MockCaptioner(seed=1, miss_rate=0, attribute_error_rate=0).describe(input_frame)
    db.index_frame(input_frame, graph)
    results = FrameQueryService(db).query(object="truck")
    assert [row.frame_id for row in results] == ["F001"]


def test_time_range_query(tmp_path):
    db = FrameDatabase(tmp_path / "corvus.db")
    for index, hour in enumerate((9, 12)):
        input_frame = frame(f"F{index}", datetime(2026, 3, 16, hour, 0), "Blue truck parked at garage.")
        graph = MockCaptioner(seed=1, miss_rate=0).describe(input_frame)
        db.index_frame(input_frame, graph)
    results = FrameQueryService(db).query(
        start=datetime(2026, 3, 16, 11, 0),
        end=datetime(2026, 3, 16, 13, 0),
    )
    assert [row.frame_id for row in results] == ["F1"]


def test_fts_search_uses_caption_text(tmp_path):
    db = FrameDatabase(tmp_path / "corvus.db")
    input_frame = frame("F003", datetime(2026, 3, 16, 9, 10), "A person at the main gate.")
    graph = MockCaptioner(seed=1, miss_rate=0).describe(input_frame)
    db.index_frame(input_frame, graph)
    results = FrameQueryService(db).query(free_text="main gate")
    assert [row.frame_id for row in results] == ["F003"]


def test_cosine_similarity_returns_nearest(tmp_path):
    store = VectorStore(tmp_path / "vectors.jsonl")
    store.add("garage", [1.0, 0.0])
    store.add("gate", [0.0, 1.0])
    assert store.nearest([0.9, 0.1], limit=1)[0][0] == "garage"


def test_keyframe_gate_changes_on_object_tuple():
    gate = KeyframeGate(tau=0.35, max_gap_s=60)
    assert gate.accept("truck|garage|parked", [1.0, 0.0], datetime(2026, 3, 16, 9, 0))
    assert not gate.accept("truck|garage|parked", [0.99, 0.1], datetime(2026, 3, 16, 9, 0, 10))
    assert gate.accept("person|main_gate|standing", [0.0, 1.0], datetime(2026, 3, 16, 9, 0, 20))


def test_keyframe_count_changes_with_tau():
    def count_keyframes(tau):
        gate = KeyframeGate(tau=tau, max_gap_s=1000)
        embeddings = ([1.0, 0.0], [0.0, 1.0], [1.0, 0.0])
        return sum(
            gate.accept(
                "person:standing",
                list(embedding),
                datetime(2026, 3, 16, 9, 0, index * 10),
                scene_set="person:standing",
                zone="main_gate",
            )
            for index, embedding in enumerate(embeddings)
        )

    assert count_keyframes(tau=0.1) == 3
    assert count_keyframes(tau=1.1) == 1


def test_keyframe_gate_reports_zone_change_separately():
    gate = KeyframeGate(tau=2.0, max_gap_s=1000)
    start = datetime(2026, 3, 16, 9, 0)
    assert gate.accept(
        "empty:main_gate",
        [1.0, 0.0],
        start,
        scene_set="empty:none",
        zone="main_gate",
    )
    assert gate.accept(
        "empty:driveway",
        [1.0, 0.0],
        start + timedelta(seconds=10),
        scene_set="empty:none",
        zone="driveway",
    )
    assert gate.last_trigger_reasons == ("zone_change",)
