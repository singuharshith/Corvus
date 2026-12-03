"""Focused tests for replaying real frames through the live indexing path."""

from datetime import datetime, timedelta, timezone
import json

import cv2
import numpy as np
import pytest

from app.live import LiveRunner
from app.sim_live import SimulatedFramePipeline
from memory.db import FrameDatabase
from perception.detection import RawDetection, TrackedDetection
from perception.groq_vlm import GroqVLMCaptioner, VLMResult
from perception.image_zones import ImageZone
from perception.real_detector import YoloNanoDetector
from perception.schema import DetectedObject, SceneGraph
from sim.schema import FrameInput, Telemetry


class FixtureDetector:
    def detect(self, image):
        height, width = image.shape[:2]
        return [
            RawDetection(
                cls="car",
                detector_class="car",
                bbox=(width * 0.2, height * 0.2, width * 0.8, height * 0.8),
                confidence=0.9,
            )
        ]


class FixtureTracker:
    def update(self, detections):
        return [
            TrackedDetection(
                **item.model_dump(),
                track_id=1,
            )
            for item in detections
        ]


class FixtureCaptioner:
    def __init__(self):
        self.calls = 0

    def describe_real(self, frame, detections):
        self.calls += 1
        detection = detections[0]
        graph = SceneGraph(
            frame_id=frame.frame_id,
            ts=frame.ts,
            objects=[
                DetectedObject(
                    local_id=f"track-{detection.track_id}",
                    cls=detection.cls,
                    attributes={"color": "blue", "make": "Ford", "model": "F150"},
                    action="parked",
                    confidence=0.8,
                    bbox=detection.bbox,
                    zone=detection.zone,
                )
            ],
            ambient={"light": "daylight"},
            visible_text=[],
            caption="A blue Ford F150 is parked in the driveway.",
            source="real_vlm",
            latency_ms=2,
        )
        return VLMResult(
            graph=graph,
            cache_hit=False,
            api_calls=1,
            latency_ms=2,
            vlm_failed=False,
        )


def _make_clip(tmp_path, frame_count=2):
    clip_root = tmp_path / "processed" / "gate"
    frame_dir = clip_root / "frames"
    frame_dir.mkdir(parents=True)
    sidecar = clip_root / "frames.jsonl"
    start = datetime(2026, 12, 1, 21, 0, tzinfo=timezone.utc)
    records = []
    image = np.full((80, 120, 3), 90, dtype=np.uint8)
    for index in range(frame_count):
        image_path = frame_dir / f"F{index:06d}.jpg"
        assert cv2.imwrite(str(image_path), image)
        records.append(
            FrameInput(
                frame_id=f"F{index:06d}",
                ts=start + timedelta(seconds=index),
                image=f"frames/F{index:06d}.jpg",
                frame_text="",
                source="real",
                assumed_wallclock=True,
                telemetry=Telemetry(
                    x=5,
                    y=5,
                    alt=22,
                    heading=180,
                    gimbal_pitch=-60,
                    battery=100,
                    state="simulated_stock_video_patrol",
                ),
            )
        )
    sidecar.write_text(
        "".join(record.model_dump_json() + "\n" for record in records),
        encoding="utf-8",
    )
    return clip_root, sidecar


def _zones():
    return [
        ImageZone(
            name="driveway",
            polygon=[(0, 0), (1, 0), (1, 1), (0, 1)],
            sensitivity=1,
        )
    ]


def test_live_replay_indexes_keyframes_and_detection_zones(tmp_path):
    clip_root, sidecar = _make_clip(tmp_path)
    database = FrameDatabase(tmp_path / "frames.db")
    captioner = FixtureCaptioner()
    runner = LiveRunner(
        clip_name="gate",
        frames_jsonl=sidecar,
        image_root=clip_root,
        zones=_zones(),
        database=database,
        detector=FixtureDetector(),
        tracker=FixtureTracker(),
        captioner=captioner,
        state_dir=tmp_path / "live",
        speed=10000,
    )

    state = runner.run()

    first = database.get_frame("gate:F000000")
    second = database.get_frame("gate:F000001")
    assert first is not None and second is not None
    assert first["is_keyframe"] == 1
    assert second["is_keyframe"] == 0
    assert second["key_ref"] == "gate:F000000"
    assert first["provenance"] == "real_vlm"
    assert second["provenance"] == "real_detector"
    assert first["assumed_wallclock"] == 1
    assert json.loads(first["telemetry_json"])["provenance"] == "sim_telemetry"
    assert database.connection.execute("SELECT zone FROM objects").fetchall()[0]["zone"] == "driveway"
    assert captioner.calls == 1
    assert state["frames_processed"] == 2
    assert state["keyframes"] == 1
    assert state["vlm_calls"] == 1
    assert state["keyframes_kept_percent"] == 50
    assert state["assumed_wallclock"] is True
    assert state["provenance_mix"]["sim_telemetry"] == 2
    records = [
        json.loads(line)
        for line in (clip_root / "live_detections.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert records[0]["detections"][0]["zone"] == "driveway"
    assert (tmp_path / "live" / "preview.jpg").is_file()
    database.close()


def test_live_resume_continues_after_checkpoint_with_mocked_captioner(tmp_path):
    class EmptyDetector:
        def __init__(self):
            self.calls = 0

        def detect(self, image):
            self.calls += 1
            return []

    class EmptyTracker:
        def update(self, detections):
            return []

    class MockCaptioner:
        def __init__(self):
            self.frames = []

        def describe_real(self, frame, detections):
            self.frames.append(frame.frame_id)
            return VLMResult(
                graph=SceneGraph(
                    frame_id=frame.frame_id,
                    ts=frame.ts,
                    objects=[],
                    ambient={"light": "daylight"},
                    visible_text=[],
                    caption="An empty scene.",
                    source="real_vlm",
                    latency_ms=1,
                ),
                cache_hit=False,
                api_calls=1,
                latency_ms=1,
                vlm_failed=False,
            )

    clip_root, sidecar = _make_clip(tmp_path, frame_count=3)
    all_lines = sidecar.read_text(encoding="utf-8").splitlines()
    sidecar.write_text(all_lines[0] + "\n", encoding="utf-8")
    state_dir = tmp_path / "live"
    database = FrameDatabase(tmp_path / "frames.db")
    detector = EmptyDetector()
    captioner = MockCaptioner()

    partial_state = LiveRunner(
        clip_name="gate",
        frames_jsonl=sidecar,
        image_root=clip_root,
        zones=_zones(),
        database=database,
        detector=detector,
        tracker=EmptyTracker(),
        captioner=captioner,
        state_dir=state_dir,
        speed=10000,
        source_mode="real",
    ).run()
    assert partial_state["frames_processed"] == 1
    state_path = state_dir / "state.json"
    checkpoint = json.loads(state_path.read_text(encoding="utf-8"))
    checkpoint["status"] = "interrupted"
    state_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    sidecar.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    resumed_state = LiveRunner(
        clip_name="gate",
        frames_jsonl=sidecar,
        image_root=clip_root,
        zones=_zones(),
        database=database,
        detector=detector,
        tracker=EmptyTracker(),
        captioner=captioner,
        state_dir=state_dir,
        speed=10000,
        source_mode="real",
        resume=True,
    ).run()

    records = [
        json.loads(line)
        for line in (clip_root / "live_detections.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert resumed_state["frames_processed"] == 3
    assert detector.calls == 3
    assert captioner.frames == ["gate:F000000"]
    assert [record["frame_id"] for record in records] == [
        "gate:F000000",
        "gate:F000001",
        "gate:F000002",
    ]
    database.close()


def test_live_resume_only_captions_missing_cached_keyframes(tmp_path):
    class EmptyDetector:
        def __init__(self):
            self.calls = 0

        def detect(self, image):
            self.calls += 1
            return []

    class EmptyTracker:
        def update(self, detections):
            return []

    class MockCaptioner:
        def __init__(self):
            self.frames = []

        def describe_real(self, frame, detections):
            self.frames.append(frame.frame_id)
            return VLMResult(
                graph=SceneGraph(
                    frame_id=frame.frame_id,
                    ts=frame.ts,
                    objects=[],
                    ambient={"light": "daylight"},
                    visible_text=[],
                    caption="An empty scene.",
                    source="real_vlm",
                    latency_ms=1,
                ),
                cache_hit=False,
                api_calls=1,
                latency_ms=1,
                vlm_failed=False,
            )

    clip_root, sidecar = _make_clip(tmp_path, frame_count=2)
    state_dir = tmp_path / "live"
    database = FrameDatabase(tmp_path / "frames.db")
    detector = EmptyDetector()
    empty_tracker = EmptyTracker()
    offline_captioner = GroqVLMCaptioner(
        api_key="",
        model="test-model",
        image_root=clip_root,
        cache_dir=tmp_path / "cache",
        cache_only=True,
    )

    cache_state = LiveRunner(
        clip_name="gate",
        frames_jsonl=sidecar,
        image_root=clip_root,
        zones=_zones(),
        database=database,
        detector=detector,
        tracker=empty_tracker,
        captioner=offline_captioner,
        state_dir=state_dir,
        speed=10000,
        source_mode="real",
        vlm_mode="cache-only",
    ).run()
    assert cache_state["status"] == "completed"
    assert cache_state["vlm_skipped_quota_frames"] == 2

    captioner = MockCaptioner()
    resumed_state = LiveRunner(
        clip_name="gate",
        frames_jsonl=sidecar,
        image_root=clip_root,
        zones=_zones(),
        database=database,
        detector=detector,
        tracker=empty_tracker,
        captioner=captioner,
        state_dir=state_dir,
        speed=10000,
        source_mode="real",
        resume=True,
        vlm_mode="live",
    ).run()

    records = [
        json.loads(line)
        for line in (clip_root / "live_detections.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert detector.calls == 2
    assert captioner.frames == ["gate:F000000"]
    assert resumed_state["frames_processed"] == 2
    assert resumed_state["status"] == "completed"
    assert resumed_state["api_calls_this_run"] == 1
    assert [record["vlm_status"] for record in records] == [
        "answered",
        "not_requested",
    ]
    indexed = database.get_frame("gate:F000000")
    assert indexed is not None and indexed["provenance"] == "real_vlm"
    database.close()


def test_strict_real_rejects_test_components(tmp_path):
    clip_root, sidecar = _make_clip(tmp_path)
    database = FrameDatabase(tmp_path / "frames.db")
    with pytest.raises(RuntimeError, match="pretrained YOLO nano detector"):
        LiveRunner(
            clip_name="gate",
            frames_jsonl=sidecar,
            image_root=clip_root,
            zones=_zones(),
            database=database,
            detector=FixtureDetector(),
            tracker=FixtureTracker(),
            captioner=FixtureCaptioner(),
            state_dir=tmp_path / "live",
            strict_real=True,
        )
    database.close()


def test_strict_real_rejects_injected_yolo_model(tmp_path):
    clip_root, sidecar = _make_clip(tmp_path)
    database = FrameDatabase(tmp_path / "frames.db")
    detector = YoloNanoDetector(
        weights_cache=tmp_path / "weights",
        model=object(),
    )

    with pytest.raises(RuntimeError, match="pretrained YOLO nano detector"):
        LiveRunner(
            clip_name="gate",
            frames_jsonl=sidecar,
            image_root=clip_root,
            zones=_zones(),
            database=database,
            detector=detector,
            tracker=FixtureTracker(),
            captioner=FixtureCaptioner(),
            state_dir=tmp_path / "live",
            strict_real=True,
        )
    database.close()


def test_new_tracks_use_temporary_crop_and_keep_vlm_provenance(tmp_path):
    class NewTrackTracker(FixtureTracker):
        def __init__(self):
            self.frame_index = 0

        def update(self, detections):
            self.frame_index += 1
            track_id = 1 if self.frame_index < 3 else 2
            return [
                TrackedDetection(
                    **item.model_dump(),
                    track_id=track_id,
                )
                for item in detections
            ]

    clip_root, sidecar = _make_clip(tmp_path, frame_count=3)
    database = FrameDatabase(tmp_path / "frames.db")
    captioner = FixtureCaptioner()
    runner = LiveRunner(
        clip_name="gate",
        frames_jsonl=sidecar,
        image_root=clip_root,
        zones=_zones(),
        database=database,
        detector=FixtureDetector(),
        tracker=NewTrackTracker(),
        captioner=captioner,
        state_dir=tmp_path / "live",
        speed=10000,
    )

    state = runner.run()

    third = database.get_frame("gate:F000002")
    assert third is not None
    assert third["provenance"] == "real_vlm"
    assert captioner.calls == 2
    assert state["vlm_invocations"] == 2
    assert not list((tmp_path / "live").glob(".gate-*.jpg"))
    database.close()


def test_object_and_zone_filters_match_the_same_real_detection(tmp_path):
    database = FrameDatabase(tmp_path / "frames.db")
    frame = FrameInput(
        frame_id="gate:F000100",
        ts=datetime(2026, 12, 1, tzinfo=timezone.utc),
        image="frames/F000100.jpg",
        frame_text="",
        source="real",
    )
    graph = SceneGraph(
        frame_id=frame.frame_id,
        ts=frame.ts,
        objects=[
            DetectedObject(
                local_id="track-1",
                cls="car",
                attributes={},
                action="unknown",
                confidence=0.9,
                zone="driveway",
            ),
            DetectedObject(
                local_id="track-2",
                cls="person",
                attributes={},
                action="unknown",
                confidence=0.9,
                zone="main_gate",
            ),
        ],
        ambient={},
        visible_text=[],
        caption="A car and a person were detected.",
        source="real_detector",
        latency_ms=0,
    )
    database.index_frame(
        frame,
        graph,
        zone="multiple",
        provenance="real_detector",
    )

    from memory.queries import FrameQueryService

    queries = FrameQueryService(database)
    assert queries.query(object="car", zone="main_gate") == []
    assert [row.frame_id for row in queries.query(object="person", zone="main_gate")] == [
        frame.frame_id
    ]
    database.close()


def test_simulated_live_replay_keeps_simulated_provenance_and_overlays(tmp_path):
    clip_root = tmp_path / "scenario"
    frame_dir = clip_root / "frames"
    frame_dir.mkdir(parents=True)
    sidecar = clip_root / "frames.jsonl"
    image = np.full((80, 120, 3), 90, dtype=np.uint8)
    frames = []
    start = datetime(2026, 12, 1, 21, 0, tzinfo=timezone.utc)
    for index in range(2):
        image_path = frame_dir / f"F{index:06d}.jpg"
        assert cv2.imwrite(str(image_path), image)
        frames.append(
            FrameInput(
                frame_id=f"F{index:06d}",
                ts=start + timedelta(seconds=index * 10),
                image=f"frames/F{index:06d}.jpg",
                frame_text="Blue Ford F150 truck parked at garage.",
                source="simulated",
                telemetry=Telemetry(
                    x=55,
                    y=30,
                    alt=22,
                    heading=180,
                    gimbal_pitch=-60,
                    battery=100,
                ),
            )
        )
    sidecar.write_text(
        "".join(frame.model_dump_json() + "\n" for frame in frames),
        encoding="utf-8",
    )
    database = FrameDatabase(tmp_path / "frames.db")
    pipeline = SimulatedFramePipeline(frames)
    state = LiveRunner(
        clip_name="scenario",
        frames_jsonl=sidecar,
        image_root=clip_root,
        zones=_zones(),
        database=database,
        detector=pipeline,
        tracker=FixtureTracker(),
        captioner=pipeline,
        state_dir=tmp_path / "live",
        speed=10000,
        source_mode="simulated",
    ).run()

    record = json.loads(
        (clip_root / "live_detections.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    indexed = database.get_frame("scenario:F000000")
    assert indexed is not None
    assert indexed["provenance"] == "sim_mock"
    assert record["source"] == "simulated"
    assert record["provenance"] == "sim_mock"
    assert record["detections"][0]["cls"] == "truck"
    assert state["source"] == "simulated"
    assert state["provenance_mix"]["sim_mock"] == 2
    assert state["provenance_mix"]["sim_telemetry"] == 2
    assert (tmp_path / "live" / "preview.jpg").is_file()
    database.close()
