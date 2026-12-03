"""Focused tests for local real-frame detection output and tracking."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from perception.detection import RawDetection
from perception.image_zones import ImageZone
from perception.real_detector import (
    ByteTrackTracker,
    COCO_CLASS_MAP,
    YoloNanoDetector,
    detect_sidecar,
)
from sim.schema import FrameInput


class SequenceDetector:
    def __init__(self) -> None:
        self.index = 0

    def detect(self, image: np.ndarray) -> list[RawDetection]:
        del image
        offset = self.index
        self.index += 1
        return [
            RawDetection(
                cls="car",
                detector_class="car",
                bbox=(20 + offset, 20, 80 + offset, 70),
                confidence=0.95,
            )
        ]


def test_coco_classes_map_into_corvus_schema():
    assert COCO_CLASS_MAP["motorcycle"] == "motorbike"
    assert COCO_CLASS_MAP["motorbike"] == "motorbike"
    assert COCO_CLASS_MAP["dog"] == "animal"
    assert COCO_CLASS_MAP["van"] == "van"


def test_yolo_nano_detector_maps_supported_classes_and_uses_cpu(tmp_path):
    class FakeModel:
        names = {
            0: "person",
            2: "car",
            7: "truck",
            3: "motorcycle",
            16: "dog",
            99: "van",
            5: "bus",
        }

        def __init__(self):
            self.call = None

        def predict(self, **kwargs):
            self.call = kwargs
            boxes = SimpleNamespace(
                xyxy=np.asarray(
                    [
                        [0, 0, 10, 10],
                        [10, 0, 20, 10],
                        [20, 0, 30, 10],
                        [30, 0, 40, 10],
                        [40, 0, 50, 10],
                        [50, 0, 60, 10],
                        [60, 0, 70, 10],
                    ]
                ),
                cls=np.asarray([0, 2, 7, 3, 16, 99, 5]),
                conf=np.asarray([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]),
            )
            return [SimpleNamespace(boxes=boxes, names=self.names)]

    model = FakeModel()
    detector = YoloNanoDetector(
        weights_cache=tmp_path / "model-cache",
        score_threshold=0.5,
        device="cpu",
        model=model,
    )

    detections = detector.detect(np.zeros((80, 120, 3), dtype=np.uint8))

    assert model.call["device"] == "cpu"
    assert model.call["conf"] == 0.5
    assert not detector.is_pretrained
    assert [item.cls for item in detections] == [
        "person",
        "car",
        "truck",
        "motorbike",
        "animal",
        "van",
    ]


def test_tracker_namespaces_ids_across_detector_classes():
    tracker = ByteTrackTracker(sample_rate=1)
    detections = [
        RawDetection(
            cls="car",
            detector_class="car",
            bbox=(20, 20, 80, 70),
            confidence=0.95,
        ),
        RawDetection(
            cls="person",
            detector_class="person",
            bbox=(20, 20, 80, 70),
            confidence=0.95,
        ),
    ]

    tracked = tracker.update(detections)

    assert len(tracked) == 2
    assert len({item.track_id for item in tracked}) == 2


def test_tracker_keeps_identity_after_temporary_detection_gap():
    tracker = ByteTrackTracker(sample_rate=1)
    detection = RawDetection(
        cls="car",
        detector_class="car",
        bbox=(20, 20, 80, 70),
        confidence=0.95,
    )
    first = tracker.update([detection])[0].track_id

    for _ in range(29):
        assert tracker.update([]) == []

    returned = tracker.update([detection])[0].track_id
    assert returned == first


def test_detection_sidecar_records_real_provenance_and_stable_track_id(tmp_path: Path):
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    sidecar = tmp_path / "frames.jsonl"
    start = datetime(2026, 3, 16, 18, 0, tzinfo=timezone.utc)
    records = []
    for index in range(2):
        image_path = frame_dir / f"F{index:06d}.jpg"
        assert cv2.imwrite(str(image_path), np.zeros((100, 120, 3), dtype=np.uint8))
        records.append(
            FrameInput(
                frame_id=f"F{index:06d}",
                ts=start + timedelta(seconds=index),
                image=f"frames/{image_path.name}",
                frame_text="",
                telemetry=None,
                source="real",
                scene_change_score=0.0,
            )
        )
    sidecar.write_text(
        "".join(record.model_dump_json() + "\n" for record in records),
        encoding="utf-8",
    )

    output, count = detect_sidecar(
        sidecar,
        SequenceDetector(),
        ByteTrackTracker(sample_rate=1),
        zones=[
            ImageZone(
                name="driveway",
                polygon=[(0.25, 0.65), (0.55, 0.65), (0.55, 0.75), (0.25, 0.75)],
                sensitivity=1,
            )
        ],
    )
    result = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert count == 2
    assert [record["provenance"] for record in result] == ["real_detector", "real_detector"]
    assert [record["source"] for record in result] == ["real", "real"]
    assert result[0]["detections"][0]["track_id"] == result[1]["detections"][0]["track_id"]
    assert [record["detections"][0]["zone"] for record in result] == ["driveway", "driveway"]
    assert [record["detections"][0]["dwell_s"] for record in result] == [0.0, 1.0]


def test_detection_sidecar_rejects_simulated_source(tmp_path: Path):
    sidecar = tmp_path / "frames.jsonl"
    sidecar.write_text(
        FrameInput(
            frame_id="F000000",
            ts=datetime(2026, 3, 16, tzinfo=timezone.utc),
            image="missing.jpg",
            frame_text="",
            telemetry=None,
            source="simulated",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="source=real"):
        detect_sidecar(sidecar, SequenceDetector(), ByteTrackTracker())
