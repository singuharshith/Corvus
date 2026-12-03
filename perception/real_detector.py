"""Local pretrained object detection and ByteTrack association."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import supervision as sv

from perception.detection import FrameDetections, ObjectClass, RawDetection, TrackedDetection
from perception.image_zones import ImageZone, ZoneDwellTracker, annotate_zones
from sim.schema import FrameInput


COCO_CLASS_MAP: dict[str, ObjectClass] = {
    "person": "person",
    "car": "car",
    "truck": "truck",
    "motorcycle": "motorbike",
    "motorbike": "motorbike",
    "van": "van",
    "bird": "animal",
    "cat": "animal",
    "dog": "animal",
    "horse": "animal",
    "sheep": "animal",
    "cow": "animal",
    "elephant": "animal",
    "bear": "animal",
    "zebra": "animal",
    "giraffe": "animal",
}


class FrameDetector(Protocol):
    def detect(self, image: np.ndarray) -> list[RawDetection]: ...


class YoloNanoDetector:
    """Run a local Ultralytics YOLO nano checkpoint and map COCO classes."""

    def __init__(
        self,
        weights_cache: str | Path,
        score_threshold: float = 0.35,
        device: str = "cpu",
        model_name: str = "yolo26n.pt",
        model: Any | None = None,
    ) -> None:
        if not 0 <= score_threshold <= 1:
            raise ValueError("score_threshold must be between 0 and 1")
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")
        if device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise ValueError("CUDA was requested but is not available.")
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")

        cache_path = Path(weights_cache)
        cache_path.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.score_threshold = score_threshold
        self.model_name = model_name
        self.is_pretrained = model is None
        if model is not None:
            self.model = model
            return

        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset

        model_path = Path(model_name).expanduser()
        if not model_path.is_absolute():
            model_path = cache_path / model_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_model_path = attempt_download_asset(model_path)
        self.model = YOLO(resolved_model_path)

    def detect(self, image: np.ndarray) -> list[RawDetection]:
        predictions = self.model.predict(
            source=image,
            conf=self.score_threshold,
            device=self.device,
            verbose=False,
        )
        if not predictions:
            return []
        prediction = predictions[0]
        boxes = prediction.boxes
        if boxes is None:
            return []

        coordinates = self._to_list(boxes.xyxy)
        class_ids = self._to_list(boxes.cls)
        confidences = self._to_list(boxes.conf)
        results: list[RawDetection] = []
        names = prediction.names
        for box, class_id, confidence in zip(coordinates, class_ids, confidences):
            if confidence < self.score_threshold:
                continue
            if isinstance(names, dict):
                detector_class = names.get(int(class_id), names.get(str(int(class_id))))
            elif 0 <= int(class_id) < len(names):
                detector_class = names[int(class_id)]
            else:
                continue
            if not isinstance(detector_class, str):
                continue
            mapped_class = COCO_CLASS_MAP.get(detector_class)
            if mapped_class is None:
                continue
            results.append(
                RawDetection(
                    cls=mapped_class,
                    detector_class=detector_class,
                    bbox=tuple(float(value) for value in box),
                    confidence=float(confidence),
                )
            )
        return results

    @staticmethod
    def _to_list(values: Any) -> list:
        if hasattr(values, "cpu"):
            values = values.cpu()
        if hasattr(values, "tolist"):
            values = values.tolist()
        return list(values)


class ByteTrackTracker:
    """Run a separate ByteTrack association per detector class."""

    def __init__(
        self,
        sample_rate: float = 1.0,
        track_activation_threshold: float = 0.25,
    ) -> None:
        if sample_rate <= 0 or not np.isfinite(sample_rate):
            raise ValueError("sample_rate must be a finite number greater than zero")
        if not 0 <= track_activation_threshold <= 1:
            raise ValueError("track_activation_threshold must be between 0 and 1")
        self.frame_rate = max(1, round(sample_rate))
        self.track_activation_threshold = track_activation_threshold
        self.trackers: dict[str, sv.ByteTrack] = {}
        self.global_track_ids: dict[tuple[str, int], int] = {}
        self.next_track_id = 1

    def update(self, detections: list[RawDetection]) -> list[TrackedDetection]:
        """Associate detections from the current sampled frame."""
        grouped: dict[str, list[tuple[int, RawDetection]]] = defaultdict(list)
        for index, detection in enumerate(detections):
            grouped[detection.detector_class].append((index, detection))

        output: list[TrackedDetection] = []
        class_names = sorted(set(self.trackers) | set(grouped))
        for class_name in class_names:
            tracker = self.trackers.setdefault(
                class_name,
                sv.ByteTrack(
                    track_activation_threshold=self.track_activation_threshold,
                    lost_track_buffer=900,
                    frame_rate=self.frame_rate,
                    minimum_consecutive_frames=1,
                ),
            )
            current = grouped.get(class_name, [])
            byte_detections = sv.Detections(
                xyxy=np.asarray(
                    [item.bbox for _, item in current],
                    dtype=np.float32,
                ).reshape((-1, 4)),
                confidence=np.asarray(
                    [item.confidence for _, item in current],
                    dtype=np.float32,
                ),
                data={"input_index": np.asarray([index for index, _ in current])},
            )
            tracked = tracker.update_with_detections(byte_detections)
            if len(tracked) == 0:
                continue
            if tracked.tracker_id is None:
                raise RuntimeError("ByteTrack returned detections without track IDs.")
            if tracked.confidence is None:
                raise RuntimeError("ByteTrack returned detections without confidence scores.")
            for input_index, local_track_id, box, confidence in zip(
                tracked.data["input_index"].tolist(),
                tracked.tracker_id.tolist(),
                tracked.xyxy.tolist(),
                tracked.confidence.tolist(),
            ):
                raw = detections[int(input_index)]
                local_key = (class_name, int(local_track_id))
                if local_key not in self.global_track_ids:
                    self.global_track_ids[local_key] = self.next_track_id
                    self.next_track_id += 1
                output.append(
                    TrackedDetection(
                        cls=raw.cls,
                        detector_class=raw.detector_class,
                        bbox=tuple(float(value) for value in box),
                        confidence=float(confidence),
                        track_id=self.global_track_ids[local_key],
                    )
                )
        return output


def detect_sidecar(
    frames_jsonl: str | Path,
    detector: FrameDetector,
    tracker: ByteTrackTracker,
    output_path: str | Path | None = None,
    zones: list[ImageZone] | None = None,
) -> tuple[Path, int]:
    """Write one tracked detection record per frame without retaining frames in memory."""
    sidecar_path = Path(frames_jsonl).resolve()
    root = sidecar_path.parent
    destination = Path(output_path) if output_path is not None else root / "detections.jsonl"
    temporary_path = destination.with_suffix(destination.suffix + ".tmp")
    frame_count = 0
    dwell_tracker = ZoneDwellTracker()

    try:
        with sidecar_path.open("r", encoding="utf-8") as source, temporary_path.open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as target:
            for line_number, line in enumerate(source, start=1):
                frame = FrameInput.model_validate_json(line)
                if frame.source != "real":
                    raise ValueError(f"{sidecar_path}:{line_number} is not marked source=real")
                image_path = (root / frame.image).resolve()
                try:
                    image_path.relative_to(root)
                except ValueError as exc:
                    raise ValueError(
                        f"Frame image path must stay inside {root}: {frame.image}"
                    ) from exc
                image = cv2.imread(str(image_path))
                if image is None:
                    raise FileNotFoundError(f"Could not read real frame image: {image_path}")
                height, width = image.shape[:2]
                detected = detector.detect(image)
                tracked = tracker.update(detected)
                if zones:
                    tracked = annotate_zones(
                        tracked,
                        width,
                        height,
                        frame.ts,
                        zones,
                        dwell_tracker,
                    )
                record = FrameDetections(
                    frame_id=frame.frame_id,
                    ts=frame.ts,
                    width=width,
                    height=height,
                    scene_change_score=frame.scene_change_score,
                    detections=tracked,
                )
                target.write(record.model_dump_json() + "\n")
                frame_count += 1

        if frame_count == 0:
            raise ValueError(f"Frame sidecar is empty: {sidecar_path}")
        temporary_path.replace(destination)
        return destination, frame_count
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
