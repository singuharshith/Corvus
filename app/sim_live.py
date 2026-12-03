"""Offline live-replay adapters for generated scenario frames."""

from __future__ import annotations

import re

import numpy as np

from fusion.zone_mapping import PROPERTY, zone_center
from perception.detection import RawDetection, TrackedDetection
from perception.groq_vlm import VLMResult
from perception.image_zones import ImageZone
from perception.mock import MockCaptioner
from perception.schema import DetectedObject, SceneGraph
from sim.schema import FrameInput


class SimulatedFramePipeline:
    """Provide deterministic detections and captions without network access."""

    def __init__(self, frames: list[FrameInput]) -> None:
        self.frames = frames
        self.captioner = MockCaptioner(seed=42, miss_rate=0, attribute_error_rate=0)
        self.frame_index = 0
        self.current_graph: SceneGraph | None = None

    def detect(self, image: np.ndarray) -> list[RawDetection]:
        if self.frame_index >= len(self.frames):
            raise RuntimeError("Simulated live replay consumed more frames than its sidecar.")
        frame = self.frames[self.frame_index]
        self.frame_index += 1
        self.current_graph = self.captioner.describe(frame)
        height, width = image.shape[:2]
        zone = next(
            (
                name
                for name in PROPERTY["zones"]
                if re.search(rf"\b{re.escape(name)}\b", frame.frame_text, re.IGNORECASE)
            ),
            None,
        )
        detections = []
        for item in self.current_graph.objects:
            if zone is None:
                center_x, center_y = width * 0.5, height * 0.5
            else:
                x, y = zone_center(zone)
                center_x, center_y = x / 100 * width, (1 - y / 75) * height
            box_width = max(10, width * 0.07)
            box_height = max(10, height * 0.07)
            detections.append(
                RawDetection(
                    cls=item.cls,
                    detector_class="motorcycle" if item.cls == "motorbike" else item.cls,
                    bbox=(
                        center_x - box_width / 2,
                        center_y - box_height,
                        center_x + box_width / 2,
                        center_y,
                    ),
                    confidence=item.confidence,
                )
            )
        return detections

    def describe_real(
        self,
        frame: FrameInput,
        detections: list[TrackedDetection],
    ) -> VLMResult:
        """Adapt simulator annotations to the live runner's captioner interface."""
        graph = self.current_graph
        if graph is None:
            raise RuntimeError("Simulated captioning was called before frame detection.")
        remaining = list(graph.objects)
        objects: list[DetectedObject] = []
        for detection in detections:
            match_index = next(
                (
                    index
                    for index, item in enumerate(remaining)
                    if item.cls == detection.cls
                ),
                None,
            )
            attributes: dict[str, str] = {}
            action = "unknown"
            confidence = detection.confidence
            if match_index is not None:
                source_object = remaining.pop(match_index)
                attributes = source_object.attributes
                action = source_object.action
                confidence = source_object.confidence
            objects.append(
                DetectedObject(
                    local_id=f"track-{detection.track_id}",
                    cls=detection.cls,
                    attributes=attributes,
                    action=action,
                    confidence=confidence,
                    bbox=detection.bbox,
                    zone=detection.zone,
                )
            )
        simulated_graph = SceneGraph(
            frame_id=frame.frame_id,
            ts=frame.ts,
            objects=objects,
            ambient=graph.ambient,
            visible_text=graph.visible_text,
            caption=graph.caption,
            source="sim_mock",
            latency_ms=graph.latency_ms,
        )
        return VLMResult(
            graph=simulated_graph,
            cache_hit=False,
            api_calls=0,
            latency_ms=0,
            vlm_failed=False,
        )


def simulated_image_zones() -> list[ImageZone]:
    """Map the simulator's property polygons into normalized image coordinates."""
    zones = []
    for name, config in PROPERTY["zones"].items():
        zones.append(
            ImageZone(
                name=name,
                polygon=[
                    (x / 100, 1 - y / 75)
                    for x, y in config["polygon"]
                ],
                sensitivity=config["sensitivity"],
                restricted_hours=config["restricted_hours"],
            )
        )
    return zones
