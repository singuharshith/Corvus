"""Structured detector and tracker records for real video."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


ObjectClass = Literal["person", "car", "truck", "van", "motorbike", "animal", "other"]


class RawDetection(BaseModel):
    """Detector output before temporal association; bbox is pixel xyxy."""

    cls: ObjectClass
    detector_class: str
    bbox: tuple[float, float, float, float]
    confidence: float = Field(ge=0, le=1)


class TrackedDetection(RawDetection):
    """Detection linked to a local, clip-scoped ByteTrack identity."""

    track_id: int = Field(ge=1)
    zone: str | None = None
    zone_confidence: float | None = Field(default=None, ge=0, le=1)
    dwell_s: float | None = Field(default=None, ge=0)
    vlm_failed: bool = False
    vlm_error: str | None = None
    vlm_latency_ms: float | None = Field(default=None, ge=0)
    vlm_cache_hit: bool = False


class FrameDetections(BaseModel):
    """Real detector output for one sampled video frame."""

    frame_id: str
    ts: datetime
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source: Literal["real", "simulated"] = "real"
    provenance: Literal["real_detector", "sim_mock"] = "real_detector"
    scene_change_score: float | None = Field(default=None, ge=0, le=1)
    vlm_failed: bool = False
    vlm_error: str | None = None
    vlm_status: Literal["not_requested", "answered", "failed", "vlm_skipped_quota"] = (
        "not_requested"
    )
    vlm_latency_ms: float = Field(default=0, ge=0)
    vlm_cache_hit: bool = False
    detections: list[TrackedDetection]
