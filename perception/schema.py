"""Structured vision perception schemas.

Purpose: define Pydantic data returned by every mock, local, or API captioner.
Inputs: frame text or image.
Outputs: scene graph JSON with detected objects and untrusted visible text.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DetectedObject(BaseModel):
    """One detected object in one frame."""

    local_id: str
    cls: Literal["person", "car", "truck", "van", "motorbike", "animal", "other"]
    attributes: dict[str, str]
    action: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float] | None = None
    zone: str | None = None


class SceneGraph(BaseModel):
    """Validated structured result from a captioner."""

    frame_id: str
    ts: datetime
    objects: list[DetectedObject]
    ambient: dict[str, str]
    visible_text: list[str]
    caption: str
    source: Literal[
        "mock",
        "sim_mock",
        "local_vlm",
        "api_vlm",
        "real_vlm",
        "real_detector",
    ]
    latency_ms: float = Field(ge=0)
