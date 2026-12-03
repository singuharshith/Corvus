"""Pydantic schemas for simulator inputs and generated frames.

Purpose: define telemetry and frame records shared by simulation and fusion.
Inputs: scenario actors and telemetry settings.
Outputs: immutable-style Pydantic records for pipeline processing.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Telemetry(BaseModel):
    """Pose and platform health at one frame."""

    x: float
    y: float
    alt: float
    heading: float
    gimbal_pitch: float
    battery: float = Field(ge=0, le=100)
    gps_hdop: float = Field(default=0.8, ge=0)
    speed: float = 0.0
    state: str = "patrol"
    provenance: Literal["sim_telemetry"] = "sim_telemetry"


class FrameInput(BaseModel):
    """One frame from the simulator or a real-video sidecar."""

    frame_id: str
    ts: datetime
    image: str
    frame_text: str
    telemetry: Telemetry | None = None
    source: Literal["simulated", "real"] = "simulated"
    assumed_wallclock: bool = False
    scene_change_score: float | None = Field(default=None, ge=0, le=1)
