"""Surprise-gated keyframe selection.

Purpose: reduce full vector and reasoning cost while indexing every frame.
Inputs: scene tuple, embedding, and timestamp.
Outputs: accept/reject decision.
"""

from datetime import datetime
import math


class KeyframeGate:
    """Select keyframes by embedding distance, tuple change, or time gap."""

    def __init__(self, tau: float = 0.35, max_gap_s: float = 60.0) -> None:
        self.tau = tau
        self.max_gap_s = max_gap_s
        self.last_tuple: str | None = None
        self.last_scene_set: str | None = None
        self.last_zone: str | None = None
        self.last_embedding: list[float] | None = None
        self.last_ts: datetime | None = None
        self.last_keyframe_id: str | None = None
        self.last_trigger_reasons: tuple[str, ...] = ()

    @staticmethod
    def cosine(left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)

    def accept(
        self,
        scene_tuple: str,
        embedding: list[float],
        ts: datetime,
        alert_trigger: bool = False,
        frame_id: str | None = None,
        scene_set: str | None = None,
        zone: str | None = None,
    ) -> bool:
        if self.last_ts is None:
            reasons = ["first_frame"]
        else:
            tuple_changed = (
                scene_tuple != self.last_tuple
                if scene_set is None
                else scene_set != self.last_scene_set
            )
            if tuple_changed:
                reasons = ["set_change"]
            else:
                reasons = []
            if zone is not None and self.last_zone is not None and zone != self.last_zone:
                reasons.append("zone_change")
            distance = 1.0 - self.cosine(embedding, self.last_embedding or [])
            gap_s = (ts - self.last_ts).total_seconds()
            if distance > self.tau:
                reasons.append("embedding_distance")
            if gap_s >= self.max_gap_s:
                reasons.append("max_gap_s")
            if alert_trigger:
                reasons.append("alert_trigger")

        self.last_trigger_reasons = tuple(reasons)
        accepted = bool(reasons)
        if accepted:
            self.last_tuple = scene_tuple
            self.last_scene_set = scene_set
            self.last_zone = zone
            self.last_embedding = embedding
            self.last_ts = ts
            if frame_id is not None:
                self.last_keyframe_id = frame_id
        return accepted
