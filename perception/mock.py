"""Deterministic mock VLM for offline perception tests.

Purpose: parse frame text into scene graphs and inject reproducible noise.
Inputs: simulator FrameInput records.
Outputs: validated SceneGraph records.
"""

import random
import re
import time

from perception.captioner import Captioner
from perception.schema import DetectedObject, SceneGraph
from sim.schema import FrameInput


CLASS_PATTERNS = {
    "person": "person",
    "car": "car",
    "truck": "truck",
    "van": "van",
    "motorbike": "motorbike",
    "animal": "cat|dog|animal",
}


class MockCaptioner(Captioner):
    """Parse ground-truth frame text with configurable miss and attribute noise."""

    def __init__(
        self,
        seed: int = 42,
        miss_rate: float = 0.10,
        attribute_error_rate: float = 0.08,
    ) -> None:
        self.rng = random.Random(seed)
        self.miss_rate = miss_rate
        self.attribute_error_rate = attribute_error_rate

    def describe(self, frame: FrameInput) -> SceneGraph:
        started = time.perf_counter()
        text = frame.frame_text
        objects: list[DetectedObject] = []

        for index, (cls, pattern) in enumerate(CLASS_PATTERNS.items(), start=1):
            if not re.search(rf"\b(?:{pattern})\b", text, flags=re.IGNORECASE):
                continue
            if self.rng.random() < self.miss_rate:
                continue

            attributes: dict[str, str] = {}
            for attribute in ("blue", "brown", "white", "gray", "black", "dark"):
                if re.search(rf"\b{attribute}\b", text, flags=re.IGNORECASE):
                    attributes["color"] = "blue" if attribute == "blue" else attribute
                    break
            for make in ("Ford", "Honda"):
                if re.search(rf"\b{make}\b", text, flags=re.IGNORECASE):
                    attributes["make"] = make
            for model in ("F150", "City"):
                if re.search(rf"\b{model}\b", text, flags=re.IGNORECASE):
                    attributes["model"] = model
            if "dark hoodie" in text.lower():
                attributes["clothing"] = "dark hoodie"

            if attributes and self.rng.random() < self.attribute_error_rate:
                key = self.rng.choice(list(attributes))
                attributes[key] = "unknown"

            action_match = re.search(
                r"\b(standing|walking|walking_away|parked|entering|leaving|climbing|working|static)\b",
                text,
                flags=re.IGNORECASE,
            )
            action = action_match.group(1).lower() if action_match else "unknown"
            objects.append(
                DetectedObject(
                    local_id=f"o{index}",
                    cls=cls,
                    attributes=attributes,
                    action=action,
                    confidence=round(max(0.0, min(1.0, 0.95 - self.rng.uniform(0.0, 0.12))), 3),
                )
            )

        visible_text: list[str] = []
        sign_match = re.search(r"Sign says (.+?)(?:\.|$)", text, flags=re.IGNORECASE)
        if sign_match:
            visible_text.append(sign_match.group(1).strip())

        hour = frame.ts.hour
        light = "night" if hour < 6 or hour >= 20 else "day"
        if 18 <= hour < 20:
            light = "dusk"
        caption = frame.frame_text
        latency_ms = (time.perf_counter() - started) * 1000
        return SceneGraph(
            frame_id=frame.frame_id,
            ts=frame.ts,
            objects=objects,
            ambient={"light": light, "weather": "unknown"},
            visible_text=visible_text,
            caption=caption,
            source="mock",
            latency_ms=latency_ms,
        )
