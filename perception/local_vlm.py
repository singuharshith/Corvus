"""Local VLM adapter boundary.

Purpose: support Florence-2, BLIP, or Qwen style local models later.
Inputs: FrameInput image or text fallback.
Outputs: SceneGraph or an explicit unavailable error.
"""

from perception.captioner import Captioner
from perception.schema import SceneGraph
from sim.schema import FrameInput


class LocalVLMCaptioner(Captioner):
    """Placeholder that fails explicitly until a model is installed."""

    def __init__(self, model_name: str = "not-configured") -> None:
        self.model_name = model_name

    def describe(self, frame: FrameInput) -> SceneGraph:
        raise RuntimeError(
            f"Local VLM '{self.model_name}' is not configured. "
            "Use MockCaptioner for offline execution."
        )
