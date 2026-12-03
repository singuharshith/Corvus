"""Captioner port interface.

Purpose: isolate scene interpretation behind one replaceable adapter.
Inputs: a simulator FrameInput.
Outputs: a validated SceneGraph.
"""

from abc import ABC, abstractmethod

from perception.schema import SceneGraph
from sim.schema import FrameInput


class Captioner(ABC):
    """Base interface for mock, local, and hosted VLM implementations."""

    @abstractmethod
    def describe(self, frame: FrameInput) -> SceneGraph:
        """Return a structured scene graph for one frame."""
        raise NotImplementedError
