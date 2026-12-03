"""Rolling working memory.

Purpose: keep the latest observations available for immediate reasoning.
Inputs: MemoryEvent records.
Outputs: bounded in-order event list.
"""

from collections import deque

from memory.consolidation import MemoryEvent


class WorkingMemory:
    """Fixed-capacity working window."""

    def __init__(self, capacity: int = 20) -> None:
        self.capacity = capacity
        self.items: deque[MemoryEvent] = deque(maxlen=capacity)

    def add(self, event: MemoryEvent) -> None:
        self.items.append(event)

    def clear(self) -> None:
        self.items.clear()
