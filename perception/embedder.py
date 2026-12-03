"""Embedding port and deterministic hash adapter.

Purpose: provide frame-text vectors without mandatory model downloads.
Inputs: text.
Outputs: fixed-length float vectors.
"""

from abc import ABC, abstractmethod
import hashlib
import math


class Embedder(ABC):
    """Base interface for text embedding implementations."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return one embedding vector."""
        raise NotImplementedError


class HashEmbedder(Embedder):
    """Deterministic normalized hashing fallback for offline tests."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for offset in range(0, min(8, len(digest)), 2):
                index = int.from_bytes(digest[offset : offset + 2], "big") % self.dimensions
                sign = 1.0 if digest[offset] % 2 == 0 else -1.0
                vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]
