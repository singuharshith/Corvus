"""Flat cosine vector store fallback.

Purpose: provide deterministic semantic-style nearest-neighbor search.
Inputs: frame key and fixed-length vector.
Outputs: ranked frame keys.
"""

import json
import math
from pathlib import Path


class VectorStore:
    """No-dependency flat vector store suitable for the demo scale."""

    def __init__(self, path: str | Path, defer_writes: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.defer_writes = defer_writes
        self.vectors: dict[str, list[float]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    self.vectors[record["key"]] = record["vector"]

    def add(self, key: str, vector: list[float]) -> None:
        if key in self.vectors:
            if self.vectors[key] != vector:
                raise ValueError(f"Vector key {key!r} already exists with different contents.")
            return
        self.vectors[key] = vector
        if self.defer_writes:
            return
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "vector": vector}) + "\n")

    def remove(self, key: str) -> None:
        """Remove a stale vector and compact the on-disk flat index."""
        if key not in self.vectors:
            return
        del self.vectors[key]
        if self.defer_writes:
            return
        self.save()

    def save(self) -> None:
        """Persist the current vector map as a compact JSONL file."""
        content = "".join(
            json.dumps({"key": item_key, "vector": vector}) + "\n"
            for item_key, vector in self.vectors.items()
        )
        self.path.write_text(content, encoding="utf-8")

    @staticmethod
    def cosine(left: list[float], right: list[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)

    def nearest(self, vector: list[float], limit: int = 10) -> list[tuple[str, float]]:
        ranked = [
            (key, self.cosine(vector, candidate))
            for key, candidate in self.vectors.items()
        ]
        return sorted(ranked, key=lambda item: (-item[1], item[0]))[:limit]
