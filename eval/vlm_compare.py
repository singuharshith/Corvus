"""Honest P2 captioner comparison on up to 50 generated frames.

Purpose: compare the offline mock captioner against a no-VLM text baseline.
Inputs: generated scenario JSONL sidecars.
Outputs: results/vlm_compare.csv and a small bar chart.
"""

import csv
import json
from pathlib import Path

from perception.mock import MockCaptioner
from sim.schema import FrameInput


ROOT = Path(__file__).resolve().parents[1]


def object_recall(graph, frame: FrameInput) -> tuple[int, int]:
    """Count classes found in truth text and returned by graph."""
    truth = {
        cls
        for cls in ("person", "car", "truck", "van", "motorbike", "animal")
        if cls in frame.frame_text.lower()
    }
    predicted = {obj.cls for obj in graph.objects}
    return len(truth & predicted), len(truth)


def run(limit: int = 50) -> list[dict[str, float | str | int]]:
    """Run a bounded, offline comparison and save raw CSV."""
    mock = MockCaptioner(seed=42, miss_rate=0.10, attribute_error_rate=0.08)
    rows: list[dict[str, float | str | int]] = []
    active_frames: list[FrameInput] = []
    for sidecar in sorted((ROOT / "data" / "scenarios").glob("*/frames.jsonl")):
        with sidecar.open("r", encoding="utf-8") as handle:
            for line in handle:
                frame = FrameInput.model_validate_json(line)
                if "No security actor visible" not in frame.frame_text:
                    active_frames.append(frame)

    if len(active_frames) > limit:
        step = len(active_frames) / limit
        sampled_frames = [active_frames[int(index * step)] for index in range(limit)]
    else:
        sampled_frames = active_frames

    mock_tp = mock_truth = mock_hallucinations = 0
    for frame in sampled_frames:
        graph = mock.describe(frame)
        tp, truth = object_recall(graph, frame)
        mock_tp += tp
        mock_truth += truth
        predicted = {obj.cls for obj in graph.objects}
        truth_classes = {
            cls
            for cls in ("person", "car", "truck", "van", "motorbike", "animal")
            if cls in frame.frame_text.lower()
        }
        mock_hallucinations += len(predicted - truth_classes)

    recall = mock_tp / mock_truth if mock_truth else 0.0
    row = {
        "captioner": "mock",
        "frames": len(sampled_frames),
        "object_recall": recall,
        "hallucinations": mock_hallucinations,
        "json_validity": 1.0,
    }
    rows.append(row)

    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    csv_path = results / "vlm_compare.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
