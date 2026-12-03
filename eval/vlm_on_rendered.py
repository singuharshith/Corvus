"""Evaluate Groq vision on unlabelled synthetic renders without exposing ground truth."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import tempfile

import cv2
import yaml

from perception.real_detector import ByteTrackTracker, YoloNanoDetector
from perception.groq_vlm import GroqVLMCaptioner
from sim.render import render_frame
from sim.scenario_runner import run_scenario
from sim.schema import FrameInput


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = (
    "S02_midnight_loiter",
    "S03_slow_casing",
    "S04_lookalike_truck",
    "S05_cat_at_night",
    "S10_two_visits_truck",
    "S11_heldout_fence_climb",
    "S12_heldout_lookalike_truck",
    "S13_heldout_animal_night",
    "S14_heldout_daytime_car",
)
OBJECT_CLASSES = ("person", "truck", "car", "van", "motorbike", "cat", "dog", "animal")
COLORS = ("blue", "brown", "white", "gray", "black", "red")
UNMEASURED_METRICS = {
    "object_recall": None,
    "class_accuracy": None,
    "color_attribute_accuracy": None,
    "hallucination_rate": None,
    "unknown_rate": None,
    "json_validity": None,
    "median_latency_ms": None,
}


def _sample_evenly(frames: list[FrameInput], count: int) -> list[FrameInput]:
    if count <= 0 or not frames:
        return []
    if len(frames) <= count:
        return frames
    step = (len(frames) - 1) / (count - 1) if count > 1 else 0
    return [frames[round(index * step)] for index in range(count)]


def _sample_frames(frames: list[FrameInput], count: int) -> list[FrameInput]:
    active = [frame for frame in frames if "No security actor visible" not in frame.frame_text]
    empty = [frame for frame in frames if "No security actor visible" in frame.frame_text]
    active_count = min(len(active), (count + 1) // 2)
    chosen = _sample_evenly(active, active_count)
    chosen.extend(_sample_evenly(empty, count - len(chosen)))
    chosen_ids = {frame.frame_id for frame in chosen}
    remaining = [frame for frame in frames if frame.frame_id not in chosen_ids]
    chosen.extend(_sample_evenly(remaining, count - len(chosen)))
    return sorted(chosen[:count], key=lambda frame: frame.ts)


def _ground_truth(frame: FrameInput) -> tuple[list[str], str | None]:
    text = frame.frame_text.lower()
    classes = [name for name in OBJECT_CLASSES if re.search(rf"\b{name}\b", text)]
    classes = ["animal" if name in {"cat", "dog"} else name for name in classes]
    color = next((name for name in COLORS if re.search(rf"\b{name}\b", text)), None)
    return classes, color


def _ensure_frames(scenario: str, temp_root: Path) -> list[FrameInput]:
    if scenario.startswith(("S11_", "S12_", "S13_", "S14_")):
        path = ROOT / "scenarios" / "heldout" / f"{scenario}.yaml"
        return run_scenario(path, temp_root / scenario, render_images=False)
    sidecar = ROOT / "data" / "scenarios" / scenario / "frames.jsonl"
    with sidecar.open("r", encoding="utf-8") as handle:
        return [FrameInput.model_validate_json(line) for line in handle if line.strip()]


def _write_report(report: dict) -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "vlm_on_rendered.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics = report.get("metrics") or {}
    lines = [
        "# Groq VLM on rendered frames",
        "",
        f"Status: **{report['status']}**. Model: `{report['model']}`.",
        "",
        report["note"],
        "",
        f"Frames selected: {report['frames_selected']}; processed: {report['frames_processed']}; "
        f"valid JSON responses: {report['valid_json_responses']}; cache hits: {report['cache_hits']}.",
        "",
        "## Metrics",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]
    for key in (
        "object_recall",
        "class_accuracy",
        "color_attribute_accuracy",
        "hallucination_rate",
        "unknown_rate",
        "json_validity",
        "median_latency_ms",
    ):
        value = metrics.get(key)
        label = {
            "json_validity": "JSON validity",
            "median_latency_ms": "Median latency",
        }.get(key, key.replace("_", " ").title())
        if value is None:
            rendered_value = "Not measured"
        elif key == "json_validity":
            rendered_value = f"{value:.2%}"
        elif key == "median_latency_ms":
            rendered_value = f"{value:.1f} ms"
        else:
            rendered_value = f"{value:.2%}"
        lines.append(f"| {label} | {rendered_value} |")
    lines.extend(["", "## Five frame/caption examples", ""])
    examples = report.get("examples", [])
    if examples:
        for item in examples[:5]:
            lines.append(
                f"- `{item['frame_id']}` ({item['scenario']}): "
                f"truth={item['ground_truth_classes']}; caption={item['caption']}"
            )
    else:
        lines.append("No successful VLM captions were returned; no examples are available.")
    lines.extend(
        [
            "",
            "The render is intentionally unannotated. The offline scorer reads scenario truth only "
            "after captioning. Since VLM objects are constrained to YOLO-supplied tracks, class "
            "and absent-object measures are end-to-end detector-plus-captioner metrics, not "
            "independent VLM detection metrics.",
            "",
        ]
    )
    (results_dir / "vlm_on_rendered.md").write_text("\n".join(lines), encoding="utf-8")


def run(limit: int = 60, cached_only: bool = False) -> dict:
    if limit < len(SCENARIOS):
        raise ValueError(f"limit must be at least {len(SCENARIOS)} to include every scenario")
    report: dict = {
        "status": "blocked",
        "model": "qwen/qwen3.8-27b",
        "frames_selected": 0,
        "frames_processed": 0,
        "valid_json_responses": 0,
        "cache_hits": 0,
        "api_preflight": "not_run",
        "cached_only": cached_only,
        "api_calls": 0,
        "metrics": dict(UNMEASURED_METRICS),
        "examples": [],
        "note": "",
        "scenarios": list(SCENARIOS),
    }
    try:
        captioner = GroqVLMCaptioner.from_environment(
            image_root=ROOT,
            cache_dir=ROOT / "data" / "vlm_cache",
        )
        report["model"] = captioner.model
        if cached_only:
            captioner.cache_only = True
            report["api_preflight"] = "skipped_cached_only"
            print("VLM dry-run estimate: offline cached-only scoring; 0 API calls.")
        else:
            estimate = captioner.estimate_budget(limit)
            print(f"VLM dry-run estimate: {estimate}")
            captioner.check_connection()
            report["api_preflight"] = "passed"
    except (OSError, RuntimeError, ValueError) as exc:
        report["api_preflight"] = f"blocked: {exc}"
        report["note"] = f"VLM API preflight failed before any rendered frame was sent: {exc}"
        _write_report(report)
        return report
    try:
        detector = YoloNanoDetector(
            weights_cache=ROOT / "data" / "models",
            score_threshold=0.25,
            device="cpu",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        report["note"] = f"Setup blocked before sampling: {exc}"
        _write_report(report)
        return report

    per_scenario = [limit // len(SCENARIOS)] * len(SCENARIOS)
    for index in range(limit % len(SCENARIOS)):
        per_scenario[index] += 1
    truth_total = prediction_total = matched_total = hallucinations = 0
    color_total = color_correct = unknown_total = attribute_total = 0
    latencies: list[float] = []
    with tempfile.TemporaryDirectory(prefix="corvus-vlm-rendered-") as directory:
        temp_root = Path(directory)
        selected: list[tuple[str, FrameInput]] = []
        for scenario, quota in zip(SCENARIOS, per_scenario):
            try:
                frames = _ensure_frames(scenario, temp_root)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                report["note"] = f"Could not load {scenario}: {exc}"
                _write_report(report)
                return report
            selected.extend((scenario, frame) for frame in _sample_frames(frames, quota))
        report["frames_selected"] = len(selected)
        current_scenario = ""
        tracker = ByteTrackTracker(sample_rate=1.0)
        for index, (scenario, source_frame) in enumerate(selected):
            if scenario != current_scenario:
                tracker = ByteTrackTracker(sample_rate=1.0)
                current_scenario = scenario
            image_path = temp_root / scenario / "unlabelled" / f"{index:06d}.png"
            render_frame(source_frame, image_path, include_annotations=False)
            image = cv2.imread(str(image_path))
            if image is None:
                report["note"] = f"Could not read rendered frame {image_path.name}."
                break
            tracked = tracker.update(detector.detect(image))
            frame = source_frame.model_copy(
                update={
                    "frame_id": f"{scenario}:{source_frame.frame_id}",
                    "image": str(image_path),
                }
            )
            result = captioner.describe_real(frame, tracked)
            report["frames_processed"] += 1
            report["cache_hits"] += int(result.cache_hit)
            if result.vlm_failed:
                report["note"] = (
                    f"Stopped on the first VLM failure at {frame.frame_id}: "
                    f"{result.failure_reason}"
                )
                break
            report["valid_json_responses"] += 1
            report["api_calls"] += result.api_calls
            if result.api_calls > 0 and result.latency_ms > 0:
                latencies.append(result.latency_ms)
            expected, expected_color = _ground_truth(source_frame)
            predicted = [obj.cls for obj in result.graph.objects]
            matched = sum((Counter(expected) & Counter(predicted)).values())
            truth_total += len(expected)
            prediction_total += len(predicted)
            matched_total += matched
            hallucinations += len(predicted) - matched
            if expected_color:
                candidates = [
                    obj for obj in result.graph.objects
                    if obj.cls in expected or (obj.cls == "animal" and "animal" in expected)
                ]
                color_total += 1
                if candidates and candidates[0].attributes.get("color", "").lower() == expected_color:
                    color_correct += 1
            for obj in result.graph.objects:
                attribute_total += len(obj.attributes)
                unknown_total += sum(value.lower() == "unknown" for value in obj.attributes.values())
            if len(report["examples"]) < 5:
                report["examples"].append(
                    {
                        "scenario": scenario,
                        "frame_id": frame.frame_id,
                        "ground_truth_classes": expected,
                        "caption": result.graph.caption,
                    }
                )

    processed = report["valid_json_responses"]
    if cached_only and report["cache_hits"] == report["valid_json_responses"] == 22:
        report["status"] = "completed_cached_only"
        report["note"] = (
            "Scored exactly 22 valid cached responses offline; no rendered frame was sent "
            "to the provider. Fresh successful-call latency is unavailable."
        )
    elif (
        not report["note"]
        and report["frames_processed"] == report["frames_selected"]
        and report["frames_processed"] == processed
    ):
        report["status"] = "completed"
        report["note"] = (
            "All selected rendered frames were processed. These are top-down synthetic images, "
            "not real footage."
        )
    if processed:
        report["metrics"] = {
            "object_recall": matched_total / truth_total if truth_total else None,
            "class_accuracy": matched_total / prediction_total if prediction_total else None,
            "color_attribute_accuracy": color_correct / color_total if color_total else None,
            "hallucination_rate": hallucinations / prediction_total if prediction_total else None,
            "unknown_rate": unknown_total / attribute_total if attribute_total else None,
            "json_validity": processed / report["frames_processed"],
            "median_latency_ms": statistics.median(latencies) if latencies else None,
            "class_accuracy_source": "YOLO-owned class; VLM schema cannot change a track class",
        }
    else:
        report["metrics"] = dict(UNMEASURED_METRICS)
    _write_report(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="score cache hits only and never call the VLM provider",
    )
    args = parser.parse_args()
    report = run(args.limit, cached_only=args.cached_only)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
