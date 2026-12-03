"""Measured A-E ablation over registered and held-out synthetic scenarios."""

import csv
import json
from pathlib import Path
import statistics
import tempfile

from PIL import Image, ImageDraw
import yaml

from app.track_a import _history_frame
from eval.track_a_fairness import (
    HELDOUT_IDS,
    _events_for,
    _metric_summary,
    _prepare_frames,
    _run_isolated_batch,
)
from sim.history import HistoryEvent


ROOT = Path(__file__).resolve().parents[1]
MODES = (
    (
        "A_rules_only",
        {
            "enable_habits": False,
            "enable_hypotheses": False,
            "enable_skeptic": False,
            "keyframe_gating": True,
        },
    ),
    (
        "B_habits",
        {
            "enable_habits": True,
            "enable_hypotheses": False,
            "enable_skeptic": False,
            "keyframe_gating": True,
        },
    ),
    (
        "C_hypotheses",
        {
            "enable_habits": True,
            "enable_hypotheses": True,
            "enable_skeptic": False,
            "keyframe_gating": True,
        },
    ),
    (
        "D_skeptic",
        {
            "enable_habits": True,
            "enable_hypotheses": True,
            "enable_skeptic": True,
            "keyframe_gating": True,
        },
    ),
    (
        "E_gating_off",
        {
            "enable_habits": True,
            "enable_hypotheses": True,
            "enable_skeptic": True,
            "keyframe_gating": False,
        },
    ),
)


def _draw_chart(rows: list[dict], path: Path) -> None:
    width, height = 1000, 620
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 20), "Track A ablation: event recall and alert precision", fill="#142333")
    chart_top, chart_bottom = 90, 500
    chart_height = chart_bottom - chart_top
    draw.line((70, chart_top, 70, chart_bottom), fill="#263746", width=2)
    draw.line((70, chart_bottom, 960, chart_bottom), fill="#263746", width=2)
    for tick in range(0, 101, 20):
        y = chart_bottom - round(chart_height * tick / 100)
        draw.line((70, y, 960, y), fill="#dbe3eb", width=1)
        draw.text((30, y - 6), str(tick), fill="#526273")
    colors = ("#337ab7", "#45a56a")
    mode_width = 170
    for index, row in enumerate(rows):
        x = 105 + index * mode_width
        scores = (
            row["registered"]["metrics"]["event_level_recall"],
            row["registered"]["metrics"]["alert_level_precision"],
        )
        for offset, score in enumerate(scores):
            value = (score or 0) * 100
            bar_height = round(chart_height * value / 100)
            left = x + offset * 46
            draw.rectangle(
                (left, chart_bottom - bar_height, left + 34, chart_bottom),
                fill=colors[offset],
            )
            draw.text((left - 1, chart_bottom - bar_height - 18), f"{value:.0f}%", fill="#142333")
        draw.text((x - 12, chart_bottom + 12), row["mode"].replace("_", "\n"), fill="#142333")
    draw.rectangle((330, 555, 348, 573), fill=colors[0])
    draw.text((356, 556), "Event recall", fill="#142333")
    draw.rectangle((490, 555, 508, 573), fill=colors[1])
    draw.text((516, 556), "Alert precision", fill="#142333")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _latency_summary(score: dict) -> dict:
    values = [
        event["latency_seconds"]
        for scenario in score["scenarios"]
        for event in scenario["matched_events"]
        if event["matched"] and event["latency_seconds"] is not None
    ]
    return {
        "median_seconds": statistics.median(values) if values else None,
        "median_frames": statistics.median(value / 10 for value in values) if values else None,
        "matched_events": len(values),
    }


def run_ablation(
    output_path: str | Path | None = None,
    root: str | Path = ROOT,
    scenario_ids: tuple[str, ...] | None = None,
    include_heldout: bool = True,
    include_history: bool = True,
) -> list[dict]:
    """Run each feature configuration against S01-S10 and a separate held-out set."""
    project_root = Path(root).resolve()
    output = (
        Path(output_path).resolve()
        if output_path
        else project_root / "results" / "ablation.json"
    )
    config = yaml.safe_load(
        (project_root / "config" / "default.yaml").read_text(encoding="utf-8")
    )
    tolerance_s = float(config.get("evaluation", {}).get("match_tolerance_s", 10))
    registered_paths = sorted((project_root / "scenarios").glob("S*.yaml"))
    if scenario_ids is not None:
        selected_ids = set(scenario_ids)
        registered_paths = [
            path
            for path in registered_paths
            if path.stem in selected_ids
        ]
        missing_ids = selected_ids - {path.stem for path in registered_paths}
        if missing_ids:
            raise ValueError(f"Unknown registered scenario IDs: {sorted(missing_ids)}")
    heldout_paths = (
        [
            project_root / "scenarios" / "heldout" / f"{name}.yaml"
            for name in HELDOUT_IDS
        ]
        if include_heldout
        else []
    )
    history = (
        [
            HistoryEvent.model_validate_json(line)
            for line in (project_root / "data" / "history.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        if include_history
        else []
    )
    rows = []
    with tempfile.TemporaryDirectory(prefix="corvus-ablation-") as workdir:
        work_root = Path(workdir)
        registered, registered_frames = _prepare_frames(
            work_root,
            registered_paths,
            render_images=False,
        )
        heldout, heldout_frames = _prepare_frames(
            work_root / "heldout",
            heldout_paths,
            render_images=False,
        )
        history_frames = [
            _history_frame(event, index, work_root, render_image=False)
            for index, event in enumerate(history)
        ]
        all_configs = registered + heldout
        all_frames = {**registered_frames, **heldout_frames}
        expected = {item["id"]: _events_for(item) for item in all_configs}
        for mode, flags in MODES:
            stats: dict = {}
            with tempfile.TemporaryDirectory(prefix=f"corvus-{mode}-") as path:
                predictions = _run_isolated_batch(
                    Path(path),
                    history,
                    all_configs,
                    all_frames,
                    loiter_dwell_s=float(config.get("rules", {}).get("loiter_dwell_s", 300)),
                    component_flags=flags,
                    database_stats=stats,
                    history_frames=history_frames,
                )
            registered_metrics = _metric_summary(
                registered,
                predictions,
                expected,
                tolerance_s=tolerance_s,
            )
            heldout_metrics = _metric_summary(
                heldout,
                predictions,
                expected,
                tolerance_s=tolerance_s,
            )
            registered_metrics["latency"] = _latency_summary(registered_metrics)
            heldout_metrics["latency"] = _latency_summary(heldout_metrics)
            alerts = predictions.get("S01_normal_day", [])
            s01 = next(
                (item for item in registered if item["id"] == "S01_normal_day"),
                None,
            )
            days = float(s01["duration_min"]) / 1440 if s01 else 0
            history_count = len(predictions.get("history", []))
            rows.append(
                {
                    "mode": mode,
                    "components": flags,
                    "tolerance_s": tolerance_s,
                    "registered": registered_metrics,
                    "heldout": heldout_metrics,
                    "alerts_per_day": {
                        "S01": round(len(alerts) / days, 4) if days else None,
                        "history_14_day": round(history_count / 14, 4),
                    },
                    "indexing": stats,
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    columns = [
        "mode",
        "tolerance_s",
        "registered_recall",
        "registered_precision",
        "registered_redundancy",
        "registered_latency_seconds",
        "heldout_recall",
        "heldout_precision",
        "heldout_redundancy",
        "alerts_per_day_s01",
        "alerts_per_day_history",
        "frames",
        "keyframes",
        "db_size_bytes",
    ]
    with output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            registered_metrics = row["registered"]["metrics"]
            heldout_metrics = row["heldout"]["metrics"]
            writer.writerow(
                {
                    "mode": row["mode"],
                    "tolerance_s": row["tolerance_s"],
                    "registered_recall": registered_metrics["event_level_recall"],
                    "registered_precision": registered_metrics["alert_level_precision"],
                    "registered_redundancy": registered_metrics["redundant_alerts"],
                    "registered_latency_seconds": row["registered"]["latency"][
                        "median_seconds"
                    ],
                    "heldout_recall": heldout_metrics["event_level_recall"],
                    "heldout_precision": heldout_metrics["alert_level_precision"],
                    "heldout_redundancy": heldout_metrics["redundant_alerts"],
                    "alerts_per_day_s01": row["alerts_per_day"]["S01"],
                    "alerts_per_day_history": row["alerts_per_day"]["history_14_day"],
                    **row["indexing"],
                }
            )
    _draw_chart(rows, output.with_suffix(".png"))
    return rows


def main() -> None:
    rows = run_ablation()
    print(f"Measured {len(rows)} ablation modes; output: results/ablation.json")
    for row in rows:
        metrics = row["registered"]["metrics"]
        print(
            f"{row['mode']}: recall={metrics['event_level_recall']:.3f}, "
            f"precision={metrics['alert_level_precision']:.3f}, "
            f"redundant={metrics['redundant_alerts']}, "
            f"keyframes={row['indexing']['keyframes']}/{row['indexing']['frames']}"
        )


if __name__ == "__main__":
    main()
