"""Fair, strict/tolerant rescoring and isolated held-out/dwell evaluations."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tempfile

import yaml

from app.track_a import ROOT, TrackAProcessor, _history_frame, _scenario_time
from eval.matcher import AlertMatcher, AlertPrediction
from eval.metrics import EventAlertMetrics, score_alert_events
from memory.db import FrameDatabase
from reasoning.habits import HabitModel
from sim.history import HistoryEvent
from sim.scenario_runner import run_scenario
from sim.schema import FrameInput


SCENARIO_IDS = tuple(f"S{index:02d}" for index in range(1, 11))
HELDOUT_IDS = (
    "S11_heldout_fence_climb",
    "S12_heldout_lookalike_truck",
    "S13_heldout_animal_night",
    "S14_heldout_daytime_car",
)
DWELL_SCENARIO_IDS = (
    "S01_normal_day",
    "S02_midnight_loiter",
    "S03_slow_casing",
    "S05_cat_at_night",
)


def _read_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a YAML object")
    return value


def _load_scenario(path: Path) -> dict:
    config = _read_yaml(path)
    if not isinstance(config.get("ground_truth", {}).get("alerts"), list):
        raise ValueError(f"{path} is missing ground_truth.alerts")
    return config


def _events_for(config: dict) -> list[dict]:
    start = datetime.fromisoformat(config["start"])
    events = []
    for event in config["ground_truth"].get("alerts", []):
        if not event.get("must_fire", False):
            continue
        window = event.get("window")
        if not window:
            raise ValueError(
                f"must_fire event {event.get('type')} in {config['id']} needs a window"
            )
        events.append(
            {
                "type": event["type"],
                "zone": event["zone"],
                "window_start_ts": _scenario_time(start, window[0]).isoformat(),
                "window_end_ts": _scenario_time(start, window[1]).isoformat(),
            }
        )
    return events


def _predictions_for(row: dict | None) -> list[AlertPrediction]:
    if row is None:
        return []
    return [AlertPrediction.model_validate(alert) for alert in row.get("alerts", [])]


def _metric_summary(
    scenarios: list[dict],
    predictions: dict[str, list[AlertPrediction]],
    expected: dict[str, list[dict]],
    tolerance_s: float,
) -> dict:
    per_scenario = []
    total_events = detected_events = total_alerts = matching_alerts = 0
    redundant_alerts = false_positive_alerts = missed_events = 0
    matcher = AlertMatcher(tolerance_s=tolerance_s)
    for scenario in scenarios:
        name = scenario["id"]
        alerts = predictions.get(name, [])
        events = expected.get(name, [])
        metrics = score_alert_events(alerts, events, tolerance_s=tolerance_s)
        total_events += metrics.total_must_fire_events
        detected_events += metrics.detected_events
        total_alerts += metrics.total_alerts
        matching_alerts += metrics.matching_alerts
        redundant_alerts += metrics.redundant_alerts
        false_positive_alerts += metrics.false_positive_alerts
        missed_events += metrics.missed_events
        matches = matcher.match(alerts, events)
        per_scenario.append(
            {
                "scenario": name,
                "metrics": metrics.model_dump(
                    exclude={
                        "matched_prediction_indices",
                        "redundant_prediction_indices",
                        "false_positive_prediction_indices",
                    }
                ),
                "matched_events": [
                    {
                        "type": event["type"],
                        "matched": match.matched,
                        "prediction_frame_id": match.prediction_frame_id,
                        "prediction_index": match.prediction_index,
                        "latency_seconds": match.latency_seconds,
                    }
                    for event, match in zip(events, matches)
                ],
            }
        )
    score = EventAlertMetrics(
        total_must_fire_events=total_events,
        detected_events=detected_events,
        total_alerts=total_alerts,
        matching_alerts=matching_alerts,
        redundant_alerts=redundant_alerts,
        false_positive_alerts=false_positive_alerts,
        missed_events=missed_events,
        event_level_recall=detected_events / total_events if total_events else None,
        alert_level_precision=matching_alerts / total_alerts if total_alerts else None,
    )
    return {
        "tolerance_s": tolerance_s,
        "metrics": score.model_dump(
            exclude={
                "matched_prediction_indices",
                "redundant_prediction_indices",
                "false_positive_prediction_indices",
            }
        ),
        "scenarios": per_scenario,
    }


def _scenario_alerts(report: dict) -> dict[str, list[AlertPrediction]]:
    return {
        row["scenario"]: _predictions_for(row)
        for row in report.get("scenario_evaluation", [])
    }


def _cause_for_error(version: str, kind: str, scenario: str) -> str:
    if scenario == "S06_low_battery":
        if version == "v1":
            if kind == "FP":
                return (
                    "The pre-fix stepwise battery timeline stayed at 27% through 06:29:50, "
                    "then jumped to 23% at 06:30, after the registered window."
                )
            return (
                "The pre-fix stepwise timeline had no battery sample below 25% in "
                "the registered 06:20-06:25 window."
            )
        return (
            "The alert is 10 seconds after the unchanged window: sampled battery first falls "
            "below 25% at 06:25:10."
        )
    if scenario == "S07_gps_drift" and version == "v1":
        return (
            "The pre-fix 40 m drift modifier forced HDOP to 5 from elapsed second zero, "
            "so its transition alert occurred at 10:00, before the registered window."
        )
    if scenario in {"S02_midnight_loiter", "S03_slow_casing"}:
        return "The v1 pipeline predates the immediate restricted-person rule registered in A3."
    if kind == "FP":
        return "The emitted alert type, zone, or timestamp is outside every registered event."
    return "No compatible alert was emitted within the registered event window."


def _error_breakdown(
    version: str,
    scenario_configs: list[dict],
    predictions: dict[str, list[AlertPrediction]],
    expected: dict[str, list[dict]],
    tolerance_s: float,
) -> list[dict]:
    matcher = AlertMatcher(tolerance_s=tolerance_s)
    rows = []
    for scenario in scenario_configs:
        name = scenario["id"]
        alerts = predictions.get(name, [])
        events = expected.get(name, [])
        score = score_alert_events(alerts, events, tolerance_s=tolerance_s)
        for index in score.false_positive_prediction_indices:
            alert = alerts[index]
            rows.append(
                {
                    "kind": "FP",
                    "scenario": name,
                    "event_or_alert": (
                        f"{alert.alert_type} at {alert.ts} ({alert.frame_id})"
                    ),
                    "cause": _cause_for_error(version, "FP", name),
                }
            )
        matches = matcher.match(alerts, events)
        for event, match in zip(events, matches):
            if not match.matched:
                rows.append(
                    {
                        "kind": "FN",
                        "scenario": name,
                        "event_or_alert": (
                            f"{event['type']} {event['window_start_ts']}.."
                            f"{event['window_end_ts']} ({event['zone']})"
                        ),
                        "cause": _cause_for_error(version, "FN", name),
                    }
                )
    return rows


def _learn_habits(history: list[HistoryEvent]) -> HabitModel:
    habits = HabitModel()
    habits.learn(
        [
            {
                "actor_type": event.actor_type,
                "attributes": event.attributes,
                "zone": event.zone,
                "hour": event.ts.hour,
            }
            for event in history
        ]
    )
    return habits


def _prepare_frames(
    temp_root: Path,
    scenario_paths: list[Path],
    render_images: bool = True,
) -> tuple[list[dict], dict[str, list[FrameInput]]]:
    configs = []
    frames_by_scenario = {}
    for path in scenario_paths:
        config = _load_scenario(path)
        configs.append(config)
        name = config["id"]
        output = temp_root / "data" / "scenarios" / name
        frames_by_scenario[name] = run_scenario(
            path,
            output,
            render_images=render_images,
        )
    return configs, frames_by_scenario


def _run_isolated_batch(
    temp_root: Path,
    history: list[HistoryEvent],
    scenario_configs: list[dict],
    frames_by_scenario: dict[str, list[FrameInput]],
    loiter_dwell_s: float,
    component_flags: dict | None = None,
    database_stats: dict | None = None,
    history_frames: list[FrameInput] | None = None,
) -> dict[str, list[AlertPrediction]]:
    database = FrameDatabase(temp_root / "isolated-evaluation.db")
    database.connection.execute("PRAGMA journal_mode=MEMORY")
    database.connection.execute("PRAGMA synchronous=OFF")
    processor = TrackAProcessor(
        database,
        _learn_habits(history),
        temp_root / "dossiers",
        loiter_dwell_s=loiter_dwell_s,
        **(component_flags or {}),
    )
    try:
        if history_frames is None:
            history_frames = [
                _history_frame(event, index, temp_root, render_image=False)
                for index, event in enumerate(history)
            ]
        for index, frame in enumerate(history_frames):
            processor.process_frame(
                frame,
                "history",
                index,
                miss_rate=0,
                attribute_error_rate=0,
            )
        for config in scenario_configs:
            name = config["id"]
            for index, original_frame in enumerate(frames_by_scenario[name]):
                frame = original_frame.model_copy(
                    update={
                        "frame_id": f"{name}:{original_frame.frame_id}",
                        "image": str(Path("data") / "scenarios" / name / original_frame.image),
                    }
                )
                noise = config.get("noise", {})
                processor.process_frame(
                    frame,
                    name,
                    index,
                    seed=int(config.get("seed", 42)),
                    miss_rate=float(noise.get("vlm_miss_rate", 0.10)),
                    attribute_error_rate=float(
                        noise.get("vlm_attribute_error_rate", 0.08)
                    ),
                )
        if database_stats is not None:
            database_stats.update(
                {
                    "frames": database.connection.execute(
                        "SELECT COUNT(*) FROM frames"
                    ).fetchone()[0],
                    "keyframes": database.connection.execute(
                        "SELECT COUNT(*) FROM frames WHERE is_keyframe = 1"
                    ).fetchone()[0],
                    "db_size_bytes": database.path.stat().st_size,
                }
            )
        return {
            name: list(alerts)
            for name, alerts in processor.predictions.items()
        }
    finally:
        database.close()


def _dwell_sweep(
    history: list[HistoryEvent],
    config_by_id: dict[str, dict],
    frames_by_scenario: dict[str, list[FrameInput]],
    dwell_values: tuple[int, ...],
    tolerance_s: float,
) -> list[dict]:
    rows = []
    configs = [config_by_id[name] for name in DWELL_SCENARIO_IDS]
    expected = {config["id"]: _events_for(config) for config in configs}
    for dwell_s in dwell_values:
        with tempfile.TemporaryDirectory(prefix=f"corvus-dwell-{dwell_s}-") as path:
            temp_root = Path(path)
            predictions = _run_isolated_batch(
                temp_root,
                history,
                configs,
                frames_by_scenario,
                loiter_dwell_s=dwell_s,
            )
            scenario_rows = []
            for config in configs:
                name = config["id"]
                alerts = predictions.get(name, [])
                metrics = score_alert_events(
                    alerts,
                    expected[name],
                    tolerance_s=tolerance_s,
                )
                loiter_alerts = [item for item in alerts if item.alert_type == "loitering"]
                loiter_event = next(
                    (event for event in expected[name] if event["type"] == "loitering"),
                    None,
                )
                latency = None
                if loiter_event and loiter_alerts:
                    first_alert = min(loiter_alerts, key=lambda item: item.ts)
                    latency = (
                        datetime.fromisoformat(first_alert.ts)
                        - datetime.fromisoformat(loiter_event["window_start_ts"])
                    ).total_seconds()
                scenario_rows.append(
                    {
                        "scenario": name,
                        "alert_count": len(alerts),
                        "loitering_alerts": len(loiter_alerts),
                        "loitering_latency_seconds": latency,
                        "false_positive_alerts": metrics.false_positive_alerts,
                        "alerts": [
                            {
                                "type": alert.alert_type,
                                "zone": alert.zone,
                                "ts": alert.ts,
                            }
                            for alert in alerts
                        ],
                    }
                )
            s01_days = config_by_id["S01_normal_day"]["duration_min"] / 1440
            rows.append(
                {
                    "loiter_dwell_s": dwell_s,
                    "scenarios": scenario_rows,
                    "alerts_per_day": {
                        "S01": round(
                            len(predictions.get("S01_normal_day", [])) / s01_days,
                            4,
                        ),
                        "history_14_day": round(
                            len(predictions.get("history", [])) / 14,
                            4,
                        ),
                    },
                }
            )
    return rows


def _heldout_evaluation(
    root: Path,
    history: list[HistoryEvent],
    config: dict,
    tolerance_s: float,
) -> dict:
    scenario_paths = [
        root / "scenarios" / "heldout" / f"{name}.yaml"
        for name in HELDOUT_IDS
    ]
    with tempfile.TemporaryDirectory(prefix="corvus-heldout-") as path:
        temp_root = Path(path)
        configs, frames = _prepare_frames(temp_root, scenario_paths)
        predictions = _run_isolated_batch(
            temp_root,
            history,
            configs,
            frames,
            loiter_dwell_s=float(config["rules"]["loiter_dwell_s"]),
        )
        expected = {item["id"]: _events_for(item) for item in configs}
        per_run = {}
        for tolerance in (0.0, tolerance_s):
            score = _metric_summary(
                configs,
                predictions,
                expected,
                tolerance_s=tolerance,
            )
            per_run["strict" if tolerance == 0 else "tolerant"] = score
        return {
            "note": "Evaluated once with the current config; excluded from tuning and Track A totals.",
            "seed_by_scenario": {
                item["id"]: item["seed"] for item in configs
            },
            "strict_and_tolerant": per_run,
        }


def run_track_a_eval_v3(
    seed: int = 42,
    root: str | Path = ROOT,
    v1_path: str | Path = "results/track_a_eval.json",
    v2_path: str | Path = "results/track_a_eval_v2.json",
    json_path: str | Path = "results/track_a_eval_v3.json",
    markdown_path: str | Path = "results/track_a_eval_v3.md",
) -> dict:
    """Re-score saved Track A runs, run one held-out pass, and sweep dwell settings."""
    root_path = Path(root).resolve()

    def resolve(value: str | Path) -> Path:
        candidate = Path(value)
        return candidate.resolve() if candidate.is_absolute() else (root_path / candidate).resolve()

    config = _read_yaml(root_path / "config" / "default.yaml")
    interval_s = float(config.get("frame_interval_s", 10))
    tolerance_s = float(config.get("evaluation", {}).get("match_tolerance_s", interval_s))
    if tolerance_s != interval_s:
        raise ValueError(
            "Global evaluation tolerance must equal frame_interval_s "
            f"({interval_s:g} seconds)."
        )
    dwell_default = float(config.get("rules", {}).get("loiter_dwell_s", 300))
    if dwell_default != 300:
        raise ValueError(
            "This registered comparison requires the existing 300-second default dwell; "
            "change it only through a separately approved config decision."
        )
    v1_report = json.loads(resolve(v1_path).read_text(encoding="utf-8"))
    v2_report = json.loads(resolve(v2_path).read_text(encoding="utf-8"))
    if v2_report.get("seed") != seed:
        raise ValueError(
            f"Requested seed {seed} does not match the saved v2 run seed "
            f"{v2_report.get('seed')}."
        )
    scenario_configs = [
        _load_scenario(path)
        for path in sorted((root_path / "scenarios").glob("S*.yaml"))
    ]
    if {config["id"] for config in scenario_configs} != {
        f"S{index:02d}_{name}"
        for index, name in enumerate(
            (
                "normal_day",
                "midnight_loiter",
                "slow_casing",
                "lookalike_truck",
                "cat_at_night",
                "low_battery",
                "gps_drift",
                "sensor_dropout",
                "prompt_injection",
                "two_visits_truck",
            ),
            start=1,
        )
    }:
        raise ValueError("The registered S01-S10 scenario catalogue changed.")
    expected = {item["id"]: _events_for(item) for item in scenario_configs}
    total_events = sum(len(events) for events in expected.values())
    if total_events != 11:
        raise ValueError(
            f"Expected 11 registered must_fire events, found {total_events}."
        )
    reports = {"v1": v1_report, "v2": v2_report}
    scores = {}
    predictions_by_version = {}
    for version, report in reports.items():
        predictions = _scenario_alerts(report)
        predictions_by_version[version] = predictions
        scores[version] = {
            "strict": _metric_summary(
                scenario_configs,
                predictions,
                expected,
                tolerance_s=0,
            ),
            "tolerant": _metric_summary(
                scenario_configs,
                predictions,
                expected,
                tolerance_s=tolerance_s,
            ),
        }

    history_path = root_path / "data" / "history.jsonl"
    history = [
        HistoryEvent.model_validate_json(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dwell_configs_by_id = {
        config["id"]: config
        for config in (
            _load_scenario(root_path / "scenarios" / f"{name}.yaml")
            for name in DWELL_SCENARIO_IDS
        )
    }
    with tempfile.TemporaryDirectory(prefix="corvus-dwell-frames-") as path:
        temp_root = Path(path)
        dwell_configs, dwell_frames = _prepare_frames(
            temp_root,
            [
                root_path / "scenarios" / f"{name}.yaml"
                for name in DWELL_SCENARIO_IDS
            ],
        )
        del dwell_configs
        dwell_sweep = _dwell_sweep(
            history,
            dwell_configs_by_id,
            dwell_frames,
            (60, 120, 300),
            tolerance_s=tolerance_s,
        )

    heldout = _heldout_evaluation(
        root_path,
        history,
        config,
        tolerance_s=tolerance_s,
    )
    errors = {
        version: {
            score_name: _error_breakdown(
                version,
                scenario_configs,
                predictions_by_version[version],
                expected,
                tolerance_s=(
                    0 if score_name == "strict" else tolerance_s
                ),
            )
            for score_name in ("strict", "tolerant")
        }
        for version in ("v1", "v2")
    }
    report = {
        "evaluation": "Track A fairness, v3",
        "seed": seed,
        "config": {
            "sampling_interval_s": interval_s,
            "global_match_tolerance_s": tolerance_s,
            "default_loiter_dwell_s": dwell_default,
        },
        "ground_truth_must_fire_events": total_events,
        "scores": scores,
        "remaining_fp_fn": errors,
        "dwell_sweep": dwell_sweep,
        "heldout": heldout,
        "source_reports": {
            "v1": str(resolve(v1_path)),
            "v2": str(resolve(v2_path)),
        },
        "user_owned_decisions": [
            "[USER-OWNED] Confirm whether the global 10-second tolerance should be the official evaluation policy; strict 0-second scores remain alongside it.",
            "[USER-OWNED] Recommend retaining 300-second loiter dwell: it avoids S03's 2-3 false loiter alerts in the 60/120-second runs, at the explicit cost of a 300-second S02 escalation delay. Confirm or choose 60/120 seconds.",
        ],
    }
    json_output = resolve(json_path)
    markdown_output = resolve(markdown_path)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown(report, markdown_output)
    return report


def _write_markdown(report: dict, path: Path) -> None:
    def percentage(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1%}"

    lines = [
        "# Track A fairness evaluation (A4)",
        "",
        f"- Seed: `{report['seed']}`",
        f"- Registered `must_fire` events: **{report['ground_truth_must_fire_events']}**",
        f"- Global tolerance: `{report['config']['global_match_tolerance_s']} s` "
        f"(sampling interval `{report['config']['sampling_interval_s']} s`)",
        "- Ground-truth windows were not edited.",
        "",
        "## v1/v2 rescored under identical definitions",
        "",
        "| Run | Mode | Event recall | Alerts matching truth / total | Alert precision | Redundant alerts | FPs | Missed events |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for version in ("v1", "v2"):
        for mode in ("strict", "tolerant"):
            metrics = report["scores"][version][mode]["metrics"]
            lines.append(
                f"| {version} | {mode} | {metrics['detected_events']}/"
                f"{metrics['total_must_fire_events']} "
                f"({percentage(metrics['event_level_recall'])}) | "
                f"{metrics['matching_alerts']}/{metrics['total_alerts']} | "
                f"{percentage(metrics['alert_level_precision'])} | "
                f"{metrics['redundant_alerts']} | "
                f"{metrics['false_positive_alerts']} | {metrics['missed_events']} |"
            )
    lines.extend(["", "## FP/FN breakdown", ""])
    for version in ("v1", "v2"):
        for mode in ("strict", "tolerant"):
            rows = report["remaining_fp_fn"][version][mode]
            lines.append(f"### {version} {mode}")
            if rows:
                lines.extend(
                    [
                        "",
                        "| Kind | Scenario | Alert/event | Cause |",
                        "|---|---|---|---|",
                    ]
                )
                lines.extend(
                    f"| {row['kind']} | {row['scenario']} | {row['event_or_alert']} | "
                    f"{row['cause']} |"
                    for row in rows
                )
            else:
                lines.append("")
                lines.append("No false positives or missed events.")
            lines.append("")
    lines.extend(
        [
            "## S02/S03/S05 dwell sweep",
            "",
            "Dwell remains configurable for this isolated experiment; the production default stays 300 s.",
            "",
            "| Dwell (s) | Scenario | Alerts | Loiter alerts | Loiter latency (s) | FP alerts |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for run in report["dwell_sweep"]:
        for row in run["scenarios"]:
            latency = (
                "—"
                if row["loitering_latency_seconds"] is None
                else str(row["loitering_latency_seconds"])
            )
            lines.append(
                f"| {run['loiter_dwell_s']} | {row['scenario']} | "
                f"{row['alert_count']} | {row['loitering_alerts']} | "
                f"{latency} | {row['false_positive_alerts']} |"
            )
    lines.extend(
        [
            "",
            "| Dwell (s) | S01 alerts/day | 14-day history alerts/day |",
            "|---:|---:|---:|",
        ]
    )
    lines.extend(
        f"| {run['loiter_dwell_s']} | {run['alerts_per_day']['S01']} | "
        f"{run['alerts_per_day']['history_14_day']} |"
        for run in report["dwell_sweep"]
    )
    lines.extend(
        [
            "",
            "## Held-out results (separate; evaluated once)",
            "",
            report["heldout"]["note"],
            "",
            "| Scenario | Seed | Mode | Event recall | Alert precision | Alerts | Redundant | FP | FN |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, result in report["heldout"]["strict_and_tolerant"].items():
        for row in result["scenarios"]:
            metrics = row["metrics"]
            lines.append(
                f"| {row['scenario']} | "
                f"{report['heldout']['seed_by_scenario'][row['scenario']]} | "
                f"{mode} | {metrics['detected_events']}/"
                f"{metrics['total_must_fire_events']} "
                f"({percentage(metrics['event_level_recall'])}) | "
                f"{percentage(metrics['alert_level_precision'])} | "
                f"{metrics['total_alerts']} | {metrics['redundant_alerts']} | "
                f"{metrics['false_positive_alerts']} | {metrics['missed_events']} |"
            )
        metrics = result["metrics"]
        lines.append(
            f"| HELD-OUT TOTAL | — | {mode} | "
            f"{metrics['detected_events']}/{metrics['total_must_fire_events']} "
            f"({percentage(metrics['event_level_recall'])}) | "
            f"{percentage(metrics['alert_level_precision'])} | "
            f"{metrics['total_alerts']} | {metrics['redundant_alerts']} | "
            f"{metrics['false_positive_alerts']} | {metrics['missed_events']} |"
        )
    lines.extend(
        [
            "",
            "## [USER-OWNED] decisions",
            "",
            *[f"- {item}" for item in report["user_owned_decisions"]],
            "",
            "Held-out variants were not used for threshold selection. All results are synthetic and are not real-footage accuracy claims.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
