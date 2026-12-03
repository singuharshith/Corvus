"""Deterministic scenario-to-frame JSONL runner.

Purpose: generate frames and sidecars from scenario YAML.
Inputs: scenario path and output directory.
Outputs: list of FrameInput records plus frames.jsonl.
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from sim.render import render_frame
from sim.schema import FrameInput, Telemetry


ROOT = Path(__file__).resolve().parents[1]


def _scenario_time(start: datetime, clock: str) -> datetime:
    hour, minute = map(int, clock.split(":"))
    candidate = start.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate < start - timedelta(hours=12):
        candidate += timedelta(days=1)
    if candidate < start and hour < start.hour:
        candidate += timedelta(days=1)
    return candidate


def _route_position(elapsed_s: int) -> tuple[float, float]:
    route = yaml.safe_load(
        (ROOT / "config" / "property.yaml").read_text(encoding="utf-8")
    )["patrol_route"]
    segment_s = 180
    position = (elapsed_s // segment_s) % len(route)
    local = (elapsed_s % segment_s) / segment_s
    x1, y1 = route[position]
    x2, y2 = route[(position + 1) % len(route)]
    return (x1 + (x2 - x1) * local, y1 + (y2 - y1) * local)


def _interpolated_timeline_value(
    timeline: list[float],
    elapsed_s: int,
    interval_s: int = 600,
) -> float:
    if interval_s <= 0:
        raise ValueError("Timeline interval must be positive")
    if not timeline:
        raise ValueError("Timeline must contain at least one value")
    position = elapsed_s / interval_s
    lower_index = min(int(position), len(timeline) - 1)
    if lower_index >= len(timeline) - 1:
        return float(timeline[-1])
    fraction = position - lower_index
    lower = float(timeline[lower_index])
    upper = float(timeline[lower_index + 1])
    return lower + (upper - lower) * fraction


def run_scenario(
    scenario_path: str | Path,
    output_dir: str | Path,
    render_images: bool = True,
) -> list[FrameInput]:
    """Generate one scenario sidecar and an optional PNG sequence."""
    path = Path(scenario_path)
    if not path.is_absolute():
        path = ROOT / path
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    random.seed(data["seed"])

    out = Path(output_dir)
    frame_dir = out / "frames"
    out.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)

    start = datetime.fromisoformat(data["start"])
    duration_s = data["duration_min"] * 60
    battery_timeline = data.get("telemetry", {}).get("battery_timeline_pct")
    battery_timeline_interval_s = int(
        data.get("telemetry", {}).get("battery_timeline_interval_s", 600)
    )
    hdop_timeline = data.get("telemetry", {}).get("hdop_timeline")
    dropout_start_s = data.get("telemetry", {}).get("dropout_start_s")
    dropout_duration_s = data.get("telemetry", {}).get("dropout_duration_s", 0)
    frames: list[FrameInput] = []

    for elapsed_s in range(0, duration_s + 1, 10):
        ts = start + timedelta(seconds=elapsed_s)
        active: list[str] = []
        for actor in data["actors"]:
            for waypoint in actor["path"]:
                event_time = _scenario_time(start, waypoint["t"])
                dwell_s = int(waypoint.get("dwell_s", 300))
                if event_time <= ts <= event_time + timedelta(seconds=dwell_s):
                    description = str(waypoint["action"])
                    zone = str(waypoint["zone"])
                    attributes = actor["attributes"]
                    label = str(actor["class"])
                    attribute_text = ", ".join(f"{key} {value}" for key, value in attributes.items())
                    active.append(
                        f"{label} {attribute_text} {description} at {zone}".strip()
                    )

        frame_text = "; ".join(active) if active else "No security actor visible."
        x, y = _route_position(elapsed_s)
        battery = 71.0
        if battery_timeline:
            battery = _interpolated_timeline_value(
                battery_timeline,
                elapsed_s,
                battery_timeline_interval_s,
            )
        index = elapsed_s // 600
        hdop = 0.8
        if hdop_timeline:
            hdop = float(hdop_timeline[min(index, len(hdop_timeline) - 1)])
        gps_drift_start_s = int(data["noise"].get("gps_drift_start_s", 0))
        if (
            "gps_drift_m" in data["noise"]
            and data["noise"]["gps_drift_m"] >= 40
            and elapsed_s >= gps_drift_start_s
        ):
            hdop = max(hdop, 5.0)

        telemetry = None
        if not (
            dropout_start_s is not None
            and dropout_start_s <= elapsed_s < dropout_start_s + dropout_duration_s
        ):
            telemetry = Telemetry(
                x=x,
                y=y,
                alt=22.0,
                heading=180.0,
                gimbal_pitch=-60.0,
                battery=battery,
                gps_hdop=hdop,
                speed=3.2,
                state="patrol",
            )
        frame_id = f"F{len(frames):06d}"
        image_path = frame_dir / f"{frame_id}.png"
        frame = FrameInput(
            frame_id=frame_id,
            ts=ts,
            image=str(image_path.relative_to(out)),
            frame_text=frame_text,
            telemetry=telemetry,
        )
        if render_images:
            render_frame(frame, image_path)
        frames.append(frame)

    sidecar = out / "frames.jsonl"
    with sidecar.open("w", encoding="utf-8") as handle:
        for frame in frames:
            handle.write(json.dumps(frame.model_dump(mode="json")) + "\n")
    return frames
