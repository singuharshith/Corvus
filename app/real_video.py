"""Ingest attributed real video clips into timestamped frame sidecars."""

from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Literal
from urllib.parse import urlparse

import cv2
import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
import yaml

from sim.schema import FrameInput, Telemetry
from fusion.zone_mapping import PROPERTY
from perception.image_zones import load_image_zones


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ClipSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    file: str = Field(min_length=1)
    source_site: Literal[
        "Pexels",
        "Pixabay",
        "Mixkit",
        "Videvo",
        "Wikimedia Commons",
        "Internet Archive",
    ]
    creator: str = Field(min_length=1)
    url: str = Field(min_length=1)
    license: str = Field(min_length=1)
    license_url: str = ""
    attribution_text: str = ""
    wallclock_start: datetime
    assumed_wallclock: Literal[True]
    one_line_ground_truth: str = Field(min_length=1)
    groq_consent: bool
    zones: list[str] = Field(default_factory=list)
    ground_truth_status: Literal[
        "DRAFT_NEEDS_USER_CONFIRMATION",
        "CONFIRMED",
    ] = "CONFIRMED"
    zone_status: Literal[
        "DRAFT_NEEDS_USER_CONFIRMATION",
        "CONFIRMED",
    ] = "CONFIRMED"

    @field_validator(
        "file",
        "creator",
        "url",
        "license",
        "license_url",
        "attribution_text",
        "one_line_ground_truth",
    )
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()

    @model_validator(mode="after")
    def validate_metadata(self) -> ClipSpec:
        if self.wallclock_start.tzinfo is None or self.wallclock_start.utcoffset() is None:
            raise ValueError("wallclock_start must be an ISO-8601 datetime with a timezone")
        parsed_url = urlparse(self.url)
        if parsed_url.scheme != "https" or not parsed_url.netloc:
            raise ValueError("url must be an HTTPS source URL")
        if "\n" in self.one_line_ground_truth or "\r" in self.one_line_ground_truth:
            raise ValueError("one_line_ground_truth must be a single line")
        if len(set(self.zones)) != len(self.zones):
            raise ValueError("zone names must be unique")
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", zone) for zone in self.zones):
            raise ValueError("zone names may contain letters, digits, underscore, or hyphen")
        return self


class ClipManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clips: list[ClipSpec]

    @model_validator(mode="after")
    def validate_unique_names(self) -> ClipManifest:
        names = [clip.name for clip in self.clips]
        if len(names) != len(set(names)):
            raise ValueError("clip names must be unique")
        return self


class IngestedClip(BaseModel):
    name: str
    frames_jsonl: Path
    frame_count: int
    source_fps: float
    sample_rate: float


def check_clip_manifest(manifest_path: str | Path) -> list[dict[str, str]]:
    """Return file, metadata, and zone readiness for every declared clip."""
    path = Path(manifest_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        with path.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        return [
            {
                "clip": str(path),
                "file": "-",
                "metadata": "-",
                "zones": "-",
                "result": f"FAIL: {exc}",
            }
        ]

    if not isinstance(document, dict) or not isinstance(document.get("clips"), list):
        return [
            {
                "clip": str(path),
                "file": "-",
                "metadata": "FAIL",
                "zones": "-",
                "result": "FAIL: expected a YAML object with a clips list",
            }
        ]

    clips = document["clips"]
    if not clips:
        return [
            {
                "clip": "(none)",
                "file": "FAIL: no clip entries",
                "metadata": "FAIL: no clip entries",
                "zones": "FAIL: no clip entries",
                "result": "FAIL",
            }
        ]

    rows: list[dict[str, str]] = []
    clips_root = (path.parent / "clips").resolve()
    zones_root = path.parent / "zones"
    for raw_clip in clips:
        name = raw_clip.get("name", "(unnamed)") if isinstance(raw_clip, dict) else "(invalid)"
        issues: list[str] = []
        file_status = "FAIL"
        metadata_status = "FAIL"
        zones_status = "FAIL"
        clip: ClipSpec | None = None
        try:
            clip = ClipSpec.model_validate(raw_clip)
            metadata_status = "OK"
        except ValidationError as exc:
            issues.extend(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                for error in exc.errors()
            )

        if clip is not None and (
            not clip.license_url.strip() or not clip.attribution_text.strip()
        ):
            metadata_status = "FAIL"
        if isinstance(raw_clip, dict) and isinstance(raw_clip.get("file"), str):
            try:
                _resolve_video_path(clips_root, raw_clip["file"])
                file_status = "OK"
            except (OSError, ValueError) as exc:
                issues.append(f"file: {exc}")

        if clip is not None and clip.zones:
            zones_path = zones_root / f"{clip.name}.yaml"
            try:
                configured_zones = load_image_zones(zones_path)
                configured_names = {zone.name for zone in configured_zones}
                if configured_names != set(clip.zones):
                    raise ValueError(
                        f"manifest zones {sorted(clip.zones)} do not match "
                        f"{sorted(configured_names)} in {zones_path}"
                    )
                zones_status = "OK"
            except (OSError, ValueError) as exc:
                issues.append(f"zones: {exc}")
        elif clip is not None:
            issues.append("zones: add at least one configured zone")
        if clip is not None:
            if not clip.license_url.strip():
                issues.append("license_url: must not be blank")
            if not clip.attribution_text.strip():
                issues.append("attribution_text: must not be blank")
            if clip.ground_truth_status != "CONFIRMED":
                issues.append(
                    "ground truth: "
                    f"{clip.ground_truth_status}; user confirmation required"
                )
            if clip.zone_status != "CONFIRMED":
                issues.append(
                    "zones: "
                    f"{clip.zone_status}; user confirmation required"
                )

        passed = (
            clip is not None
            and file_status == "OK"
            and zones_status == "OK"
            and bool(clip.license_url.strip())
            and bool(clip.attribution_text.strip())
            and clip.ground_truth_status == "CONFIRMED"
            and clip.zone_status == "CONFIRMED"
        )
        rows.append(
            {
                "clip": str(name),
                "file": file_status,
                "metadata": metadata_status,
                "zones": zones_status,
                "result": "PASS" if passed else "FAIL: " + "; ".join(issues),
            }
        )
    return rows


def _simulated_telemetry(elapsed_s: float) -> Telemetry:
    """Generate an explicitly synthetic patrol path aligned to clip-relative time."""
    route = PROPERTY["patrol_route"]
    segment_s = 180.0
    segment = int(elapsed_s // segment_s) % len(route)
    fraction = (elapsed_s % segment_s) / segment_s
    start_x, start_y = route[segment]
    end_x, end_y = route[(segment + 1) % len(route)]
    x = start_x + (end_x - start_x) * fraction
    y = start_y + (end_y - start_y) * fraction
    return Telemetry(
        x=x,
        y=y,
        alt=22.0,
        heading=180.0,
        gimbal_pitch=-60.0,
        battery=100.0,
        gps_hdop=0.0,
        speed=3.2,
        state="simulated_stock_video_patrol",
        provenance="sim_telemetry",
    )


def load_manifest(manifest_path: str | Path) -> ClipManifest:
    """Load and validate the user's real-clip manifest."""
    path = Path(manifest_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"{path} must contain a YAML object with a 'clips' list")
    try:
        return ClipManifest.model_validate(document)
    except ValidationError as exc:
        raise ValueError(f"Invalid real-video manifest {path}: {exc}") from exc


def _resolve_video_path(clips_dir: Path, file_name: str) -> Path:
    root = clips_dir.resolve()
    video_path = (root / file_name).resolve()
    try:
        video_path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Clip path must stay inside {root}: {file_name}") from exc
    if not video_path.is_file():
        raise FileNotFoundError(f"Video clip does not exist: {video_path}")
    return video_path


def ingest_clip(
    clip: ClipSpec,
    clips_dir: str | Path,
    output_root: str | Path,
    sample_rate: float = 1.0,
) -> IngestedClip:
    """Decode and sample one clip; each output timestamp is an explicit assumption."""
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be a finite number greater than zero")

    source_path = _resolve_video_path(Path(clips_dir), clip.file)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    final_dir = root / clip.name
    if final_dir.exists():
        raise FileExistsError(
            f"Output already exists for {clip.name}: {final_dir}; move it before re-ingesting"
        )

    temporary_dir = Path(tempfile.mkdtemp(prefix=f".{clip.name}-", dir=root))
    frame_dir = temporary_dir / "frames"
    frame_dir.mkdir()
    temp_sidecar = temporary_dir / "frames.jsonl.tmp"
    capture = cv2.VideoCapture(os.fspath(source_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open video: {source_path}")
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f"Video has invalid FPS metadata: {source_path}")
        if sample_rate > source_fps:
            raise ValueError(
                f"sample_rate ({sample_rate:g}) cannot exceed source FPS ({source_fps:g})"
            )

        start = clip.wallclock_start
        sample_interval = 1.0 / sample_rate
        next_sample = 0.0
        frame_index = 0
        sampled_count = 0
        previous_gray: np.ndarray | None = None

        with temp_sidecar.open("w", encoding="utf-8", newline="\n") as sidecar:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                elapsed = frame_index / source_fps
                if elapsed + 1e-9 >= next_sample:
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    small_gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                    if previous_gray is None:
                        change_score = 0.0
                    else:
                        difference = cv2.absdiff(small_gray, previous_gray)
                        change_score = float(np.mean(difference, dtype=np.float64) / 255.0)

                    frame_name = f"F{sampled_count:06d}.jpg"
                    image_path = frame_dir / frame_name
                    if not cv2.imwrite(
                        os.fspath(image_path),
                        image,
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    ):
                        raise OSError(f"Could not write extracted frame: {image_path}")
                    record = FrameInput(
                        frame_id=frame_name.removesuffix(".jpg"),
                        ts=start + timedelta(seconds=elapsed),
                        image=f"frames/{frame_name}",
                        frame_text="",
                        telemetry=_simulated_telemetry(elapsed),
                        source="real",
                        assumed_wallclock=True,
                        scene_change_score=change_score,
                    )
                    sidecar.write(record.model_dump_json() + "\n")
                    previous_gray = small_gray
                    sampled_count += 1
                    while next_sample <= elapsed + 1e-9:
                        next_sample += sample_interval
                frame_index += 1

        if sampled_count == 0:
            raise ValueError(f"Video contains no decodable frames: {source_path}")
        final_sidecar = temporary_dir / "frames.jsonl"
        temp_sidecar.replace(final_sidecar)
        temporary_dir.replace(final_dir)
        return IngestedClip(
            name=clip.name,
            frames_jsonl=final_dir / "frames.jsonl",
            frame_count=sampled_count,
            source_fps=source_fps,
            sample_rate=sample_rate,
        )
    except Exception:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise
    finally:
        capture.release()


def ingest_manifest(
    manifest_path: str | Path = "data/real/clips.yaml",
    sample_rate: float = 1.0,
) -> list[IngestedClip]:
    """Ingest every clip, preserving a separate output sidecar per clip."""
    path = Path(manifest_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    manifest = load_manifest(path)
    if not manifest.clips:
        raise ValueError(f"No clips listed in {path}")
    clips_dir = path.parent / "clips"
    output_root = path.parent / "processed"
    return [
        ingest_clip(clip, clips_dir, output_root, sample_rate)
        for clip in manifest.clips
    ]
