"""Fetch licensed Pexels stock clips without scraping or inventing metadata."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import cv2
import numpy as np
import yaml

from app.real_video import ClipSpec, PROJECT_ROOT
from perception.image_zones import ImageZone, ImageZoneConfig


PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().lower()).strip("_")
    return value[:48] or "clip"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "CorvusStockReview/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            with destination.open("wb") as handle:
                shutil.copyfileobj(response, handle)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not download Pexels file: {exc}") from exc


def _contact_sheet(video_path: Path, clip_name: Path | str) -> tuple[Path, list[tuple[float, np.ndarray]]]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open downloaded clip: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        timestamps = [duration * index / 11 for index in range(12)]
        frames: list[tuple[float, np.ndarray]] = []
        for timestamp in timestamps:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
            if ok:
                frames.append((timestamp, frame))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"Could not read frames from downloaded clip: {video_path}")

    thumb_width, thumb_height = 320, 180
    canvas = np.full((thumb_height * 3, thumb_width * 4, 3), 24, dtype=np.uint8)
    for index, (timestamp, frame) in enumerate(frames):
        thumbnail = cv2.resize(frame, (thumb_width, thumb_height))
        row, column = divmod(index, 4)
        label = f"{timestamp:.1f}s"
        cv2.putText(
            thumbnail,
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        canvas[row * thumb_height:(row + 1) * thumb_height,
               column * thumb_width:(column + 1) * thumb_width] = thumbnail
    review_root = PROJECT_ROOT / "results" / "clip_review"
    review_root.mkdir(parents=True, exist_ok=True)
    contact_path = review_root / f"{clip_name}_contact.jpg"
    if not cv2.imwrite(str(contact_path), canvas):
        raise RuntimeError(f"Could not save contact sheet: {contact_path}")
    return contact_path, frames


def _near_camera_face(frame: np.ndarray) -> bool:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    height, width = frame.shape[:2]
    for x, y, face_width, face_height in faces:
        if (face_width * face_height) / (width * height) >= 0.01:
            return True
    return False


def _draft_note(contact_frames: list[tuple[float, np.ndarray]]) -> str:
    deltas: list[float] = []
    for index in range(1, len(contact_frames)):
        previous = cv2.cvtColor(contact_frames[index - 1][1], cv2.COLOR_BGR2GRAY)
        current = cv2.cvtColor(contact_frames[index][1], cv2.COLOR_BGR2GRAY)
        previous = cv2.resize(previous, (64, 64))
        current = cv2.resize(current, (64, 64))
        deltas.append(float(np.mean(cv2.absdiff(previous, current))))
    motion = "low" if sum(deltas) / max(1, len(deltas)) < 8 else "visible"
    return (
        "DRAFT_NEEDS_USER_CONFIRMATION: A stock clip with "
        f"{motion} frame-to-frame motion; review the contact sheet to confirm scene and events."
    )


def _rough_zones(clip_name: str, frame: np.ndarray) -> tuple[ImageZoneConfig, Path]:
    zones = ImageZoneConfig(
        status="DRAFT_NEEDS_USER_CONFIRMATION",
        zones=[
            ImageZone(
                name="yard_zone",
                polygon=[(0.05, 0.55), (0.95, 0.55), (0.95, 0.95), (0.05, 0.95)],
                sensitivity=1,
                restricted_hours=["22:00-05:00"],
            ),
        ],
    )
    review_root = PROJECT_ROOT / "results" / "clip_review"
    review_root.mkdir(parents=True, exist_ok=True)
    preview = frame.copy()
    height, width = preview.shape[:2]
    import cv2

    zone = zones.zones[0]
    points = [(round(x * width), round(y * height)) for x, y in zone.polygon]
    cv2.polylines(preview, [np.array(points, dtype=np.int32)], True, (245, 190, 70), 3)
    cv2.putText(
        preview,
        "DRAFT yard_zone",
        points[0],
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (245, 190, 70),
        2,
    )
    preview_path = review_root / f"{clip_name}_zones.jpg"
    if not cv2.imwrite(str(preview_path), preview):
        raise RuntimeError(f"Could not save zone preview: {preview_path}")
    return zones, preview_path


def fetch_candidates(
    query: str,
    limit: int,
    max_seconds: float,
    max_height: int,
    manifest_path: Path,
) -> list[dict]:
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("PEXELS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PEXELS_API_KEY is not configured in .env or the environment.")
    if limit <= 0:
        raise ValueError("limit must be positive")

    request = Request(
        f"{PEXELS_SEARCH_URL}?query={quote(query)}&per_page={max(limit, 1)}",
        headers={"Authorization": api_key},
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, json.JSONDecodeError, TimeoutError) as exc:
        raise RuntimeError(f"Pexels API search failed: {exc}") from exc

    clips_root = PROJECT_ROOT / "data" / "real" / "clips"
    zones_root = PROJECT_ROOT / "data" / "real" / "zones"
    manifest_path = manifest_path if manifest_path.is_absolute() else PROJECT_ROOT / manifest_path
    document = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"clips": []}
    if not isinstance(document, dict) or not isinstance(document.get("clips"), list):
        raise ValueError(f"Invalid manifest: {manifest_path}")

    kept: list[dict] = []
    for video in payload.get("videos", []):
        if len(kept) >= limit:
            break
        duration = float(video.get("duration", 0))
        if duration <= 0 or duration > max_seconds:
            continue
        files = [
            item for item in video.get("video_files", [])
            if isinstance(item, dict)
            and int(item.get("height", 0) or 0) >= 480
            and int(item.get("height", 0) or 0) <= max_height
            and item.get("link")
        ]
        if not files:
            continue
        selected = min(
            files,
            key=lambda item: (
                int(item.get("size", 10**18) or 10**18),
                int(item.get("height", 0) or 0) * int(item.get("width", 0) or 0),
            ),
        )
        video_id = str(video.get("id", ""))
        clip_name = f"pexels_{video_id}_{_slug(query)}"
        output_path = clips_root / f"{clip_name}.mp4"
        if output_path.exists():
            continue
        _download(selected["link"], output_path)

        contact_path, frames = _contact_sheet(output_path, clip_name)
        near_camera_face = any(_near_camera_face(frame) for _, frame in frames)
        if near_camera_face:
            output_path.unlink(missing_ok=True)
            kept.append({
                "clip": clip_name,
                "status": "FLAGGED_FOR_REVIEW",
                "reason": "possible close-up or identifiable face",
                "contact": None,
            })
            continue

        creator = video.get("user", {}).get("name", "")
        page_url = video.get("url", "")
        parsed = urlparse(page_url)
        if not creator or parsed.scheme != "https" or not parsed.netloc:
            output_path.unlink(missing_ok=True)
            continue

        wallclock = datetime(2026, 1, 1, 23, 58, tzinfo=timezone.utc)
        zones, zones_preview = _rough_zones(clip_name, frames[0][1])
        zones_path = zones_root / f"{clip_name}.yaml"
        zones_root.mkdir(parents=True, exist_ok=True)
        zones_path.write_text(
            yaml.safe_dump(zones.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        draft_note = _draft_note(frames)
        clip = ClipSpec(
            name=clip_name,
            file=output_path.name,
            source_site="Pexels",
            creator=creator,
            url=page_url,
            license="Pexels License",
            license_url="https://www.pexels.com/license/",
            attribution_text=f'"{clip_name}" by {creator}, provided under the Pexels License ({page_url}).',
            wallclock_start=wallclock,
            assumed_wallclock=True,
            one_line_ground_truth=draft_note,
            groq_consent=True,
            zones=[zone.name for zone in zones.zones],
            ground_truth_status="DRAFT_NEEDS_USER_CONFIRMATION",
            zone_status="DRAFT_NEEDS_USER_CONFIRMATION",
        )
        document["clips"].append(json.loads(clip.model_dump_json()))
        kept.append({
            "clip": clip_name,
            "status": "DRAFT_NEEDS_USER_CONFIRMATION",
            "duration": duration,
            "contact": str(contact_path),
            "zones": str(zones_preview),
        })

    manifest_path.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return kept
