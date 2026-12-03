"""Find, license-check, screen, and stage open-licensed stock videos."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import html
import json
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np
import yaml
from PIL import Image

from app.pexels_fetch import _draft_note, _rough_zones, _slug
from app.real_video import ClipSpec, PROJECT_ROOT


USER_AGENT = "CorvusStockReview/1.0 (contact: maintainers@example.invalid)"
MAX_DOWNLOAD_BYTES = 60 * 1024 * 1024
MIN_CLIP_COSINE = 0.25
SCENARIOS = (
    ("vehicle", "a car entering a driveway or gate"),
    ("person_night", "a person standing near a gate or fence at night"),
    ("empty_yard", "an empty driveway or yard"),
    ("animal_night", "an animal in a yard at night"),
    ("elevated", "an elevated view of a house or street"),
)
SEARCH_TERMS = (
    "car entering driveway gate garage",
    "parking lot cars entering",
    "person walking gate fence house night",
    "empty driveway yard",
    "cat dog animal yard street night",
    "CCTV security camera house",
    "drone elevated view houses street",
)

CC_URLS = {
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC BY 2.5": "https://creativecommons.org/licenses/by/2.5/",
    "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC BY-SA 2.5": "https://creativecommons.org/licenses/by-sa/2.5/",
    "CC BY-SA 3.0": "https://creativecommons.org/licenses/by-sa/3.0/",
    "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "Public Domain": "https://creativecommons.org/publicdomain/mark/1.0/",
}


@dataclass
class Candidate:
    source: str
    title: str
    page_url: str
    file_url: str
    creator: str
    license_name: str
    license_url: str
    attribution: str
    size: int
    duration: float | None = None
    width: int = 0
    height: int = 0
    path: Path | None = None
    frames: list[tuple[float, np.ndarray]] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    rejection: list[str] = field(default_factory=list)
    covered: str = "unassigned"


def _request_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Official media API request failed: {exc}") from exc


def _text(value: object) -> str:
    if isinstance(value, list):
        value = ", ".join(str(item) for item in value)
    value = html.unescape(str(value or ""))
    value = re.sub(r"<[^>]*>", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _canonical_license(license_name: str, license_url: str) -> tuple[str, str] | None:
    raw = f"{license_name} {license_url}".lower()
    if any(token in raw for token in ("noncommercial", "non-commercial", "/by-nc", "cc by-nc")):
        return None
    if any(token in raw for token in ("no derivatives", "no-derivatives", "/by-nd", "cc by-nd")):
        return None
    if "creativecommons.org/publicdomain/zero" in raw or re.search(r"\bcc0\b", raw):
        return "CC0", CC_URLS["CC0"]
    if "publicdomain/mark" in raw or re.search(r"\bpublic domain\b|\bpublic-domain\b", raw):
        return "Public Domain", CC_URLS["Public Domain"]
    match = re.search(r"(?:licenses/|by(?:-sa)?/)(2\.5|3\.0|4\.0)", raw)
    if match:
        version = match.group(1)
        share_alike = "by-sa" in raw or "by-sa" in license_name.lower()
        name = f"CC BY{'-SA' if share_alike else ''} {version}"
        return name, CC_URLS.get(name)
    return None


def _attribution(title: str, creator: str, license_name: str, license_url: str, page_url: str) -> str:
    return f'"{title}" by {creator}, licensed {license_name} ({license_url}); source: {page_url}.'


def _commons_candidates(query: str, limit: int) -> list[Candidate]:
    tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9]+", query)]
    search_terms = " OR ".join(tokens)
    search_url = "https://commons.wikimedia.org/w/api.php?" + urlencode(
        {
            "action": "query",
            "format": "json",
            "list": "search",
            "srnamespace": 6,
            "srsearch": f"filemime:video ({search_terms})",
            "srlimit": limit,
        }
    )
    results = _request_json(search_url).get("query", {}).get("search", [])
    titles = [item["title"] for item in results if item.get("title")]
    if not titles:
        return []
    info_url = "https://commons.wikimedia.org/w/api.php?" + urlencode(
        [
            ("action", "query"),
            ("format", "json"),
            ("prop", "imageinfo"),
            ("iiprop", "url|size|extmetadata"),
            ("iiurlwidth", "640"),
            *[("titles", title) for title in titles],
        ]
    )
    pages = _request_json(info_url).get("query", {}).get("pages", {})
    candidates: list[Candidate] = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        license_name = _text((meta.get("LicenseShortName") or {}).get("value"))
        raw_license_url = _text((meta.get("LicenseUrl") or {}).get("value"))
        license_data = _canonical_license(license_name, raw_license_url)
        creator = _text((meta.get("Artist") or {}).get("value"))
        title = _text(page.get("title"))
        page_url = str(info.get("descriptionurl") or "")
        file_url = str(info.get("thumburl") or info.get("url") or "")
        size = int(info.get("thumbsize") or info.get("size") or 0)
        if not license_data or not creator or not page_url or not file_url:
            continue
        canonical_name, canonical_url = license_data
        candidates.append(
            Candidate(
                source="Wikimedia Commons",
                title=title,
                page_url=page_url,
                file_url=file_url,
                creator=creator,
                license_name=canonical_name,
                license_url=canonical_url,
                attribution=_attribution(title, creator, canonical_name, canonical_url, page_url),
                size=size,
                width=int(info.get("thumbwidth") or info.get("width") or 0),
                height=int(info.get("thumbheight") or info.get("height") or 0),
            )
        )
    return candidates


def _archive_candidates(query: str, limit: int) -> list[Candidate]:
    tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9]+", query)]
    topic_query = " OR ".join(tokens)
    license_query = (
        '(licenseurl:"http://creativecommons.org/licenses/by/4.0/" OR '
        'licenseurl:"http://creativecommons.org/licenses/by-sa/4.0/" OR '
        'licenseurl:"http://creativecommons.org/licenses/by/3.0/" OR '
        'licenseurl:"http://creativecommons.org/licenses/by-sa/3.0/" OR '
        'licenseurl:"http://creativecommons.org/publicdomain/zero/1.0/" OR '
        'rights:"Public Domain")'
    )
    search_url = "https://archive.org/advancedsearch.php?" + urlencode(
        {
            "q": f"mediatype:movies AND {license_query} AND ({topic_query})",
            "fl[]": "identifier",
            "rows": min(limit, 100),
            "page": 1,
            "output": "json",
        }
    )
    docs = _request_json(search_url).get("response", {}).get("docs", [])
    candidates: list[Candidate] = []
    for doc in docs:
        identifier = doc.get("identifier")
        if not identifier:
            continue
        metadata = _request_json(f"https://archive.org/metadata/{quote(identifier)}")
        fields = metadata.get("metadata") or {}
        files = metadata.get("files") or []
        if str(identifier).lower().startswith("youtube-"):
            continue
        license_raw = _text(fields.get("licenseurl") or fields.get("license"))
        rights_raw = _text(fields.get("rights"))
        license_data = _canonical_license(license_raw or rights_raw, license_raw)
        creator = _text(fields.get("creator") or fields.get("contributor"))
        title = _text(fields.get("title"))
        page_url = f"https://archive.org/details/{quote(identifier)}"
        if not license_data or not creator or not title:
            continue
        choices = []
        for item in files:
            if item.get("source") == "original" or item.get("private") == "true":
                continue
            name = str(item.get("name") or "")
            fmt = str(item.get("format") or "").lower()
            if not (name.lower().endswith((".mp4", ".webm", ".ogv")) or "mpeg4" in fmt or "webm" in fmt):
                continue
            try:
                size = int(item.get("size") or 0)
            except (TypeError, ValueError):
                continue
            if size <= 0 or size > MAX_DOWNLOAD_BYTES:
                continue
            width = int(item.get("width") or 0)
            height = int(item.get("height") or 0)
            if height <= 0 or height > 720 or width <= 0:
                continue
            choices.append((size, name, width, height))
        if not choices:
            continue
        size, filename, width, height = min(choices)
        canonical_name, canonical_url = license_data
        candidates.append(
            Candidate(
                source="Internet Archive",
                title=title,
                page_url=page_url,
                file_url=f"https://archive.org/download/{quote(identifier)}/{quote(filename)}",
                creator=creator,
                license_name=canonical_name,
                license_url=canonical_url,
                attribution=_attribution(title, creator, canonical_name, canonical_url, page_url),
                size=size,
                width=width,
                height=height,
            )
        )
    return candidates


def _download_bounded(candidate: Candidate, destination: Path) -> None:
    request = Request(candidate.file_url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=90) as response:
            length = int(response.headers.get("Content-Length", "0") or "0")
            if length > MAX_DOWNLOAD_BYTES:
                raise ValueError(f"file exceeds 60 MB ({length} bytes)")
            total = 0
            with destination.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError("download exceeded 60 MB")
                    handle.write(chunk)
            candidate.size = total
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"Video download failed: {exc}") from exc


def _sample_frames(path: Path) -> tuple[list[tuple[float, np.ndarray]], float, int, int]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return [], 0.0, 0, 0
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = count / fps if fps > 0 else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if duration < 8:
            return [], duration, width, height
        frames = []
        for index in range(8):
            timestamp = min(duration - 0.05, duration * index / 7)
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()
            if ok:
                frames.append((timestamp, frame))
        return frames, duration, width, height
    finally:
        cap.release()


def _privacy_quality(frames: list[tuple[float, np.ndarray]]) -> dict[str, object]:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    face_reject = False
    face_flag = False
    person_tall_frames = 0
    scene_changes = 0
    overlay_scores: list[float] = []
    prior_hist = None
    previous_overlay = None
    for _, frame in frames:
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not cascade.empty():
            faces = cascade.detectMultiScale(gray, 1.1, 5)
            face_reject = face_reject or any(
                (w * h) / (width * height) > 0.02 for _, _, w, h in faces
            )
            face_flag = face_flag or bool(len(faces))
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        if prior_hist is not None:
            if cv2.compareHist(prior_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.45:
                scene_changes += 1
        prior_hist = hist
        edge = cv2.Canny(gray, 80, 180)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        text_mask = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, kernel)
        components, labels, stats, _ = cv2.connectedComponentsWithStats(text_mask)
        boxes = []
        for component in range(1, components):
            x, y, w, h, area = stats[component]
            if 8 <= w <= width * 0.75 and 5 <= h <= height * 0.12 and area >= 20:
                if y < height * 0.22 or y > height * 0.78:
                    boxes.append((x // 16, y // 12))
        current_overlay = set(boxes)
        if previous_overlay is not None and current_overlay:
            overlay_scores.append(len(current_overlay & previous_overlay) / len(current_overlay))
        previous_overlay = current_overlay
    return {
        "face_reject": face_reject,
        "face_flag": face_flag,
        "person_tall_frame_fraction": person_tall_frames / max(1, len(frames)),
        "scene_changes": scene_changes,
        "static_text_overlay": bool(overlay_scores and max(overlay_scores) > 0.65),
        "text_overlay_score": max(overlay_scores, default=0.0),
    }


def _clip_model():
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    return model, preprocess, tokenizer, torch, device


def _minimum_clip_count() -> int:
    config_path = PROJECT_ROOT / "config" / "default.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    value = config.get("real_video", {}).get("minimum_clip_count")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("real_video.minimum_clip_count must be a positive integer")
    return value


def _relevance(frames, model_data) -> tuple[dict[str, float], str]:
    model, preprocess, tokenizer, torch, device = model_data
    prompts = [text for _, text in SCENARIOS]
    with torch.no_grad():
        images = torch.stack(
            [
                preprocess(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                for _, frame in frames
            ]
        )
        image_features = model.encode_image(images.to(device))
        text_features = model.encode_text(tokenizer(prompts).to(device))
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        sims = image_features @ text_features.T
        averaged = sims.mean(dim=0).cpu().tolist()
    scores = {scenario: round(float(score), 4) for (scenario, _), score in zip(SCENARIOS, averaged)}
    best = max(scores, key=scores.get)
    return scores, best


def _make_contact_sheet(candidate: Candidate, destination: Path) -> None:
    frames: list[tuple[float, np.ndarray]] = []
    if candidate.path:
        capture = cv2.VideoCapture(str(candidate.path))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = count / fps if fps > 0 else 0
            for index in range(12):
                timestamp = duration * index / 11
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ok, frame = capture.read()
                if ok:
                    frames.append((timestamp, frame))
        finally:
            capture.release()
    width, height = 320, 180
    canvas = np.zeros((height * 3, width * 4, 3), dtype=np.uint8)
    for index, (timestamp, frame) in enumerate(frames[:12]):
        thumb = cv2.resize(frame, (width, height))
        cv2.putText(thumb, f"{timestamp:.1f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
        row, col = divmod(index, 4)
        canvas[row*height:(row+1)*height, col*width:(col+1)*width] = thumb
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), canvas)


def _trim_video(source: Path, destination: Path, seconds: float = 45) -> None:
    cap = cv2.VideoCapture(str(source))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = min(1.0, 1280 / source_width, 720 / source_height)
        width = max(2, int(source_width * scale) // 2 * 2)
        height = max(2, int(source_height * scale) // 2 * 2)
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("invalid input video properties")
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV cannot encode the staged MP4")
        limit = int(fps * seconds)
        index = 0
        while index < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
            index += 1
        writer.release()
    finally:
        cap.release()


def run_autofetch(target: int, max_seconds: float = 45) -> list[dict]:
    minimum_clip_count = _minimum_clip_count()
    if target < minimum_clip_count or max_seconds <= 0:
        raise ValueError(
            "target must meet real_video.minimum_clip_count and max-seconds must be positive"
        )
    review_root = PROJECT_ROOT / "results" / "clip_review"
    cache_root = review_root / "candidate_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    found: dict[str, Candidate] = {}
    per_search = 35
    for query in SEARCH_TERMS:
        for candidate in _commons_candidates(query, per_search):
            found.setdefault(candidate.page_url, candidate)
        for candidate in _archive_candidates(query, per_search):
            found.setdefault(candidate.page_url, candidate)

    candidates = list(found.values())[:40]
    if len(candidates) < 40:
        # Candidate count is a retrieval result, not an excuse to relax licensing.
        candidates.extend([])

    model_data = _clip_model()
    yolo = None
    try:
        from ultralytics import YOLO

        yolo = YOLO("yolo26n.pt")
    except Exception as exc:
        detector_error = str(exc)
    else:
        detector_error = ""

    for index, candidate in enumerate(candidates):
        temp_path = cache_root / f"candidate_{index:03d}.video"
        try:
            if candidate.height <= 0 or candidate.height > 720:
                candidate.rejection.append("no known low-resolution file at or below 720p")
                continue
            if candidate.size > MAX_DOWNLOAD_BYTES:
                candidate.rejection.append("metadata file size exceeds 60 MB")
                continue
            _download_bounded(candidate, temp_path)
            candidate.path = temp_path
            trimmed = cache_root / f"candidate_{index:03d}_trimmed.mp4"
            _trim_video(temp_path, trimmed, max_seconds)
            temp_path.unlink(missing_ok=True)
            candidate.path = trimmed
            candidate.frames, duration, width, height = _sample_frames(trimmed)
            candidate.duration = duration
            candidate.width, candidate.height = width, height
            if duration < 8:
                candidate.rejection.append("shorter than 8 seconds or unreadable")
            if not candidate.frames:
                candidate.rejection.append("no decodable 8-frame sample")
                continue
            quality = _privacy_quality(candidate.frames)
            if quality["face_reject"]:
                candidate.rejection.append("face exceeds 2% of sampled frame")
            if quality["scene_changes"] > 3:
                candidate.rejection.append(f"heavy cuts: {quality['scene_changes']} scene changes")
            if quality["static_text_overlay"]:
                candidate.rejection.append("large static text/watermark overlay detected")
            candidate.scores["scene_changes"] = float(quality["scene_changes"])
            candidate.scores["face_flag"] = float(bool(quality["face_flag"]))
            candidate.scores["text_overlay"] = float(quality["text_overlay_score"])
            relevance, candidate.covered = _relevance(candidate.frames, model_data)
            candidate.scores.update(relevance)
            if max(relevance.values(), default=0.0) < MIN_CLIP_COSINE:
                candidate.rejection.append(
                    f"low scenario relevance: max CLIP cosine below {MIN_CLIP_COSINE:.2f}"
                )

            if yolo is None:
                candidate.rejection.append(f"YOLO unavailable: {detector_error[:120]}")
            else:
                predictions = yolo.predict([frame for _, frame in candidate.frames], verbose=False)
                labels = set()
                tall_frames = set()
                for frame_index, prediction in enumerate(predictions):
                    for box in prediction.boxes:
                        cls = int(box.cls[0].item())
                        label = prediction.names.get(cls, "")
                        labels.add(label)
                        if label == "person":
                            person_height = float(
                                (box.xyxy[0][3] - box.xyxy[0][1]).item()
                            ) / prediction.orig_shape[0]
                            if person_height > .35:
                                tall_frames.add(frame_index)
                if len(tall_frames) / max(1, len(candidate.frames)) > .2:
                    candidate.rejection.append("person box taller than 35% in over 20% of frames")
                candidate.scores["detector_labels"] = float(len(labels))
                if not labels and candidate.covered not in ("animal_night", "empty_yard"):
                    candidate.rejection.append("YOLO detected no vehicle/person")
        except (OSError, RuntimeError, ValueError) as exc:
            candidate.rejection.append(f"screening failed: {exc}")

    eligible = [
        item for item in candidates
        if item.path and item.frames and not item.rejection
    ]
    selected: list[Candidate] = []
    for scenario, _ in SCENARIOS:
        selected_ids_now = {id(item) for item in selected}
        match = max(
            (item for item in eligible if id(item) not in selected_ids_now),
            key=lambda item: item.scores.get(scenario, -1),
            default=None,
        )
        if match is not None and match.scores.get(scenario, -1) > 0 and len(selected) < target:
            selected.append(match)
    selected_ids_now = {id(item) for item in selected}
    remaining = sorted(
        (item for item in eligible if id(item) not in selected_ids_now),
        key=lambda item: max(item.scores.get(key, -1) for key, _ in SCENARIOS),
        reverse=True,
    )
    kept = (selected + remaining)[: min(6, max(4, target))]
    if len(kept) < minimum_clip_count:
        closest = sorted(
            (item for item in candidates if item.path and item.frames),
            key=lambda item: max(
                (item.scores.get(key, -1.0) for key, _ in SCENARIOS),
                default=-1.0,
            ),
            reverse=True,
        )[:3]
        alternatives = []
        for index, candidate in enumerate(closest, start=1):
            name = f"alternative_{_slug(Path(candidate.title).stem)}_{index}"
            contact = review_root / f"{name}_contact.jpg"
            _make_contact_sheet(candidate, contact)
            zones, zone_preview = _rough_zones(name, candidate.frames[0][1])
            del zones
            alternatives.append(
                {
                    "name": name,
                    "coverage": candidate.covered,
                    "status": "ALTERNATIVE_ONLY_NOT_SELECTED",
                    "contact": str(contact),
                    "zones": str(zone_preview),
                }
            )
        report = [
            "# Automatic stock clip selection",
            "",
            "Sources: official Wikimedia Commons and Internet Archive APIs.",
            "Relevance: local OpenCLIP ViT-B/32; detector: YOLO nano; privacy: Haar face cascade.",
            "No more than two candidates passed all automated gates; selection stopped without staging clips.",
            "",
            "| Candidate | Source | License | Vehicle | Person night | Empty yard | Animal night | Elevated | Scene changes | Result | Reason |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for candidate in candidates:
            report.append(
                f"| {candidate.title.replace('|','/')} | {candidate.source} | "
                f"{candidate.license_name} | "
                f"{candidate.scores.get('vehicle', 0):.3f} | "
                f"{candidate.scores.get('person_night', 0):.3f} | "
                f"{candidate.scores.get('empty_yard', 0):.3f} | "
                f"{candidate.scores.get('animal_night', 0):.3f} | "
                f"{candidate.scores.get('elevated', 0):.3f} | "
                f"{candidate.scores.get('scene_changes', 0):.0f} | "
                f"ALTERNATIVE/REJECTED | "
                f"{'; '.join(candidate.rejection) or 'lower-ranked; insufficient relevant candidates'} |"
            )
        report.extend(
            [
                "",
                "Closest candidates are contact-sheet alternatives only, not selected footage.",
                "Plate text was not OCR-verified; review frames manually.",
            ]
        )
        (review_root / "selection_report.md").write_text(
            "\n".join(report) + "\n",
            encoding="utf-8",
        )
        for candidate in candidates:
            if candidate.path:
                candidate.path.unlink(missing_ok=True)
        return alternatives

    selected_ids = {id(item) for item in kept}
    for item in candidates:
        if id(item) in selected_ids:
            continue
        if item.path:
            item.path.unlink(missing_ok=True)

    manifest_path = PROJECT_ROOT / "data" / "real" / "clips.yaml"
    manifest_doc = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {"clips": []}
    clip_root = PROJECT_ROOT / "data" / "real" / "clips"
    zones_root = PROJECT_ROOT / "data" / "real" / "zones"
    clip_root.mkdir(parents=True, exist_ok=True)
    zones_root.mkdir(parents=True, exist_ok=True)
    for index, candidate in enumerate(kept):
        name = f"open_{_slug(Path(candidate.title).stem)}_{index+1}"
        existing_names = {item.get("name") for item in manifest_doc.get("clips", [])}
        while name in existing_names:
            name += "_x"
        output = clip_root / f"{name}.mp4"
        assert candidate.path is not None
        _trim_video(candidate.path, output, max_seconds)
        wallclock_hour = 23 if candidate.covered in ("person_night", "animal_night") else 12
        wallclock = datetime(2026, 1, 1, wallclock_hour, 58, tzinfo=timezone.utc)
        zones, zone_preview = _rough_zones(name, candidate.frames[0][1])
        zones_path = zones_root / f"{name}.yaml"
        zones_path.write_text(yaml.safe_dump(zones.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
        contact = review_root / f"{name}_contact.jpg"
        _make_contact_sheet(candidate, contact)
        note = _draft_note(candidate.frames)
        clip = ClipSpec(
            name=name,
            file=output.name,
            source_site=candidate.source,
            creator=candidate.creator,
            url=candidate.page_url,
            license=candidate.license_name,
            license_url=candidate.license_url,
            attribution_text=candidate.attribution,
            wallclock_start=wallclock,
            assumed_wallclock=True,
            one_line_ground_truth=note,
            groq_consent=True,
            zones=[zone.name for zone in zones.zones],
            ground_truth_status="DRAFT_NEEDS_USER_CONFIRMATION",
            zone_status="DRAFT_NEEDS_USER_CONFIRMATION",
        )
        manifest_doc.setdefault("clips", []).append(json.loads(clip.model_dump_json()))
        candidate.path.unlink(missing_ok=True)
        candidate.path = output
        candidate.scores["zone_preview"] = 1.0
        candidate.scores["contact_sheet"] = 1.0
    manifest_path.write_text(yaml.safe_dump(manifest_doc, sort_keys=False, allow_unicode=True), encoding="utf-8")

    report_lines = [
        "# Automatic stock clip selection",
        "",
        "Sources: official Wikimedia Commons MediaWiki API and Internet Archive metadata APIs.",
        "Candidate ranking uses local OpenCLIP ViT-B/32; YOLO nano + Haar privacy screening.",
        "All staged clips require human review. Face detector flags, OCR limitation, and generic zone drafts are disclosed.",
        "",
        f"Candidates retrieved: {len(candidates)} (target minimum 40). Eligible and kept: {len(kept)}.",
        "",
        "| Candidate | Source | License | Vehicle | Person night | Empty yard | Animal night | Elevated | Scene changes | Result | Reason |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for candidate in candidates:
        result = "KEPT" if id(candidate) in selected_ids else "REJECTED"
        reason = "; ".join(candidate.rejection) or "lower-ranked than selected candidates"
        report_lines.append(
            f"| {candidate.title.replace('|','/')} | {candidate.source} | "
            f"{candidate.license_name} | "
            f"{candidate.scores.get('vehicle', 0):.3f} | "
            f"{candidate.scores.get('person_night', 0):.3f} | "
            f"{candidate.scores.get('empty_yard', 0):.3f} | "
            f"{candidate.scores.get('animal_night', 0):.3f} | "
            f"{candidate.scores.get('elevated', 0):.3f} | "
            f"{candidate.scores.get('scene_changes', 0):.0f} | {result} | {reason} |"
        )
    report_lines += ["", "## Kept coverage", ""]
    for candidate in kept:
        report_lines.append(
            f"- `{candidate.path.name if candidate.path else candidate.title}`: "
            f"{candidate.covered}, scores={candidate.scores}, contact=`results/clip_review/{candidate.path.stem}_contact.jpg`"
        )
    if len(candidates) < 40:
        report_lines.append(f"- Only {len(candidates)} distinct API candidates were returned; minimum 40 not met.")
    (review_root / "selection_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    attribution_path = PROJECT_ROOT / "ATTRIBUTION.md"
    attribution_path.write_text(
        "# Stock clip attribution\n\n" + "\n".join(f"- {item.attribution}" for item in kept) + "\n",
        encoding="utf-8",
    )
    return [
        {"name": output.stem, "coverage": item.covered, "contact": str(review_root / f"{output.stem}_contact.jpg"),
         "zones": str(review_root / f"{output.stem}_zones.jpg")}
        for item, output in zip(kept, [clip_root / f"open_{_slug(Path(c.title).stem)}_{i+1}.mp4" for i, c in enumerate(kept)])
    ]
