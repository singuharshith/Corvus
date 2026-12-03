"""Interactive authoring of normalized image-space zone polygons."""

import argparse
from pathlib import Path

import cv2
import yaml

from app.real_video import load_manifest
from perception.image_zones import ImageZone, ImageZoneConfig, load_image_zones


ROOT = Path(__file__).resolve().parents[1]


def save_zone(zone: ImageZone, config_path: Path) -> None:
    """Add or replace one named zone in a clip's YAML configuration."""
    existing = ImageZoneConfig(zones=[], status="CONFIRMED")
    if config_path.is_file():
        existing = ImageZoneConfig.model_validate(
            yaml.safe_load(config_path.read_text(encoding="utf-8"))
        )
    zones = [item for item in existing.zones if item.name != zone.name]
    zones.append(zone)
    updated = ImageZoneConfig(zones=zones)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = config_path.with_suffix(config_path.suffix + ".tmp")
    try:
        temporary_path.write_text(
            yaml.safe_dump(
                updated.model_dump(mode="json"),
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        temporary_path.replace(config_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def update_manifest_zones(
    manifest_path: Path,
    clip_name: str,
    config_path: Path,
) -> None:
    """Keep the manifest's zone names aligned with its validated zone file."""
    document = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("clips"), list):
        raise ValueError(f"{manifest_path} must contain a YAML object with a clips list")
    clip = next(
        (
            item
            for item in document["clips"]
            if isinstance(item, dict) and item.get("name") == clip_name
        ),
        None,
    )
    if clip is None:
        raise ValueError(f"Clip '{clip_name}' is not listed in {manifest_path}")
    clip["zones"] = [zone.name for zone in load_image_zones(config_path)]
    clip["zone_status"] = "CONFIRMED"
    temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    try:
        temporary_path.write_text(
            yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        temporary_path.replace(manifest_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def edit_zone(
    image,
    name: str,
    sensitivity: int,
    restricted_hours: list[str],
    output_path: Path,
) -> ImageZone | None:
    """Show an image; click points, press S to save, U to undo, or Q to cancel."""
    height, width = image.shape[:2]
    scale = min(1.0, 1200 / width, 800 / height)
    display = cv2.resize(image, (round(width * scale), round(height * scale)))
    points: list[tuple[float, float]] = []
    window_name = f"Corvus zone editor: {name}"

    def mouse_callback(event, x, y, flags, parameter):
        del flags, parameter
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x / display.shape[1], y / display.shape[0]))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)
    saved_zone = None
    try:
        while True:
            canvas = display.copy()
            for index, (x, y) in enumerate(points):
                point = (round(x * canvas.shape[1]), round(y * canvas.shape[0]))
                cv2.circle(canvas, point, 5, (80, 230, 160), -1)
                if index:
                    prior = points[index - 1]
                    cv2.line(
                        canvas,
                        (round(prior[0] * canvas.shape[1]), round(prior[1] * canvas.shape[0])),
                        point,
                        (80, 230, 160),
                        2,
                    )
            cv2.putText(
                canvas,
                "Click polygon points | U undo | S save | Q cancel",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("u") and points:
                points.pop()
            elif key == ord("s"):
                if len(points) < 3:
                    print("Add at least three polygon points before saving.")
                    continue
                polygon = [(round(x, 6), round(y, 6)) for x, y in points]
                zone = ImageZone(
                    name=name,
                    polygon=polygon,
                    sensitivity=sensitivity,
                    restricted_hours=restricted_hours,
                )
                save_zone(zone, output_path)
                saved_zone = zone
                break
            elif key == ord("q"):
                break
    finally:
        cv2.destroyWindow(window_name)
    return saved_zone


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m app.zone_editor")
    parser.add_argument("--clip", required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument("--sensitivity", type=int, default=1, choices=range(4))
    parser.add_argument("--restricted-hours", action="append", default=[])
    parser.add_argument("--manifest", default="data/real/clips.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = load_manifest(manifest_path)
    clip = next((item for item in manifest.clips if item.name == args.clip), None)
    if clip is None:
        raise ValueError(f"Clip '{args.clip}' is not listed in {manifest_path}")
    clips_root = (manifest_path.parent / "clips").resolve()
    video_path = (clips_root / clip.file).resolve()
    try:
        video_path.relative_to(clips_root)
    except ValueError as exc:
        raise ValueError(f"Clip path must stay inside {clips_root}: {clip.file}") from exc
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open video: {video_path}")
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"Video has no readable first frame: {video_path}")
    finally:
        capture.release()

    config_path = manifest_path.parent / "zones" / f"{clip.name}.yaml"
    zone = edit_zone(
        image,
        args.zone,
        args.sensitivity,
        args.restricted_hours,
        config_path,
    )
    if zone is None:
        print("Zone editing cancelled; no file changes were made.")
    else:
        update_manifest_zones(manifest_path, clip.name, config_path)
        print(f"Saved zone '{zone.name}' to {config_path}")


if __name__ == "__main__":
    main()
