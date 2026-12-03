"""Optional Pillow top-down frame renderer.

Purpose: render deterministic synthetic property frames from frame text.
Inputs: FrameInput and output PNG path.
Outputs: a top-down property image.
"""

from pathlib import Path
import re

from PIL import Image, ImageDraw

from fusion.zone_mapping import PROPERTY, zone_center
from sim.schema import FrameInput


def render_frame(
    frame: FrameInput,
    output_path: str | Path,
    include_annotations: bool = True,
) -> None:
    """Render labeled property zones, observed actor, and drone pose."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (500, 400), "#101b2c" if frame.ts.hour < 6 or frame.ts.hour >= 20 else "#cbd5e1")
    draw = ImageDraw.Draw(image)

    def point(x: float, y: float) -> tuple[int, int]:
        return (round(10 + x * 4.8), round(390 - y * 4.8))

    def draw_zone_label(label: str, center: tuple[int, int], fill: str, color: str) -> None:
        bounds = draw.textbbox((0, 0), label)
        text_width = bounds[2] - bounds[0]
        text_height = bounds[3] - bounds[1]
        padding_x, padding_y = 6, 3
        box_width = text_width + 2 * padding_x
        box_height = text_height + 2 * padding_y
        left = min(
            image.width - box_width - 4,
            max(4, center[0] - box_width // 2),
        )
        top = min(
            image.height - box_height - 4,
            max(4, center[1] - box_height // 2),
        )
        draw.rounded_rectangle(
            (left, top, left + box_width, top + box_height),
            radius=4,
            fill=fill,
        )
        draw.text(
            (left + padding_x, top + padding_y - bounds[1]),
            label,
            fill=color,
        )

    for zone_id, zone in PROPERTY["zones"].items():
        polygon = [point(x, y) for x, y in zone["polygon"]]
        fill = "#1a2c3a" if frame.ts.hour < 6 or frame.ts.hour >= 20 else "#dce8df"
        draw.polygon(polygon, fill=fill, outline="#607d83", width=2)
        center = point(*zone_center(zone_id))
        if include_annotations:
            draw_zone_label(
                zone_id,
                center,
                "#0b1420" if frame.ts.hour < 6 or frame.ts.hour >= 20 else "#f1f5f2",
                "#9bc7bc" if frame.ts.hour < 6 or frame.ts.hour >= 20 else "#263b3b",
            )

    text = frame.frame_text.lower()
    actor_cls = next(
        (name for name in ("person", "truck", "car", "van", "motorbike", "cat", "dog") if re.search(rf"\b{name}\b", text)),
        None,
    )
    actor_zone = next((name for name in PROPERTY["zones"] if name in text), None)
    if actor_cls and actor_zone:
        actor_x, actor_y = point(*zone_center(actor_zone))
        color_match = re.search(r"\b(blue|brown|white|gray|black|red)\b", text)
        color = {
            "blue": "#3183e6",
            "brown": "#8a5638",
            "white": "#eef2f7",
            "gray": "#89919d",
            "black": "#171c24",
            "red": "#e34f4f",
        }.get(color_match.group(1), "#efb84d") if color_match else "#efb84d"
        if actor_cls == "person":
            draw.ellipse((actor_x - 8, actor_y - 8, actor_x + 8, actor_y + 8), fill=color, outline="#ffffff", width=2)
            draw.line((actor_x, actor_y + 8, actor_x, actor_y + 17), fill="#ffffff", width=3)
        elif actor_cls in {"cat", "dog"}:
            draw.ellipse((actor_x - 6, actor_y - 6, actor_x + 6, actor_y + 6), fill=color, outline="#ffffff", width=2)
        else:
            draw.rounded_rectangle((actor_x - 17, actor_y - 9, actor_x + 17, actor_y + 9), radius=4, fill=color, outline="#ffffff", width=2)
        if include_annotations:
            draw.text((actor_x + 12, actor_y - 18), actor_cls, fill="#f3f6fb")

    if frame.telemetry is not None:
        drone_x, drone_y = point(frame.telemetry.x, frame.telemetry.y)
        draw.ellipse((drone_x - 7, drone_y - 7, drone_x + 7, drone_y + 7), fill="#47e0c1", outline="#f4ffff", width=2)
        drone_label = "DRONE"
        label_bounds = draw.textbbox((0, 0), drone_label)
        label_x = min(image.width - (label_bounds[2] - label_bounds[0]) - 4, drone_x + 9)
        label_y = min(image.height - (label_bounds[3] - label_bounds[1]) - 4, max(4, drone_y - 6))
        draw.text((label_x, label_y - label_bounds[1]), drone_label, fill="#b9fff0")

    if include_annotations:
        text_color = "#e9f2ff" if frame.ts.hour < 6 or frame.ts.hour >= 20 else "#142333"
        draw.text((10, 8), frame.frame_text[:74], fill=text_color)
        draw.text((10, 382), frame.ts.isoformat(), fill=text_color)
    image.save(path)
