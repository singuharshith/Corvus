"""Export architecture sketches as PNGs using the already-pinned Pillow dependency."""

import math
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "diagrams"
WIDTH, HEIGHT = 1400, 800
BOX_SIZE = (190, 86)


def _arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int]) -> None:
    draw.line((start, end), fill="#617488", width=3)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    size = 12
    points = [
        end,
        (
            round(end[0] - size * math.cos(angle - math.pi / 6)),
            round(end[1] - size * math.sin(angle - math.pi / 6)),
        ),
        (
            round(end[0] - size * math.cos(angle + math.pi / 6)),
            round(end[1] - size * math.sin(angle + math.pi / 6)),
        ),
    ]
    draw.polygon(points, fill="#617488")


def _render(
    title: str,
    nodes: dict[str, tuple[int, int, str]],
    edges: list[tuple[str, str]],
    filename: str,
) -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#f7f9fc")
    draw = ImageDraw.Draw(image)
    draw.text((40, 28), title, fill="#13243a")
    half_width, half_height = BOX_SIZE[0] // 2, BOX_SIZE[1] // 2
    for source, target in edges:
        sx, sy, _ = nodes[source]
        tx, ty, _ = nodes[target]
        dx, dy = tx - sx, ty - sy
        length = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / length, dy / length
        _arrow(
            draw,
            (round(sx + ux * half_width * 0.8), round(sy + uy * half_height * 0.8)),
            (round(tx - ux * half_width * 0.8), round(ty - uy * half_height * 0.8)),
        )
    for _key, (x, y, label) in nodes.items():
        bounds = (
            x - half_width,
            y - half_height,
            x + half_width,
            y + half_height,
        )
        draw.rounded_rectangle(
            bounds,
            radius=14,
            fill="#e5eef8",
            outline="#3d678d",
            width=3,
        )
        lines = textwrap.wrap(label, width=23)
        line_height = 22
        text_height = len(lines) * line_height
        draw.multiline_text(
            (x, y - text_height // 2),
            "\n".join(lines),
            fill="#13243a",
            anchor="ma",
            align="center",
            spacing=3,
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT / filename)


def main() -> None:
    _render(
        "Corvus architecture",
        {
            "input": (140, 180, "Scenario YAML or user-supplied licensed clip"),
            "stream": (400, 180, "Frames and telemetry stream"),
            "perception": (660, 180, "Mock parser or YOLO + ByteTrack + consented VLM"),
            "gate": (920, 180, "Image zones, dwell and keyframe gate"),
            "storage": (1180, 180, "SQLite, FTS5 and gated vector index"),
            "entities": (400, 500, "Entity and visit tracker"),
            "reasoning": (660, 500, "Rules, habits and hypotheses"),
            "dossier": (920, 500, "Skeptic, dedupe and alert dossier"),
            "agent": (1180, 500, "Local tools, LangGraph and citation validation"),
        },
        [
            ("input", "stream"),
            ("stream", "perception"),
            ("perception", "gate"),
            ("gate", "storage"),
            ("gate", "entities"),
            ("entities", "reasoning"),
            ("reasoning", "dossier"),
            ("storage", "agent"),
            ("dossier", "agent"),
        ],
        "architecture.png",
    )
    _render(
        "Alert decision flow",
        {
            "frame": (160, 300, "Frame, telemetry and image-space zone"),
            "rules": (410, 300, "Rules and alert candidates"),
            "skeptic": (660, 300, "Skeptic review"),
            "dedupe": (910, 300, "Dedupe and cooldown"),
            "alert": (1170, 300, "Alert plus evidence dossier"),
            "reject": (660, 560, "No alert; retain evidence and provenance"),
        },
        [
            ("frame", "rules"),
            ("rules", "skeptic"),
            ("skeptic", "dedupe"),
            ("dedupe", "alert"),
            ("skeptic", "reject"),
            ("dedupe", "reject"),
        ],
        "alert_flow.png",
    )
    _render(
        "Memory tiers",
        {
            "frames": (160, 300, "All sampled frames"),
            "metadata": (430, 180, "SQLite metadata and FTS5"),
            "vectors": (430, 430, "Keyframe-only vectors"),
            "working": (700, 300, "Recent working memory"),
            "hourly": (950, 180, "Hourly summaries"),
            "daily": (950, 430, "Daily summaries and habits"),
            "retrieval": (1200, 300, "Agent evidence tools"),
        },
        [
            ("frames", "metadata"),
            ("frames", "vectors"),
            ("metadata", "retrieval"),
            ("vectors", "retrieval"),
            ("working", "hourly"),
            ("working", "daily"),
            ("hourly", "retrieval"),
            ("daily", "retrieval"),
        ],
        "memory_tiers.png",
    )
    _render(
        "Evidence-grounded agent graph",
        {
            "question": (160, 300, "User question"),
            "guard": (410, 300, "Input guardrails"),
            "model": (660, 300, "Mock or Groq LangGraph model"),
            "tools": (910, 300, "Bounded local frame and alert tools"),
            "validate": (1160, 180, "Validate frame and alert citations"),
            "answer": (1160, 430, "Cited answer or evidence-based abstention"),
            "refuse": (660, 560, "Safe refusal"),
        },
        [
            ("question", "guard"),
            ("guard", "model"),
            ("model", "tools"),
            ("tools", "model"),
            ("model", "validate"),
            ("validate", "answer"),
            ("guard", "refuse"),
        ],
        "agent_graph.png",
    )
    print(f"Rendered four diagrams to {OUTPUT}")


if __name__ == "__main__":
    main()
