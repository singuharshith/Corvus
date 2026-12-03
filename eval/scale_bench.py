"""Measured SQLite, flat-vector, query-latency, and context-size benchmark."""

import csv
from datetime import datetime, timedelta
import gc
import json
import math
import os
from pathlib import Path
import platform
import statistics
import tempfile
from time import perf_counter

from PIL import Image, ImageDraw

from memory.db import FrameDatabase
from memory.vectors import VectorStore


ROOT = Path(__file__).resolve().parents[1]
FRAME_COUNTS = (10_000, 50_000, 200_000)
VECTOR_DIMENSIONS = 8
VECTOR = [1.0, 0.1, 0.2, 0.05, 0.4, 0.3, 0.1, 0.2]


def _build_database(path: Path, frame_count: int) -> FrameDatabase:
    database = FrameDatabase(path)
    start = datetime(2026, 1, 1)
    for batch_start in range(0, frame_count, 5000):
        frames = []
        objects = []
        fts = []
        for index in range(batch_start, min(batch_start + 5000, frame_count)):
            frame_id = f"F{index:09d}"
            ts = (start + timedelta(seconds=index * 10)).isoformat()
            cls = ("truck", "car", "person", "animal")[index % 4]
            caption = f"{cls} at garage, synthetic frame {index}"
            frames.append(
                (
                    frame_id,
                    ts,
                    f"frames/{frame_id}.png",
                    caption,
                    "garage",
                    1.0,
                    int(index % 10 == 0),
                    int(index % 10 == 0),
                    frame_id if index % 10 == 0 else f"F{index - index % 10:09d}",
                    "{}",
                    "{}",
                    "sim_mock",
                    0,
                )
            )
            objects.append((frame_id, cls, "{}", "static", 0.9, "garage", "sim_mock"))
            fts.append((frame_id, caption))
        database.connection.executemany(
            """
            INSERT INTO frames(
                frame_id, ts, image, caption, zone, zone_confidence, keyframe,
                is_keyframe, key_ref, telemetry_json, scene_graph_json, provenance,
                assumed_wallclock
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            frames,
        )
        database.connection.executemany(
            """
            INSERT INTO objects(frame_id, cls, attributes, action, confidence, zone, provenance)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            objects,
        )
        database.connection.executemany(
            "INSERT INTO frames_fts(frame_id, caption) VALUES (?, ?)",
            fts,
        )
    database.connection.commit()
    return database


def _write_vectors(path: Path, frame_count: int, gated: bool) -> dict:
    started = perf_counter()
    store = VectorStore(path, defer_writes=True)
    for index in range(frame_count):
        if not gated or index % 10 == 0:
            vector = list(VECTOR)
            vector[index % VECTOR_DIMENSIONS] += (index % 7) / 100
            store.add(f"F{index:09d}", vector)
    store.save()
    elapsed_s = perf_counter() - started
    return {
        "entries": len(store.vectors),
        "size_bytes": path.stat().st_size,
        "build_time_seconds": round(elapsed_s, 6),
    }


def _query(connection, vector_store: VectorStore, query_type: str) -> None:
    if query_type == "time_range":
        connection.execute(
            "SELECT frame_id FROM frames WHERE ts >= ? AND ts <= ? LIMIT 50",
            ("2026-01-01T00:10:00", "2026-01-02T00:10:00"),
        ).fetchall()
    elif query_type == "object":
        connection.execute(
            """
            SELECT f.frame_id FROM frames f JOIN objects o ON o.frame_id = f.frame_id
            WHERE o.cls = 'truck' AND o.zone = 'garage' LIMIT 50
            """
        ).fetchall()
    elif query_type == "fts":
        connection.execute(
            "SELECT frame_id FROM frames_fts WHERE frames_fts MATCH ? LIMIT 50",
            ('"truck" AND "garage"',),
        ).fetchall()
    elif query_type == "semantic":
        vector_store.nearest(VECTOR, limit=20)
    elif query_type == "hybrid":
        lexical = {
            row[0]
            for row in connection.execute(
                "SELECT frame_id FROM frames_fts WHERE frames_fts MATCH ? LIMIT 100",
                ('"truck" AND "garage"',),
            )
        }
        semantic = {
            frame_id
            for frame_id, _score in vector_store.nearest(VECTOR, limit=100)
        }
        lexical.intersection(semantic)
    else:
        raise ValueError(f"Unknown benchmark query type: {query_type}")


def _measure_queries(connection, vector_store: VectorStore, repeats: int) -> dict:
    results = {}
    for query_type in ("time_range", "object", "fts", "semantic", "hybrid"):
        samples = []
        for _ in range(repeats):
            started = perf_counter()
            _query(connection, vector_store, query_type)
            samples.append((perf_counter() - started) * 1000)
        ordered = sorted(samples)
        results[query_type] = {
            "p50_ms": round(statistics.median(samples), 3),
            "p95_ms": round(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 3),
            "repeats": repeats,
        }
    return results


def _measure_context(connection) -> list[dict]:
    result = []
    for length in (1, 5, 20, 50):
        rows = connection.execute(
            """
            SELECT frame_id, ts, caption, zone, provenance FROM frames
            ORDER BY ts LIMIT ?
            """,
            (length,),
        ).fetchall()
        context = [
            {
                "frame_id": row["frame_id"],
                "ts": row["ts"],
                "caption": row["caption"],
                "zone": row["zone"],
                "provenance": row["provenance"],
            }
            for row in rows
        ]
        result.append(
            {
                "records": len(context),
                "utf8_bytes": len(
                    json.dumps(context, ensure_ascii=True).encode("utf-8")
                ),
            }
        )
    return result


def _draw_size_chart(rows: list[dict], path: Path) -> None:
    image = Image.new("RGB", (1100, 620), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 20), "SQLite plus vector index size (measured bytes)", fill="#142333")
    max_value = max(
        max(mode["total_index_size_bytes"] for mode in row["modes"].values())
        for row in rows
    )
    chart_bottom, chart_height = 500, 400
    draw.line((70, 90, 70, chart_bottom), fill="#263746", width=2)
    draw.line((70, chart_bottom, 1060, chart_bottom), fill="#263746", width=2)
    colors = {"gated": "#337ab7", "ungated": "#e38c35"}
    for index, row in enumerate(rows):
        x = 120 + index * 310
        for offset, mode in enumerate(("gated", "ungated")):
            value = row["modes"][mode]["total_index_size_bytes"]
            bar_height = round(value / max_value * chart_height) if max_value else 0
            left = x + offset * 70
            draw.rectangle((left, chart_bottom - bar_height, left + 52, chart_bottom), fill=colors[mode])
            draw.text((left - 4, chart_bottom - bar_height - 18), f"{value / 1e6:.1f} MB", fill="#142333")
        draw.text((x, chart_bottom + 10), f"{row['frames']:,} frames", fill="#142333")
    for index, mode in enumerate(("gated", "ungated")):
        x = 430 + index * 150
        draw.rectangle((x, 560, x + 20, 580), fill=colors[mode])
        draw.text((x + 28, 561), mode, fill="#142333")
    image.save(path)


def _draw_latency_chart(rows: list[dict], path: Path) -> None:
    largest = rows[-1]
    query_types = ("time_range", "object", "fts", "semantic", "hybrid")
    image = Image.new("RGB", (1200, 620), "white")
    draw = ImageDraw.Draw(image)
    draw.text((35, 20), f"Query latency at {largest['frames']:,} frames (ms)", fill="#142333")
    max_value = max(
        largest["modes"][mode]["queries"][kind][percentile]
        for mode in ("gated", "ungated")
        for kind in query_types
        for percentile in ("p50_ms", "p95_ms")
    )
    chart_bottom, chart_height = 500, 400
    draw.line((70, 90, 70, chart_bottom), fill="#263746", width=2)
    draw.line((70, chart_bottom, 1160, chart_bottom), fill="#263746", width=2)
    colors = {
        ("gated", "p50_ms"): "#337ab7",
        ("gated", "p95_ms"): "#73a9d8",
        ("ungated", "p50_ms"): "#e38c35",
        ("ungated", "p95_ms"): "#f0bd83",
    }
    for index, kind in enumerate(query_types):
        x = 110 + index * 205
        offset = 0
        for mode in ("gated", "ungated"):
            for percentile in ("p50_ms", "p95_ms"):
                value = largest["modes"][mode]["queries"][kind][percentile]
                bar_height = round(value / max_value * chart_height) if max_value else 0
                left = x + offset * 34
                draw.rectangle((left, chart_bottom - bar_height, left + 26, chart_bottom), fill=colors[(mode, percentile)])
                offset += 1
        draw.text((x, chart_bottom + 10), kind, fill="#142333")
    legend = [
        ("gated p50", colors[("gated", "p50_ms")]),
        ("gated p95", colors[("gated", "p95_ms")]),
        ("ungated p50", colors[("ungated", "p50_ms")]),
        ("ungated p95", colors[("ungated", "p95_ms")]),
    ]
    for index, (label, color) in enumerate(legend):
        x = 100 + index * 250
        draw.rectangle((x, 565, x + 18, 583), fill=color)
        draw.text((x + 25, 566), label, fill="#142333")
    image.save(path)


def _draw_context_chart(rows: list[dict], path: Path) -> None:
    context = rows[-1]["agent_context"]
    image = Image.new("RGB", (1000, 620), "white")
    draw = ImageDraw.Draw(image)
    draw.text((35, 20), f"Serialized agent evidence context at {rows[-1]['frames']:,} frames", fill="#142333")
    chart_bottom, chart_height = 500, 400
    max_value = max(item["utf8_bytes"] for item in context)
    draw.line((70, 90, 70, chart_bottom), fill="#263746", width=2)
    draw.line((70, chart_bottom, 950, chart_bottom), fill="#263746", width=2)
    for index, item in enumerate(context):
        x = 150 + index * 190
        bar_height = round(item["utf8_bytes"] / max_value * chart_height) if max_value else 0
        draw.rectangle((x, chart_bottom - bar_height, x + 90, chart_bottom), fill="#7552a8")
        draw.text((x, chart_bottom - bar_height - 20), str(item["utf8_bytes"]), fill="#142333")
        draw.text((x + 12, chart_bottom + 12), f"{item['records']} records", fill="#142333")
    image.save(path)


def run_scale_benchmark(
    output_path: str | Path | None = None,
    frame_counts: tuple[int, ...] = FRAME_COUNTS,
    repeats: int = 5,
) -> list[dict]:
    """Measure 10k/50k/200k gated and ungated indexes in temporary local databases."""
    if any(count <= 0 for count in frame_counts):
        raise ValueError("Frame counts must all be positive.")
    if repeats < 1:
        raise ValueError("Query repeats must be at least one.")
    output = (
        Path(output_path).resolve()
        if output_path
        else ROOT / "results" / "scale_bench.json"
    )
    rows = []
    with tempfile.TemporaryDirectory(prefix="corvus-scale-") as workdir:
        work_root = Path(workdir)
        for frame_count in frame_counts:
            database = _build_database(work_root / f"frames-{frame_count}.db", frame_count)
            db_size_bytes = database.path.stat().st_size
            modes = {}
            for mode in ("gated", "ungated"):
                vector_path = work_root / f"vectors-{frame_count}-{mode}.jsonl"
                vector_build = _write_vectors(
                    vector_path,
                    frame_count,
                    gated=(mode == "gated"),
                )
                store = VectorStore(vector_path)
                modes[mode] = {
                    "database_size_bytes": db_size_bytes,
                    "vector": vector_build,
                    "total_index_size_bytes": db_size_bytes + vector_build["size_bytes"],
                    "queries": _measure_queries(
                        database.connection,
                        store,
                        repeats,
                    ),
                }
                del store
                gc.collect()
            context = _measure_context(database.connection)
            database.close()
            rows.append(
                {
                    "frames": frame_count,
                    "vector_dimensions": VECTOR_DIMENSIONS,
                    "keyframe_rate": 0.1,
                    "machine": {
                        "platform": platform.platform(),
                        "cpu": platform.processor() or platform.machine(),
                        "logical_cpu_count": os.cpu_count(),
                        "python": platform.python_version(),
                    },
                    "modes": modes,
                    "agent_context": context,
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    columns = [
        "frames",
        "mode",
        "database_size_bytes",
        "vector_entries",
        "vector_size_bytes",
        "vector_build_time_seconds",
        "total_index_size_bytes",
        "query_type",
        "p50_ms",
        "p95_ms",
        "repeats",
    ]
    with output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            for mode, value in row["modes"].items():
                for query_type, latency in value["queries"].items():
                    writer.writerow(
                        {
                            "frames": row["frames"],
                            "mode": mode,
                            "database_size_bytes": value["database_size_bytes"],
                            "vector_entries": value["vector"]["entries"],
                            "vector_size_bytes": value["vector"]["size_bytes"],
                            "vector_build_time_seconds": value["vector"]["build_time_seconds"],
                            "total_index_size_bytes": value["total_index_size_bytes"],
                            "query_type": query_type,
                            **latency,
                        }
                    )
    _draw_size_chart(rows, output.with_name("scale_size.png"))
    _draw_latency_chart(rows, output.with_name("scale_latency.png"))
    _draw_context_chart(rows, output.with_name("scale_context.png"))
    return rows


def main() -> None:
    rows = run_scale_benchmark()
    print(
        "Machine: "
        f"{platform.platform()} | {platform.processor() or 'processor not reported'} | "
        f"{os.cpu_count()} logical CPU(s) | Python {platform.python_version()}"
    )
    for row in rows:
        print(f"{row['frames']:,} frames:")
        for mode, value in row["modes"].items():
            print(
                f"  {mode}: DB={value['database_size_bytes']:,} B, "
                f"vectors={value['vector']['entries']:,} "
                f"({value['vector']['size_bytes']:,} B), "
                f"total={value['total_index_size_bytes']:,} B"
            )
    print("Measurements: results/scale_bench.json; charts: scale_size/latency/context.png")


if __name__ == "__main__":
    main()
