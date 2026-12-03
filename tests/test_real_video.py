"""Offline tests for real-video ingestion behavior; generated clips are test fixtures only."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from app.real_video import ClipSpec, check_clip_manifest, ingest_clip, ingest_manifest
from sim.schema import FrameInput


def _write_test_video(path: Path) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        4.0,
        (64, 48),
    )
    assert writer.isOpened()
    try:
        for value in [32] * 4 + [220] * 4:
            writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    finally:
        writer.release()


def _clip_spec(file_name: str = "sample.avi") -> ClipSpec:
    return ClipSpec(
        name="sample_gate",
        file=file_name,
        source_site="Pexels",
        creator="Generated test fixture",
        url="https://www.pexels.com/videos/",
        license="Test-only; not product footage",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        attribution_text="Generated test fixture, CC BY 4.0.",
        wallclock_start=datetime(
            2026,
            3,
            1,
            23,
            58,
            tzinfo=timezone(timedelta(hours=5, minutes=30)),
        ),
        assumed_wallclock=True,
        one_line_ground_truth="Two static brightness segments for sampling tests.",
        groq_consent=False,
        zones=["test_zone"],
    )


def test_ingestion_samples_frames_maps_assumed_time_and_scores_scene_change(tmp_path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    _write_test_video(clips_dir / "sample.avi")

    result = ingest_clip(_clip_spec(), clips_dir, tmp_path / "processed", sample_rate=2)
    records = [
        FrameInput.model_validate_json(line)
        for line in result.frames_jsonl.read_text(encoding="utf-8").splitlines()
    ]

    assert result.frame_count == 4
    assert result.source_fps == 4
    assert [frame.ts for frame in records] == [
        datetime(2026, 3, 1, 23, 58, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        datetime(
            2026,
            3,
            1,
            23,
            58,
            0,
            500000,
            tzinfo=timezone(timedelta(hours=5, minutes=30)),
        ),
        datetime(2026, 3, 1, 23, 58, 1, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        datetime(
            2026,
            3,
            1,
            23,
            58,
            1,
            500000,
            tzinfo=timezone(timedelta(hours=5, minutes=30)),
        ),
    ]
    assert [frame.source for frame in records] == ["real"] * 4
    assert all(frame.assumed_wallclock for frame in records)
    assert all(frame.telemetry is not None for frame in records)
    assert all(frame.telemetry.provenance == "sim_telemetry" for frame in records)
    assert records[0].scene_change_score == 0
    assert records[1].scene_change_score == 0
    assert records[2].scene_change_score > 0.6
    assert records[3].scene_change_score == 0
    assert all((result.frames_jsonl.parent / frame.image).is_file() for frame in records)


def test_manifest_ingestion_uses_clip_subdirectory_and_rejects_empty_manifest(tmp_path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    _write_test_video(clips_dir / "sample.avi")
    manifest_path = tmp_path / "clips.yaml"
    manifest_path.write_text(
        yaml.safe_dump({"clips": [_clip_spec().model_dump()]}),
        encoding="utf-8",
    )

    results = ingest_manifest(manifest_path, sample_rate=1)
    assert results[0].frames_jsonl == tmp_path / "processed" / "sample_gate" / "frames.jsonl"

    empty_manifest = tmp_path / "empty.yaml"
    empty_manifest.write_text("clips: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No clips listed"):
        ingest_manifest(empty_manifest)


def test_clip_check_requires_metadata_video_and_configured_zones(tmp_path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    manifest_path = tmp_path / "clips.yaml"
    raw_clip = _clip_spec().model_dump(mode="json")
    raw_clip["license"] = " "
    manifest_path.write_text(yaml.safe_dump({"clips": [raw_clip]}), encoding="utf-8")

    failed = check_clip_manifest(manifest_path)[0]
    assert failed["file"] == "FAIL"
    assert failed["metadata"] == "FAIL"
    assert failed["zones"] == "FAIL"
    assert "license" in failed["result"]

    _write_test_video(clips_dir / "sample.avi")
    raw_clip["license"] = "Test-only; not product footage"
    raw_clip["license_url"] = ""
    manifest_path.write_text(yaml.safe_dump({"clips": [raw_clip]}), encoding="utf-8")
    incomplete_license = check_clip_manifest(manifest_path)[0]
    assert incomplete_license["metadata"] == "FAIL"
    assert "license_url" in incomplete_license["result"]
    raw_clip["license_url"] = "https://creativecommons.org/licenses/by/4.0/"
    zones_dir = tmp_path / "zones"
    zones_dir.mkdir()
    (zones_dir / "sample_gate.yaml").write_text(
        yaml.safe_dump(
            {
                "zones": [
                    {
                        "name": "test_zone",
                        "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
                        "sensitivity": 1,
                        "restricted_hours": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    manifest_path.write_text(yaml.safe_dump({"clips": [raw_clip]}), encoding="utf-8")
    assert check_clip_manifest(manifest_path)[0]["result"] == "PASS"


def test_ingestion_rejects_path_escape_invalid_rate_and_existing_output(tmp_path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()

    with pytest.raises(ValueError, match="inside"):
        ingest_clip(_clip_spec("../outside.avi"), clips_dir, tmp_path / "processed")
    with pytest.raises(ValueError, match="sample_rate"):
        ingest_clip(_clip_spec(), clips_dir, tmp_path / "processed", sample_rate=0)

    _write_test_video(clips_dir / "sample.avi")
    with pytest.raises(ValueError, match="cannot exceed source FPS"):
        ingest_clip(_clip_spec(), clips_dir, tmp_path / "processed", sample_rate=5)
    output_root = tmp_path / "processed"
    ingest_clip(_clip_spec(), clips_dir, output_root)
    with pytest.raises(FileExistsError, match="already exists"):
        ingest_clip(_clip_spec(), clips_dir, output_root)
