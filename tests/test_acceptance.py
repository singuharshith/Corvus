"""Acceptance reporting must label missing real-data prerequisites as blocked."""

import yaml

from app.acceptance import run_acceptance


def test_acceptance_report_blocks_when_user_clip_is_missing(tmp_path):
    manifest = tmp_path / "clips.yaml"
    manifest.write_text(yaml.safe_dump({"clips": []}), encoding="utf-8")

    report = run_acceptance(
        "not-yet-supplied",
        database_path=tmp_path / "missing.db",
        manifest_path=manifest,
    )

    assert report["status"] == "blocked"
    assert all(check["status"] == "blocked" for check in report["checks"])
    assert "commercial licensing" in report["notice"]
