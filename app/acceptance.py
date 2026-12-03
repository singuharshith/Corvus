"""Report Track B acceptance evidence without treating missing footage as a pass."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys

from app.real_video import load_manifest
from memory.db import FrameDatabase


ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _result(checks: list[dict], name: str, passed: bool, detail: str) -> None:
    checks.append(
        {
            "check": name,
            "status": "passed" if passed else "blocked",
            "detail": detail,
        }
    )


def run_acceptance(
    clip_name: str,
    database_path: str | Path = "data/corvus.db",
    manifest_path: str | Path = "data/real/clips.yaml",
) -> dict:
    from dotenv import load_dotenv

    load_dotenv()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", clip_name):
        raise ValueError("Clip name must contain only letters, digits, dot, underscore, or hyphen.")

    checks: list[dict] = []
    manifest_file = _resolve(str(manifest_path))
    clip_file_exists = False
    metadata_present = False
    try:
        manifest = load_manifest(manifest_file)
        clip = next((item for item in manifest.clips if item.name == clip_name), None)
        if clip is not None:
            clips_root = (manifest_file.parent / "clips").resolve()
            clip_path = (clips_root / clip.file).resolve()
            clip_file_exists = clip_path.is_relative_to(clips_root) and clip_path.is_file()
            metadata_present = bool(
                clip.source_site.strip()
                and clip.creator.strip()
                and clip.url.strip()
                and clip.license.strip()
                and clip.one_line_ground_truth.strip()
                and clip.assumed_wallclock
            )
    except (OSError, ValueError):
        clip = None

    _result(
        checks,
        "clip_and_manifest",
        bool(clip and clip_file_exists and metadata_present),
        (
            "Clip file and source-site/creator/URL/license/ground-truth fields are present; "
            "consent and commercial rights still require human verification."
            if clip and clip_file_exists and metadata_present
            else f"Add {clip_name} to {manifest_file} and provide the authorized clip file plus metadata."
        ),
    )
    groq_consent = bool(clip and clip.groq_consent)
    _result(
        checks,
        "groq_consent",
        groq_consent,
        "The manifest explicitly permits Groq processing."
        if groq_consent
        else "Strict-real VLM and Groq agent checks require groq_consent: true.",
    )

    sidecar = _resolve(f"data/real/processed/{clip_name}/frames.jsonl")
    frame_count = 0
    source_valid = False
    if sidecar.is_file():
        from sim.schema import FrameInput

        with sidecar.open("r", encoding="utf-8") as handle:
            records = [FrameInput.model_validate_json(line) for line in handle if line.strip()]
        frame_count = len(records)
        source_valid = frame_count > 0 and all(
            record.source == "real"
            and record.assumed_wallclock
            and record.telemetry is not None
            and record.telemetry.provenance == "sim_telemetry"
            for record in records
        )
    _result(
        checks,
        "real_video_ingestion",
        source_valid,
        f"{frame_count} frame records have real source, assumed clock, and sim_telemetry."
        if source_valid
        else "No validated real frames are available; ingest the consented clip first.",
    )

    state_path = _resolve("data/real/live/state.json")
    live_state: dict = {}
    if state_path.is_file():
        try:
            live_state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            live_state = {}
    strict_completed = (
        live_state.get("clip") == clip_name
        and live_state.get("strict_real") is True
        and live_state.get("status") == "completed"
    )
    _result(
        checks,
        "strict_real_replay",
        strict_completed,
        "A completed --strict-real replay is recorded."
        if strict_completed
        else f"Run python -m app.cli live --clip {clip_name} --strict-real after configuring real zones and Groq.",
    )

    db_path = _resolve(str(database_path))
    database = FrameDatabase(db_path) if db_path.is_file() else None
    real_frame_ids: set[str] = set()
    if database is not None:
        rows = database.connection.execute(
            "SELECT frame_id, provenance FROM frames WHERE frame_id LIKE ?",
            (f"{clip_name}:%",),
        ).fetchall()
        real_frame_ids = {
            row["frame_id"]
            for row in rows
            if row["provenance"] in {"real_detector", "real_vlm"}
        }
        vlm_count = sum(
            1 for row in rows if row["provenance"] == "real_vlm"
        )
        mock_count = sum(
            1 for row in rows if row["provenance"] not in {"real_detector", "real_vlm"}
        )
        _result(
            checks,
            "real_provenance_no_mock_frames",
            bool(rows) and mock_count == 0 and vlm_count > 0,
            f"{len(rows)} clip frames; {vlm_count} real_vlm; {mock_count} mock/other provenance.",
        )

        repeat_visit = database.connection.execute(
            """
            SELECT entity_id, COUNT(DISTINCT track_id) AS tracks, MAX(visit_number) AS visits
            FROM entity_observations
            WHERE frame_id LIKE ?
            GROUP BY entity_id
            HAVING tracks >= 2 AND visits >= 2
            LIMIT 1
            """,
            (f"{clip_name}:%",),
        ).fetchone()
        _result(
            checks,
            "reidentified_repeat_visit",
            repeat_visit is not None,
            (
                f"Entity {repeat_visit['entity_id']} has {repeat_visit['tracks']} tracks and "
                f"{repeat_visit['visits']} visits."
                if repeat_visit
                else "No entity has been observed in two distinct track IDs and two visits."
            ),
        )

        alert = database.connection.execute(
            """
            SELECT a.alert_id, a.frame_id, f.provenance AS frame_provenance,
                   a.provenance AS alert_provenance
            FROM alerts a JOIN frames f ON f.frame_id = a.frame_id
            WHERE a.alert_type = 'loitering' AND f.frame_id LIKE ?
              AND a.zone = 'main_gate'
              AND a.provenance IN ('real_detector', 'real_vlm')
              AND f.provenance IN ('real_detector', 'real_vlm')
            ORDER BY a.ts DESC LIMIT 1
            """,
            (f"{clip_name}:%",),
        ).fetchone()
        _result(
            checks,
            "real_restricted_zone_alert",
            alert is not None,
            (
                f"Loitering alert {alert['alert_id']} cites real frame {alert['frame_id']}."
                if alert
                else "No real-frame loitering alert is recorded for a restricted-zone person event."
            ),
        )
    else:
        vlm_count = 0
        _result(
            checks,
            "real_provenance_no_mock_frames",
            False,
            f"Database not found: {db_path}",
        )
        _result(
            checks,
            "reidentified_repeat_visit",
            False,
            "Database not found; no real visit history can be verified.",
        )
        _result(
            checks,
            "real_restricted_zone_alert",
            False,
            "Database not found; no real alert evidence can be verified.",
        )

    provider = os.getenv("CORVUS_LLM_PROVIDER", "mock").strip().lower()
    if not groq_consent:
        _result(
            checks,
            "groq_agent_citations",
            False,
            "Groq agent checks are skipped because this clip has no explicit Groq consent.",
        )
    elif provider != "groq" or not os.getenv("GROQ_API_KEY", "").strip():
        _result(
            checks,
            "groq_agent_citations",
            False,
            "Set CORVUS_LLM_PROVIDER=groq, GROQ_API_KEY, and CORVUS_GROQ_AGENT_MODEL to run the real-agent checks.",
        )
    elif database is None or not real_frame_ids:
        _result(
            checks,
            "groq_agent_citations",
            False,
            "Real clip evidence is not indexed; agent questions cannot yet be validated.",
        )
    else:
        from agent.graph import CorvusAgent
        from agent.tools import CorvusTools

        try:
            agent = CorvusAgent.from_environment(CorvusTools(database, clip_scope=clip_name))
            responses = [
                agent.ask("show all truck events"),
                agent.ask("what objects were in the video?"),
            ]
            valid = all(
                response.provenance == "real_llm"
                and response.tool_used is not None
                and response.citations
                and all(
                    citation.startswith(f"{clip_name}:") and citation in real_frame_ids
                    for citation in response.citations
                )
                for response in responses
            )
            _result(
                checks,
                "groq_agent_citations",
                valid,
                (
                    "Both real-track questions used evidence tools and cited indexed real frames."
                    if valid
                    else "At least one question did not return valid citations from this real clip."
                ),
            )
        except (RuntimeError, ValueError, OSError) as exc:
            _result(checks, "groq_agent_citations", False, f"Agent check failed: {exc}")

    if database is not None:
        database.close()
    return {
        "clip": clip_name,
        "checked_at": datetime.now().astimezone().isoformat(),
        "status": "passed" if all(item["status"] == "passed" for item in checks) else "blocked",
        "checks": checks,
        "notice": (
            "This report verifies recorded software-path evidence only. It does not establish "
            "detection accuracy, consent, privacy compliance, or commercial licensing."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.acceptance")
    parser.add_argument("--clip", required=True, help="real clip name to verify")
    parser.add_argument("--database", default="data/corvus.db")
    parser.add_argument("--manifest", default="data/real/clips.yaml")
    args = parser.parse_args()
    try:
        report = run_acceptance(args.clip, args.database, args.manifest)
    except (OSError, ValueError) as exc:
        print(f"Acceptance check could not run: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
