"""Corvus command-line interface.

Purpose: demonstrate frame indexing and object/time/text queries.
Inputs: CLI query options and generated sidecars.
Outputs: human-readable matching frame rows.
"""

import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import sys

from app.real_video import check_clip_manifest, ingest_manifest, load_manifest
from memory.db import FrameDatabase
from memory.queries import FrameQueryService

ROOT = Path(__file__).resolve().parents[1]


def build_demo_index(database_path: str = "data/corvus.db") -> FrameDatabase:
    target_path = Path(database_path)
    if not target_path.is_absolute():
        target_path = ROOT / target_path
    legacy_database = FrameDatabase(target_path)
    legacy_database.close()
    from app.track_a import run_track_a_eval

    report_stem = target_path.stem
    run_track_a_eval(
        database_path=target_path,
        json_path=ROOT / "results" / f"{report_stem}_eval.json",
        markdown_path=ROOT / "results" / f"{report_stem}_eval.md",
        ungated_vector_path=ROOT / "results" / f"{report_stem}_vectors_ungated.jsonl",
    )
    return FrameDatabase(target_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    subcommands = parser.add_subparsers(dest="command", required=True)
    query = subcommands.add_parser("query")
    query.add_argument("--object", dest="object_name")
    query.add_argument("--zone")
    query.add_argument("--text")
    query.add_argument("--start")
    query.add_argument("--end")
    query.add_argument("--scenario")
    query.add_argument("--limit", type=int, default=100)
    subcommands.add_parser("demo")
    track_a = subcommands.add_parser(
        "track-a-eval",
        help="rebuild and evaluate simulated Track A through the P4-P6 pipeline",
    )
    track_a.add_argument("--database", default="data/corvus.db")
    track_a.add_argument("--history", default="data/history.jsonl")
    track_a.add_argument("--json", dest="json_path", default="results/track_a_eval.json")
    track_a.add_argument("--markdown", default="results/track_a_eval.md")
    track_a.add_argument(
        "--ungated-vectors",
        default="results/track_a_vectors_ungated.jsonl",
    )
    track_a.add_argument("--seed", type=int, default=42)
    track_a_v3 = subcommands.add_parser(
        "track-a-eval-v3",
        help="rescore saved Track A runs with strict/tolerant event metrics",
    )
    track_a_v3.add_argument("--seed", type=int, default=42)
    track_a_v3.add_argument("--v1", default="results/track_a_eval.json")
    track_a_v3.add_argument("--v2", default="results/track_a_eval_v2.json")
    track_a_v3.add_argument("--json", default="results/track_a_eval_v3.json")
    track_a_v3.add_argument("--markdown", default="results/track_a_eval_v3.md")
    clips = subcommands.add_parser("clips")
    clips_subcommands = clips.add_subparsers(dest="clips_command", required=True)
    clips_check = clips_subcommands.add_parser("check")
    clips_check.add_argument("--manifest", default="data/real/clips.yaml")
    clips_fetch = clips_subcommands.add_parser("fetch")
    clips_fetch.add_argument("--query", required=True)
    clips_fetch.add_argument("--limit", type=int, default=2)
    clips_fetch.add_argument("--max-seconds", type=float, default=45)
    clips_fetch.add_argument("--max-height", type=int, default=720)
    clips_fetch.add_argument("--manifest", default="data/real/clips.yaml")
    clips_auto = clips_subcommands.add_parser(
        "autofetch",
        help="search official open-media APIs and stage reviewed stock clip candidates",
    )
    clips_auto.add_argument("--target", type=int, default=5)
    clips_auto.add_argument("--max-seconds", type=float, default=45)
    groq = subcommands.add_parser("groq")
    groq_subcommands = groq.add_subparsers(dest="groq_command", required=True)
    groq_subcommands.add_parser(
        "check",
        help="make one tiny Groq vision request to verify local API configuration",
    )
    ingest = subcommands.add_parser("ingest-real")
    ingest.add_argument("--manifest", default="data/real/clips.yaml")
    ingest.add_argument("--sample-rate", type=float, default=1.0, help="frames per second")
    detect = subcommands.add_parser("detect-real")
    detect.add_argument("--clip", required=True, help="clip name from data/real/clips.yaml")
    detect.add_argument("--sample-rate", type=float, default=1.0, help="ingest sampling rate")
    detect.add_argument("--score-threshold", type=float, default=0.35)
    detect.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    live = subcommands.add_parser("live")
    live.add_argument("--clip", required=True, help="ingested clip name")
    live.add_argument("--speed", type=float, default=4.0, help="replay speed multiplier")
    live.add_argument("--sample-rate", type=float, default=1.0, help="ingest sampling rate")
    live.add_argument("--score-threshold", type=float, default=0.35)
    live.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    live.add_argument("--manifest", default="data/real/clips.yaml")
    live.add_argument(
        "--strict-real",
        action="store_true",
        help="require the configured pretrained detector and tracker for real clips",
    )
    live.add_argument(
        "--resume",
        action="store_true",
        help="continue a strict-real clip from its interrupted checkpoint",
    )
    live.add_argument(
        "--vlm-mode",
        choices=("live", "cache-only", "off"),
        default="live",
        help="use Groq, cached captions only, or no VLM",
    )
    live.add_argument(
        "--vlm-call-cap",
        type=int,
        help="maximum Groq HTTP attempts in this run",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command in {"detect-real", "live", "groq"}:
        from dotenv import load_dotenv

        load_dotenv()
    if args.command == "demo":
        database_path = ROOT / "data" / "corvus.db"
        db = (
            FrameDatabase(database_path)
            if database_path.is_file() and database_path.stat().st_size
            else build_demo_index(str(database_path))
        )
        print(f"Indexed demo database: {db.path}")
        db.close()
        return
    if args.command == "track-a-eval":
        from app.track_a import run_track_a_eval

        report = run_track_a_eval(
            database_path=args.database,
            history_path=args.history,
            json_path=args.json_path,
            markdown_path=args.markdown,
            ungated_vector_path=args.ungated_vectors,
            seed=args.seed,
        )
        print(
            f"Track A rebuilt: {report['processed_frames']} frames, "
            f"{report['database']['entities']} entities, "
            f"{report['database']['visits']} visits, "
            f"{report['database']['alerts']} alerts, "
            f"{report['database']['episodes_written']} episodes."
        )
        print(f"Evaluation: {args.json_path} and {args.markdown}")
        for line in report["log_lines"]:
            print(line)
        return
    if args.command == "track-a-eval-v3":
        from eval.track_a_fairness import run_track_a_eval_v3

        report = run_track_a_eval_v3(
            seed=args.seed,
            v1_path=args.v1,
            v2_path=args.v2,
            json_path=args.json,
            markdown_path=args.markdown,
        )
        print(
            f"Track A v3: {report['ground_truth_must_fire_events']} must-fire events; "
            f"strict v2 recall="
            f"{report['scores']['v2']['strict']['metrics']['event_level_recall']:.1%}; "
            f"tolerant v2 recall="
            f"{report['scores']['v2']['tolerant']['metrics']['event_level_recall']:.1%}."
        )
        print(f"Evaluation: {args.json} and {args.markdown}")
        return
    if args.command == "clips":
        if args.clips_command == "autofetch":
            from app.autofetch import run_autofetch

            try:
                results = run_autofetch(args.target, args.max_seconds)
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"Automatic clip selection failed: {exc}", file=sys.stderr)
                raise SystemExit(2) from exc
            for result in results:
                print(
                    f"{result['name']} | scenario={result['coverage']} | "
                    f"contact={result['contact']} | zones={result['zones']}"
                )
            return
        if args.clips_command == "fetch":
            from app.pexels_fetch import fetch_candidates

            try:
                kept = fetch_candidates(
                    query=args.query,
                    limit=args.limit,
                    max_seconds=args.max_seconds,
                    max_height=args.max_height,
                    manifest_path=Path(args.manifest),
                )
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"Pexels clip fetch failed: {exc}", file=sys.stderr)
                raise SystemExit(2) from exc
            for item in kept:
                print(
                    f"{item['clip']} | {item['status']} | "
                    f"contact={item.get('contact') or '-'} | "
                    f"zones={item.get('zones') or '-'}"
                )
            if not kept:
                print("No eligible Pexels clips were kept.")
            return
        rows = check_clip_manifest(args.manifest)
        columns = ("clip", "file", "metadata", "zones", "result")
        widths = {
            column: max(
                len(column),
                *(len(row[column]) for row in rows),
            )
            for column in columns
        }
        print(" | ".join(column.upper().ljust(widths[column]) for column in columns))
        print("-+-".join("-" * widths[column] for column in columns))
        for row in rows:
            print(" | ".join(row[column].ljust(widths[column]) for column in columns))
        if any(row["result"] != "PASS" for row in rows):
            raise SystemExit(2)
        return
    if args.command == "groq":
        from perception.groq_vlm import GroqVLMCaptioner

        try:
            captioner = GroqVLMCaptioner.from_environment(
                image_root=ROOT,
                cache_dir=ROOT / "data" / "vlm_cache",
            )
            print(
                "VLM dry-run estimate: "
                f"{captioner.estimate_budget(2)}",
                file=sys.stderr,
            )
            result = captioner.check_connection()
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Groq vision check failed: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        print(
            f"Groq vision check passed: model={result['model']}, "
            f"API calls={result['api_calls']}, estimated tokens="
            f"{result['estimated_tokens']}, successful-call latency="
            f"{result['latency_ms']:.1f} ms, wait={result['wait_time_s']:.1f} s."
        )
        return
    if args.command == "ingest-real":
        try:
            results = ingest_manifest(args.manifest, sample_rate=args.sample_rate)
        except (OSError, ValueError) as exc:
            print(f"Real-video ingestion failed: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        for result in results:
            print(
                f"Ingested {result.frame_count} frames from {result.name} "
                f"({result.source_fps:.3f} source FPS, {result.sample_rate:g} sampled FPS): "
                f"{result.frames_jsonl}"
            )
        return
    if args.command == "detect-real":
        from perception.real_detector import ByteTrackTracker, YoloNanoDetector, detect_sidecar
        from perception.image_zones import load_image_zones

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.clip):
            print(
                "Clip name must contain only letters, digits, dot, underscore, or hyphen.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        sidecar = ROOT / "data" / "real" / "processed" / args.clip / "frames.jsonl"
        weights_cache = ROOT / "data" / "models" / "ultralytics"
        zones_path = ROOT / "data" / "real" / "zones" / f"{args.clip}.yaml"
        try:
            if not sidecar.is_file():
                raise FileNotFoundError(f"Real-frame sidecar does not exist: {sidecar}")
            tracker = ByteTrackTracker(sample_rate=args.sample_rate)
            zones = load_image_zones(str(zones_path)) if zones_path.is_file() else []
            detector = YoloNanoDetector(
                weights_cache=weights_cache,
                score_threshold=args.score_threshold,
                device=args.device,
                model_name=os.environ.get("CORVUS_DETECTOR_MODEL", "yolo26n.pt"),
            )
            output, frame_count = detect_sidecar(
                frames_jsonl=sidecar,
                detector=detector,
                tracker=tracker,
                zones=zones,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Real detection failed: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        if not zones:
            print(f"Warning: no image zones configured at {zones_path}; detections have no zone.")
        print(f"Detected and tracked {frame_count} real frames: {output}")
        return
    if args.command == "live":
        from app.live import LiveRunner
        from app.sim_live import SimulatedFramePipeline, simulated_image_zones
        from perception.groq_vlm import GroqVLMCaptioner
        from perception.image_zones import load_image_zones
        from perception.real_detector import ByteTrackTracker, YoloNanoDetector
        from sim.schema import FrameInput

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.clip):
            print("Clip name must contain only letters, digits, dot, underscore, or hyphen.", file=sys.stderr)
            raise SystemExit(2)
        clip_root = ROOT / "data" / "real" / "processed" / args.clip
        sidecar = clip_root / "frames.jsonl"
        zones_path = ROOT / "data" / "real" / "zones" / f"{args.clip}.yaml"
        provider = os.environ.get("CORVUS_VLM_PROVIDER", "mock").strip().lower()
        try:
            if args.resume and not args.strict_real:
                raise ValueError("--resume requires --strict-real.")
            if args.vlm_call_cap is not None and args.vlm_call_cap <= 0:
                raise ValueError("--vlm-call-cap must be greater than zero.")
            scenario_path = ROOT / "scenarios" / f"{args.clip}.yaml"
            if not sidecar.is_file() and scenario_path.is_file():
                if args.strict_real:
                    raise RuntimeError("--strict-real cannot replay simulated scenarios.")
                from sim.scenario_runner import run_scenario

                scenario_root = ROOT / "data" / "scenarios" / args.clip
                scenario_sidecar = scenario_root / "frames.jsonl"
                if not scenario_sidecar.is_file():
                    run_scenario(scenario_path, scenario_root)
                frames = [
                    FrameInput.model_validate_json(line)
                    for line in scenario_sidecar.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if not frames:
                    raise ValueError(f"Scenario sidecar is empty: {scenario_sidecar}")
                if args.vlm_mode == "cache-only":
                    raise ValueError("--vlm-mode cache-only requires an ingested real clip.")
                pipeline = SimulatedFramePipeline(frames)
                database = FrameDatabase(ROOT / "data" / "corvus.db")
                try:
                    state = LiveRunner(
                        clip_name=args.clip,
                        frames_jsonl=scenario_sidecar,
                        image_root=scenario_root,
                        zones=simulated_image_zones(),
                        database=database,
                        detector=pipeline,
                        tracker=ByteTrackTracker(sample_rate=args.sample_rate),
                        captioner=pipeline if args.vlm_mode == "live" else None,
                        state_dir=ROOT / "data" / "real" / "live",
                        speed=args.speed,
                        source_mode="simulated",
                    ).run()
                finally:
                    database.close()
                print(
                    f"Simulated live replay {state['status']}: "
                    f"{state['frames_processed']} frames, {state['keyframes']} keyframes, "
                    f"{state['alerts_fired']} alerts; provenance=sim_mock."
                )
                return

            manifest = load_manifest(args.manifest)
            clip_spec = next(
                (item for item in manifest.clips if item.name == args.clip),
                None,
            )
            if clip_spec is None:
                raise ValueError(f"Clip '{args.clip}' is not listed in {args.manifest}")
            if args.strict_real and (
                clip_spec.ground_truth_status != "CONFIRMED"
                or "DRAFT_NEEDS_USER_CONFIRMATION" in clip_spec.one_line_ground_truth
            ):
                raise RuntimeError(
                    "--strict-real refuses DRAFT_NEEDS_USER_CONFIRMATION ground truth."
                )
            if args.strict_real and clip_spec.zone_status != "CONFIRMED":
                raise RuntimeError(
                    "--strict-real refuses DRAFT_NEEDS_USER_CONFIRMATION zones."
                )
            if args.strict_real and not clip_spec.groq_consent:
                raise RuntimeError(
                    "--strict-real requires groq_consent: true for this clip."
                )
            if args.strict_real and args.vlm_mode == "live" and (
                os.environ.get("CORVUS_LLM_PROVIDER", "mock").strip().lower() != "groq"
                or not (
                    os.environ.get("GROQ_API_KEY", "").strip()
                    or os.environ.get("CORVUS_LLM_API_KEY", "").strip()
                )
            ):
                raise RuntimeError(
                    "--strict-real requires CORVUS_LLM_PROVIDER=groq and a Groq API key "
                    "(GROQ_API_KEY or CORVUS_LLM_API_KEY); mock LLMs are not permitted."
                )
            if not sidecar.is_file():
                raise FileNotFoundError(f"Real-frame sidecar does not exist: {sidecar}")
            if not zones_path.is_file():
                raise FileNotFoundError(
                    f"Image zones are required for live replay; create {zones_path} "
                    "with python -m app.zone_editor."
                )
            zones = load_image_zones(zones_path)
            if not zones:
                raise ValueError(f"No image zones are configured in {zones_path}")
            if args.vlm_mode == "off":
                captioner = None
                print(
                    "VLM mode=off; replay will use detector-only descriptions.",
                    file=sys.stderr,
                )
            elif args.vlm_mode == "cache-only":
                captioner = GroqVLMCaptioner.from_environment(
                    image_root=clip_root,
                    cache_dir=ROOT / "data" / "vlm_cache",
                    cache_only=True,
                )
                print("VLM mode=cache-only; API calls=0.", file=sys.stderr)
            elif not clip_spec.groq_consent:
                captioner = None
                print(
                    "Groq disabled: groq_consent is false for this clip; "
                    "replay will use local detector-only descriptions.",
                    file=sys.stderr,
                )
            elif provider == "groq":
                captioner = GroqVLMCaptioner.from_environment(
                    image_root=clip_root,
                    cache_dir=ROOT / "data" / "vlm_cache",
                )
                if args.vlm_call_cap is not None:
                    captioner.max_calls_per_run = args.vlm_call_cap
                print(
                    "VLM dry-run estimate: "
                    f"{captioner.estimate_budget(args.vlm_call_cap or captioner.max_calls_per_run)}",
                    file=sys.stderr,
                )
            elif provider == "mock" and not args.strict_real:
                captioner = None
                print(
                    "Warning: CORVUS_VLM_PROVIDER=mock; this replay will use detector-only "
                    "descriptions and will not produce real_vlm records.",
                    file=sys.stderr,
                )
            else:
                raise RuntimeError(
                    "Live replay requires CORVUS_VLM_PROVIDER=groq; strict-real never permits "
                    "a mock or detector-only captioner."
                )
            detector = YoloNanoDetector(
                weights_cache=ROOT / "data" / "models" / "ultralytics",
                score_threshold=args.score_threshold,
                device=args.device,
                model_name=os.environ.get("CORVUS_DETECTOR_MODEL", "yolo26n.pt"),
            )
            tracker = ByteTrackTracker(sample_rate=args.sample_rate)
            database = FrameDatabase(ROOT / "data" / "corvus.db")
            try:
                state = LiveRunner(
                    clip_name=args.clip,
                    frames_jsonl=sidecar,
                    image_root=clip_root,
                    zones=zones,
                    database=database,
                    detector=detector,
                    tracker=tracker,
                    captioner=captioner,
                    state_dir=ROOT / "data" / "real" / "live",
                    speed=args.speed,
                    strict_real=args.strict_real,
                    source_mode="real",
                    resume=args.resume,
                    vlm_mode=args.vlm_mode,
                ).run()
            finally:
                database.close()
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Live replay failed: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        answered = state.get("vlm_answered_results", 0)
        validity = (
            f"{state['vlm_valid_results']}/{answered} "
            f"({state['vlm_valid_results'] / answered:.0%})"
            if answered
            else "not measured"
        )
        print(
            f"Live replay {state['status']}: {state['frames_processed']} frames, "
            f"{state['entities_tracked']} tracks, {state['keyframes']} keyframes, "
            f"{state.get('vlm_captioned_frames', 0)} VLM-captioned frames, "
            f"{state.get('vlm_skipped_quota_frames', 0)} skipped for quota, "
            f"{state.get('api_calls_this_run', 0)} API attempts this run "
            f"({state['vlm_calls']} cumulative), "
            f"{state['vlm_cache_hits']} cache hits, JSON validity={validity}, "
            f"{state['vlm_rate_limited_invocations']} rate-limited invocations, "
            f"{state['alerts_fired']} alerts, median successful-call latency="
            f"{state['median_latency_ms']} ms, wait={state['vlm_wait_time_s']:.1f} s."
        )
        return

    db = build_demo_index()
    service = FrameQueryService(db)
    start = datetime.fromisoformat(args.start) if args.start else None
    end = datetime.fromisoformat(args.end) if args.end else None
    rows = service.query(
        object=args.object_name,
        zone=args.zone,
        start=start,
        end=end,
        free_text=args.text,
        limit=args.limit,
        scenario=args.scenario,
    )
    for row in rows:
        print(f"{row.frame_id} | {row.ts} | {row.zone} | {row.caption}")
    print(f"{len(rows)} frame(s)")
    db.close()


if __name__ == "__main__":
    main()
