"""Replay real clips through the local detector, image zones, and configured VLM."""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from typing import Literal, Protocol

import cv2
import numpy as np

from memory.db import FrameDatabase
from memory.entities import EntityTracker
from memory.keyframe import KeyframeGate
from perception.detection import FrameDetections, TrackedDetection
from perception.groq_vlm import GroqVLMCaptioner, VLMResult
from perception.image_zones import ImageZone, ZoneDwellTracker, annotate_zones
from perception.real_detector import ByteTrackTracker, FrameDetector, YoloNanoDetector
from perception.schema import DetectedObject, SceneGraph
from reasoning.dedupe import AlertDeduper
from reasoning.rules import AlertCandidate, RulesEngine
from sim.schema import FrameInput


class LiveCaptioner(Protocol):
    def describe_real(
        self,
        frame: FrameInput,
        detections: list[TrackedDetection],
    ) -> VLMResult: ...


class LiveRunner:
    """Run a real clip in timestamp order and persist evidence plus live status."""

    def __init__(
        self,
        clip_name: str,
        frames_jsonl: str | Path,
        image_root: str | Path,
        zones: list[ImageZone],
        database: FrameDatabase,
        detector: FrameDetector,
        tracker: ByteTrackTracker,
        captioner: LiveCaptioner | None,
        state_dir: str | Path,
        speed: float = 4.0,
        strict_real: bool = False,
        source_mode: Literal["real", "simulated"] = "real",
        resume: bool = False,
        vlm_mode: Literal["live", "cache-only", "off"] = "live",
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", clip_name):
            raise ValueError("Clip name must contain only letters, digits, dot, underscore, or hyphen.")
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Replay speed must be a finite number greater than zero.")
        if not zones:
            raise ValueError("Live replay requires at least one configured image-space zone.")
        if vlm_mode not in {"live", "cache-only", "off"}:
            raise ValueError(f"Unsupported VLM mode: {vlm_mode}")
        if strict_real:
            if source_mode != "real":
                raise RuntimeError("--strict-real accepts real clip frames only.")
            if (
                not isinstance(detector, YoloNanoDetector)
                or not detector.is_pretrained
            ):
                raise RuntimeError(
                    "--strict-real requires the configured pretrained YOLO nano detector."
                )
            if not isinstance(tracker, ByteTrackTracker):
                raise RuntimeError("--strict-real requires ByteTrack tracking.")
            if vlm_mode in {"live", "cache-only"} and not isinstance(
                captioner, GroqVLMCaptioner
            ):
                raise RuntimeError("--strict-real requires the configured Groq VLM.")
            if vlm_mode == "cache-only" and not captioner.cache_only:
                raise RuntimeError("Cache-only mode requires a cache-only VLM captioner.")
            if vlm_mode == "off" and captioner is not None:
                raise RuntimeError("VLM off mode must not configure a captioner.")
        if resume and source_mode != "real":
            raise RuntimeError("--resume accepts real clip frames only.")

        self.clip_name = clip_name
        self.frames_jsonl = Path(frames_jsonl).resolve()
        self.image_root = Path(image_root).resolve()
        self.zones = zones
        self.zone_by_name = {zone.name: zone for zone in zones}
        self.database = database
        self.detector = detector
        self.tracker = tracker
        self.captioner = captioner
        self.state_dir = Path(state_dir).resolve()
        self.speed = speed
        self.strict_real = strict_real
        self.source_mode = source_mode
        self.resume = resume
        self.vlm_mode = vlm_mode
        self.keyframe_gate = KeyframeGate(tau=0.25, max_gap_s=60)
        self.dwell_tracker = ZoneDwellTracker()
        self.entity_tracker = EntityTracker()
        self.rules = RulesEngine()
        self.alert_deduper = AlertDeduper(cooldown_s=300)
        self.seen_tracks: set[int] = set()
        self.reported_dwell_minute: dict[int, int] = {}
        self.first_frame_ts: datetime | None = None
        self.attributes_by_track: dict[int, tuple[dict[str, str], str, float]] = {}
        self.latencies_ms: list[float] = []
        self.prior_vlm_wait_time_s = 0.0
        self.prior_vlm_estimated_tokens = 0
        self.vlm_only_resume = False
        self.vlm_completion_records: list[dict] = []
        self.state: dict = {
            "status": "starting",
            "clip": clip_name,
            "source": source_mode,
            "strict_real": strict_real,
            "frames_processed": 0,
            "keyframes": 0,
            "vlm_calls": 0,
            "api_calls_this_run": 0,
            "vlm_invocations": 0,
            "vlm_cache_hits": 0,
            "vlm_failures": 0,
            "vlm_valid_results": 0,
            "vlm_answered_results": 0,
            "vlm_rate_limited_invocations": 0,
            "vlm_captioned_frames": 0,
            "vlm_skipped_quota_frames": 0,
            "vlm_mode": vlm_mode,
            "median_latency_ms": None,
            "vlm_wait_time_s": 0.0,
            "entities_tracked": 0,
            "alerts_fired": 0,
            "provenance_mix": {
                "real_detector": 0,
                "real_vlm": 0,
                "sim_mock": 0,
                "sim_telemetry": 0,
            },
            "assumed_wallclock": False,
            "recent_events": [],
            "recent_alerts": [],
            "latest_frame_id": None,
            "latest_scene_graph": None,
            "error": None,
        }

    def _frame_image_path(self, frame: FrameInput) -> Path:
        path = (self.image_root / frame.image).resolve()
        try:
            path.relative_to(self.image_root)
        except ValueError as exc:
            raise ValueError(f"Frame image path must stay inside {self.image_root}: {frame.image}") from exc
        return path

    def _embedding(self, image: np.ndarray) -> list[float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        histogram = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
        norm = float(np.linalg.norm(histogram))
        if norm:
            histogram /= norm
        return histogram.astype(np.float32).tolist()

    def _scene_tuple(self, detections: list[TrackedDetection]) -> str:
        values = sorted(f"{item.cls}:{item.zone or 'unknown'}" for item in detections)
        return "|".join(values) if values else "empty"

    def _detector_graph(
        self,
        frame: FrameInput,
        detections: list[TrackedDetection],
    ) -> SceneGraph:
        objects = []
        labels = []
        for item in detections:
            attributes, action, confidence = self.attributes_by_track.get(
                item.track_id,
                ({}, "unknown", item.confidence),
            )
            objects.append(
                DetectedObject(
                    local_id=f"track-{item.track_id}",
                    cls=item.cls,
                    attributes=attributes,
                    action=action,
                    confidence=min(item.confidence, confidence),
                    bbox=item.bbox,
                    zone=item.zone,
                )
            )
            descriptor = " ".join(
                value for value in (attributes.get("color"), attributes.get("make"), item.cls)
                if value and value != "unknown"
            )
            labels.append(f"{descriptor} at {item.zone or 'unknown'}")
        caption = (
            "Detected " + "; ".join(labels) + "."
            if labels
            else "No supported object detections."
        )
        return SceneGraph(
            frame_id=frame.frame_id,
            ts=frame.ts,
            objects=objects,
            ambient={"light": "unknown"},
            visible_text=[],
            caption=caption,
            source="real_detector" if self.source_mode == "real" else "sim_mock",
            latency_ms=0,
        )

    def _restricted_hours(self, zone_name: str) -> list[str]:
        zone = self.zone_by_name.get(zone_name)
        return zone.restricted_hours if zone else []

    def _evaluate_rules(
        self,
        detection: TrackedDetection,
        action: str,
        ts: datetime,
    ) -> list[AlertCandidate]:
        configured_zone = self.zone_by_name.get(detection.zone or "")
        if configured_zone is None or configured_zone.sensitivity == 0:
            return []
        return self.rules.evaluate(
            person_cls=detection.cls,
            zone=detection.zone or "unknown",
            action=action,
            dwell_s=detection.dwell_s or 0,
            ts=ts,
            battery=None,
            restricted_hours=self._restricted_hours(detection.zone or "unknown"),
        )

    def _update_track_attributes(self, graph: SceneGraph) -> None:
        for item in graph.objects:
            match = re.fullmatch(r"track-(\d+)", item.local_id)
            if match:
                self.attributes_by_track[int(match.group(1))] = (
                    item.attributes,
                    item.action,
                    item.confidence,
                )

    def _describe_new_track_crop(
        self,
        frame: FrameInput,
        image: np.ndarray,
        detection: TrackedDetection,
    ) -> VLMResult | None:
        if self.captioner is None:
            return None
        height, width = image.shape[:2]
        x1, y1, x2, y2 = (int(round(value)) for value in detection.bbox)
        pad_x, pad_y = max(4, (x2 - x1) // 5), max(4, (y2 - y1) // 5)
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        self.state_dir.mkdir(parents=True, exist_ok=True)
        local_frame_id = frame.frame_id.rsplit(":", 1)[-1]
        crop_path = self.state_dir / f".{self.clip_name}-{local_frame_id}-{detection.track_id}.jpg"
        try:
            if not cv2.imwrite(os.fspath(crop_path), crop):
                raise OSError(f"Could not write temporary track crop: {crop_path}")
            crop_frame = frame.model_copy(update={"image": str(crop_path)})
            return self.captioner.describe_real(crop_frame, [detection])
        finally:
            crop_path.unlink(missing_ok=True)

    def _draw_preview(
        self,
        image: np.ndarray,
        detections: list[TrackedDetection],
        frame: FrameInput,
    ) -> Path:
        preview = image.copy()
        height, width = preview.shape[:2]
        for zone in self.zones:
            points = np.asarray(
                [(round(x * width), round(y * height)) for x, y in zone.polygon],
                dtype=np.int32,
            )
            cv2.polylines(preview, [points], True, (70, 190, 245), 2)
            cv2.putText(
                preview,
                zone.name,
                tuple(points[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (70, 190, 245),
                2,
            )
        for item in detections:
            x1, y1, x2, y2 = (int(round(value)) for value in item.bbox)
            cv2.rectangle(preview, (x1, y1), (x2, y2), (70, 220, 150), 2)
            label = f"{item.cls} #{item.track_id} | {item.zone or 'unknown'}"
            cv2.putText(
                preview,
                label,
                (x1, max(18, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (70, 220, 150),
                2,
            )
        if self.source_mode == "simulated" and frame.telemetry is not None:
            drone_x = round(frame.telemetry.x / 100 * width)
            drone_y = round((1 - frame.telemetry.y / 75) * height)
            cv2.circle(preview, (drone_x, drone_y), 7, (65, 225, 193), -1)
            cv2.putText(
                preview,
                "DRONE | sim_telemetry",
                (min(width - 180, drone_x + 10), max(18, drone_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (65, 225, 193),
                1,
            )
        preview_path = self.state_dir / "preview.jpg"
        if not cv2.imwrite(os.fspath(preview_path), preview):
            raise OSError(f"Could not write live preview image: {preview_path}")
        return preview_path

    def _restore_checkpoint(
        self,
        frames: list[FrameInput],
        detections_path: Path,
    ) -> int:
        state_path = self.state_dir / "state.json"
        if not state_path.is_file():
            raise FileNotFoundError(f"Cannot resume without checkpoint state: {state_path}")
        checkpoint = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            checkpoint.get("status") == "completed"
            and checkpoint.get("vlm_mode") == "cache-only"
            and self.vlm_mode == "live"
        ):
            return self._restore_completed_cache_checkpoint(
                frames,
                detections_path,
                checkpoint,
            )
        if checkpoint.get("status") != "interrupted":
            raise ValueError("Resume requires an interrupted live checkpoint.")
        if (
            checkpoint.get("clip") != self.clip_name
            or checkpoint.get("source") != self.source_mode
            or checkpoint.get("strict_real") is not self.strict_real
        ):
            raise ValueError("The saved checkpoint does not match this real clip replay.")

        processed = checkpoint.get("frames_processed")
        if not isinstance(processed, int) or processed <= 0 or processed >= len(frames):
            raise ValueError("The saved checkpoint does not identify a resumable frame boundary.")
        expected_last_id = f"{self.clip_name}:{frames[processed - 1].frame_id}"
        if checkpoint.get("latest_frame_id") != expected_last_id:
            raise ValueError("The checkpoint's latest frame does not match the frame sidecar.")
        if checkpoint.get("entities_tracked") != 0 or checkpoint.get("alerts_fired") != 0:
            raise ValueError(
                "Resume currently requires a checkpoint with no active tracks or alerts."
            )
        if not detections_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume without prior live detections: {detections_path}"
            )
        prior_records = [
            json.loads(line)
            for line in detections_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        expected_ids = [
            f"{self.clip_name}:{frame.frame_id}" for frame in frames[:processed]
        ]
        if [record.get("frame_id") for record in prior_records] != expected_ids:
            raise ValueError("Saved live detections do not match the checkpoint frame boundary.")
        if any(record.get("detections") for record in prior_records):
            raise ValueError("Resume currently requires a checkpoint with no tracked detections.")

        keyframe = self.database.connection.execute(
            """
            SELECT frame_id
            FROM frames
            WHERE substr(frame_id, 1, ?) = ? AND is_keyframe = 1
            ORDER BY ts DESC
            LIMIT 1
            """,
            (len(self.clip_name) + 1, f"{self.clip_name}:"),
        ).fetchone()
        if keyframe is None:
            raise ValueError("Cannot resume because the checkpoint has no indexed keyframe.")
        keyframe_id = keyframe["frame_id"]
        keyframe_prefix = f"{self.clip_name}:"
        keyframe_frame_id = keyframe_id.removeprefix(keyframe_prefix)
        keyframe_frame = next(
            (frame for frame in frames[:processed] if frame.frame_id == keyframe_frame_id),
            None,
        )
        if keyframe_frame is None:
            raise ValueError("The saved keyframe is outside the processed checkpoint.")
        keyframe_image = cv2.imread(os.fspath(self._frame_image_path(keyframe_frame)))
        if keyframe_image is None:
            raise FileNotFoundError("Cannot read the saved keyframe needed to restore gating.")
        self.keyframe_gate.last_tuple = "empty"
        self.keyframe_gate.last_embedding = self._embedding(keyframe_image)
        self.keyframe_gate.last_ts = keyframe_frame.ts
        self.keyframe_gate.last_keyframe_id = keyframe_id

        latency_samples = checkpoint.get("successful_call_latencies_ms")
        if not isinstance(latency_samples, list):
            if checkpoint.get("vlm_valid_results") == 1 and checkpoint.get(
                "median_latency_ms"
            ) is not None:
                latency_samples = [checkpoint["median_latency_ms"]]
            elif checkpoint.get("vlm_valid_results", 0):
                raise ValueError(
                    "Cannot resume accurately: successful-call latency samples are unavailable."
                )
            else:
                latency_samples = []
        self.latencies_ms = [float(value) for value in latency_samples]
        self.prior_vlm_wait_time_s = float(checkpoint.get("vlm_wait_time_s", 0.0))
        self.prior_vlm_estimated_tokens = int(checkpoint.get("vlm_estimated_tokens", 0))

        self.state = checkpoint
        self.state.setdefault("vlm_captioned_frames", 0)
        self.state.setdefault("vlm_skipped_quota_frames", 0)
        self.state.setdefault(
            "vlm_answered_results",
            self.state.get("vlm_valid_results", 0),
        )
        self.state.setdefault("vlm_rate_limited_invocations", 0)
        self.state.setdefault("provenance_mix", {})
        self.state["vlm_mode"] = self.vlm_mode
        self.state["status"] = "running"
        self.state["error"] = None
        self.state["vlm_captioned_frames"] = self.database.connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM frames
            WHERE substr(frame_id, 1, ?) = ? AND provenance = 'real_vlm'
            """,
            (len(self.clip_name) + 1, f"{self.clip_name}:"),
        ).fetchone()["count"]
        self.state["vlm_skipped_quota_frames"] = 0
        self.state["api_calls_this_run"] = 0
        if self.vlm_mode == "cache-only":
            for record in prior_records:
                indexed = self.database.get_frame(record["frame_id"])
                if indexed is None:
                    raise ValueError(f"Checkpoint frame is missing from SQLite: {record['frame_id']}")
                if indexed["provenance"] == "real_vlm":
                    record["vlm_status"] = "answered"
                else:
                    record["vlm_status"] = "vlm_skipped_quota"
                    record["vlm_skipped_quota"] = True
                    self.state["vlm_skipped_quota_frames"] += 1
                if "rate_limit_exceeded" in (record.get("vlm_error") or ""):
                    self.state["vlm_rate_limited_invocations"] = max(
                        self.state["vlm_rate_limited_invocations"],
                        1,
                    )
            temporary_path = detections_path.with_suffix(".jsonl.tmp")
            temporary_path.write_text(
                "".join(
                    json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n"
                    for record in prior_records
                ),
                encoding="utf-8",
            )
            temporary_path.replace(detections_path)
        return processed

    def _restore_completed_cache_checkpoint(
        self,
        frames: list[FrameInput],
        detections_path: Path,
        checkpoint: dict,
    ) -> int:
        if (
            checkpoint.get("clip") != self.clip_name
            or checkpoint.get("source") != self.source_mode
            or checkpoint.get("strict_real") is not self.strict_real
        ):
            raise ValueError("The completed checkpoint does not match this real clip replay.")
        if checkpoint.get("frames_processed") != len(frames):
            raise ValueError("The completed checkpoint does not cover the current frame sidecar.")
        if checkpoint.get("entities_tracked") != 0 or checkpoint.get("alerts_fired") != 0:
            raise ValueError("VLM-only resume currently requires no tracks or alerts.")
        if not detections_path.is_file():
            raise FileNotFoundError(f"Cannot resume without live detections: {detections_path}")
        records = [
            json.loads(line)
            for line in detections_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        expected_ids = [f"{self.clip_name}:{frame.frame_id}" for frame in frames]
        if [record.get("frame_id") for record in records] != expected_ids:
            raise ValueError("Completed live detections do not match the frame sidecar.")
        if any(record.get("detections") for record in records):
            raise ValueError("VLM-only resume currently requires no tracked detections.")

        latency_samples = checkpoint.get("successful_call_latencies_ms")
        if not isinstance(latency_samples, list):
            if checkpoint.get("vlm_valid_results") == 1 and checkpoint.get(
                "median_latency_ms"
            ) is not None:
                latency_samples = [checkpoint["median_latency_ms"]]
            elif checkpoint.get("vlm_valid_results", 0):
                raise ValueError(
                    "Cannot resume accurately: successful-call latency samples are unavailable."
                )
            else:
                latency_samples = []
        self.latencies_ms = [float(value) for value in latency_samples]
        self.prior_vlm_wait_time_s = float(checkpoint.get("vlm_wait_time_s", 0.0))
        self.prior_vlm_estimated_tokens = int(checkpoint.get("vlm_estimated_tokens", 0))
        self.state = checkpoint
        self.state["vlm_mode"] = "live"
        self.state["status"] = "running"
        self.state["error"] = None
        self.state["api_calls_this_run"] = 0
        self.state.setdefault("vlm_answered_results", self.state.get("vlm_valid_results", 0))
        self.state.setdefault("vlm_rate_limited_invocations", 0)
        self.state.setdefault("vlm_captioned_frames", 0)
        self.state.setdefault("vlm_skipped_quota_frames", 0)
        self.vlm_completion_records = records
        self.vlm_only_resume = True
        return len(frames)

    def _write_live_records(self, detections_path: Path) -> None:
        temporary_path = detections_path.with_suffix(".jsonl.tmp")
        temporary_path.write_text(
            "".join(
                json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n"
                for record in self.vlm_completion_records
            ),
            encoding="utf-8",
        )
        temporary_path.replace(detections_path)

    def _run_vlm_completion(
        self,
        frames: list[FrameInput],
        detections_path: Path,
    ) -> dict:
        if self.captioner is None:
            raise RuntimeError("Live VLM resume requires a configured captioner.")
        quota_blocked = False
        for index, frame in enumerate(frames):
            record = self.vlm_completion_records[index]
            indexed = self.database.get_frame(record["frame_id"])
            if indexed is None:
                raise ValueError(f"Checkpoint frame is missing from SQLite: {record['frame_id']}")
            if not indexed["is_keyframe"]:
                record["vlm_status"] = "not_requested"
                record.pop("vlm_skipped_quota", None)
                continue
            if record.get("vlm_status") != "vlm_skipped_quota":
                continue

            frame = frame.model_copy(
                update={"frame_id": f"{self.clip_name}:{frame.frame_id}"}
            )
            result = self.captioner.describe_real(frame, [])
            self.state["vlm_invocations"] += 1
            self.state["vlm_calls"] += result.api_calls
            self.state["api_calls_this_run"] += result.api_calls
            self.state["vlm_cache_hits"] += int(result.cache_hit)
            self.state["vlm_failures"] += int(result.vlm_failed and not result.skipped_quota)
            self.state["vlm_valid_results"] += int(not result.vlm_failed)
            self.state["vlm_answered_results"] += int(
                not result.rate_limited and not result.skipped_quota
            )
            self.state["vlm_rate_limited_invocations"] += int(result.rate_limited)
            self.state["vlm_wait_time_s"] += result.wait_time_s
            if result.api_calls and result.latency_ms > 0:
                self.latencies_ms.append(result.latency_ms)

            if result.vlm_failed:
                record["vlm_failed"] = True
                record["vlm_error"] = result.failure_reason
                record["vlm_status"] = (
                    "vlm_skipped_quota" if result.rate_limited else "failed"
                )
                if result.rate_limited:
                    quota_blocked = True
            else:
                graph = result.graph.model_copy(
                    update={"frame_id": frame.frame_id, "ts": frame.ts}
                )
                self.database.index_frame(
                    frame,
                    graph,
                    zone=indexed["zone"] or "unknown",
                    zone_confidence=indexed["zone_confidence"] or 0.0,
                    keyframe=bool(indexed["is_keyframe"]),
                    key_ref=indexed["key_ref"],
                    provenance="real_vlm",
                )
                record["vlm_failed"] = False
                record["vlm_error"] = None
                record["vlm_status"] = "answered"
                record["vlm_latency_ms"] = result.latency_ms
                record["vlm_cache_hit"] = result.cache_hit
                record.pop("vlm_skipped_quota", None)
                mix = self.state["provenance_mix"]
                mix["real_detector"] = max(0, mix.get("real_detector", 0) - 1)
                mix["real_vlm"] = mix.get("real_vlm", 0) + 1

            self.state["vlm_captioned_frames"] = self.database.connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM frames
                WHERE substr(frame_id, 1, ?) = ? AND provenance = 'real_vlm'
                """,
                (len(self.clip_name) + 1, f"{self.clip_name}:"),
            ).fetchone()["count"]
            self.state["vlm_skipped_quota_frames"] = sum(
                item.get("vlm_status") == "vlm_skipped_quota"
                for item in self.vlm_completion_records
            )
            self._write_live_records(detections_path)
            self._write_state()
            if quota_blocked:
                break

        self.state["status"] = "interrupted" if quota_blocked else "completed"
        self._write_live_records(detections_path)
        self._write_state()
        return self.state

    def _write_state(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(self.captioner, GroqVLMCaptioner):
            self.state["vlm_estimated_tokens"] = (
                self.prior_vlm_estimated_tokens + self.captioner.estimated_tokens_used
            )
            self.state["vlm_wait_time_s"] = round(
                self.prior_vlm_wait_time_s + self.captioner.wait_time_s_total, 2
            )
        self.state["median_latency_ms"] = (
            round(statistics.median(self.latencies_ms), 2) if self.latencies_ms else None
        )
        self.state["successful_call_latencies_ms"] = self.latencies_ms
        frames = self.state["frames_processed"]
        self.state["keyframes_kept_percent"] = (
            round(100 * self.state["keyframes"] / frames, 2) if frames else 0
        )
        temporary_path = self.state_dir / "state.json.tmp"
        temporary_path.write_text(
            json.dumps(self.state, ensure_ascii=True, separators=(",", ":")),
            encoding="utf-8",
        )
        temporary_path.replace(self.state_dir / "state.json")

    def run(self) -> dict:
        if not self.frames_jsonl.is_file():
            raise FileNotFoundError(f"Frame sidecar does not exist: {self.frames_jsonl}")
        with self.frames_jsonl.open("r", encoding="utf-8") as source:
            frames = [
                FrameInput.model_validate_json(line)
                for line in source
                if line.strip()
            ]
        if not frames:
            raise ValueError(f"Frame sidecar is empty: {self.frames_jsonl}")
        detections_path = self.image_root / "live_detections.jsonl"
        resume_count = (
            self._restore_checkpoint(frames, detections_path) if self.resume else 0
        )
        self.state["vlm_mode"] = self.vlm_mode
        self.state["status"] = "running"
        self._write_state()
        if self.vlm_only_resume:
            return self._run_vlm_completion(frames, detections_path)
        start_monotonic = time.monotonic()
        previous_ts = frames[resume_count - 1].ts if resume_count else None
        if self.first_frame_ts is None:
            self.first_frame_ts = frames[0].ts
        next_due = start_monotonic
        try:
            with detections_path.open(
                "a" if resume_count else "w",
                encoding="utf-8",
                newline="\n",
            ) as output:
                for line_number, frame in enumerate(frames, start=1):
                    if frame.source != self.source_mode:
                        raise ValueError(
                            f"{self.frames_jsonl}:{line_number} is not marked "
                            f"source={self.source_mode}"
                        )
                    if self.strict_real and not frame.assumed_wallclock:
                        raise ValueError(
                            f"{self.frames_jsonl}:{line_number} must label its timestamp "
                            "assumed_wallclock=true"
                        )
                    if self.strict_real and (
                        frame.telemetry is None
                        or frame.telemetry.provenance != "sim_telemetry"
                    ):
                        raise ValueError(
                            f"{self.frames_jsonl}:{line_number} must include explicitly "
                            "simulated telemetry"
                        )
                    if line_number <= resume_count:
                        continue
                    self.state["assumed_wallclock"] = (
                        self.state["assumed_wallclock"] or frame.assumed_wallclock
                    )
                    if previous_ts is not None:
                        interval = max(0, (frame.ts - previous_ts).total_seconds()) / self.speed
                        next_due += interval
                        delay = next_due - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                    previous_ts = frame.ts

                    frame.frame_id = f"{self.clip_name}:{frame.frame_id}"
                    image_path = self._frame_image_path(frame)
                    image = cv2.imread(os.fspath(image_path))
                    if image is None:
                        raise FileNotFoundError(f"Could not read real frame image: {image_path}")
                    height, width = image.shape[:2]
                    tracked = self.tracker.update(self.detector.detect(image))
                    tracked = annotate_zones(
                        tracked,
                        width,
                        height,
                        frame.ts,
                        self.zones,
                        self.dwell_tracker,
                    )

                    pre_alert = any(
                        self.alert_deduper.would_accept(
                            candidate.alert_type,
                            candidate.zone,
                            frame.ts,
                        )
                        for item in tracked
                        for candidate in self._evaluate_rules(item, "unknown", frame.ts)
                    )
                    is_keyframe = self.keyframe_gate.accept(
                        self._scene_tuple(tracked),
                        self._embedding(image),
                        frame.ts,
                        alert_trigger=pre_alert,
                        frame_id=frame.frame_id,
                    )
                    key_ref = frame.frame_id if is_keyframe else self.keyframe_gate.last_keyframe_id
                    vlm_failed = False
                    vlm_error = None
                    vlm_latency_ms = 0.0
                    vlm_cache_hit = False
                    vlm_skipped_quota = False
                    graph: SceneGraph
                    results: list[VLMResult] = []

                    if self.captioner is not None and is_keyframe:
                        results.append(self.captioner.describe_real(frame, tracked))
                    elif self.captioner is not None and not self.strict_real:
                        new_detections = [
                            item for item in tracked if item.track_id not in self.seen_tracks
                        ]
                        results.extend(
                            result
                            for item in new_detections
                            if (result := self._describe_new_track_crop(frame, image, item))
                            is not None
                        )

                    if results:
                        vlm_failed = any(result.vlm_failed for result in results)
                        vlm_error = next(
                            (
                                result.failure_reason
                                for result in results
                                if result.failure_reason
                            ),
                            None,
                        )
                        vlm_latency_ms = sum(result.latency_ms for result in results)
                        vlm_cache_hit = any(result.cache_hit for result in results)
                        self.state["vlm_invocations"] += len(results)
                        self.state["vlm_calls"] += sum(result.api_calls for result in results)
                        self.state["api_calls_this_run"] += sum(
                            result.api_calls for result in results
                        )
                        self.state["vlm_cache_hits"] += sum(result.cache_hit for result in results)
                        self.state["vlm_failures"] += sum(
                            result.vlm_failed and not result.skipped_quota
                            for result in results
                        )
                        self.state["vlm_valid_results"] += sum(
                            not result.vlm_failed for result in results
                        )
                        self.state["vlm_answered_results"] += sum(
                            not result.rate_limited and not result.skipped_quota
                            for result in results
                        )
                        self.state["vlm_rate_limited_invocations"] += sum(
                            result.rate_limited for result in results
                        )
                        self.state["vlm_wait_time_s"] += sum(
                            result.wait_time_s for result in results
                        )
                        self.latencies_ms.extend(
                            result.latency_ms
                            for result in results
                            if result.api_calls > 0 and result.latency_ms > 0
                        )
                        for result in results:
                            self._update_track_attributes(result.graph)
                        if self.strict_real and any(
                            result.rate_limited for result in results
                        ):
                            reason = next(
                                result.failure_reason
                                for result in results
                                if result.rate_limited and result.failure_reason
                            )
                            total_wait = (
                                self.captioner.wait_time_s_total
                                if isinstance(self.captioner, GroqVLMCaptioner)
                                else 0.0
                            )
                            raise RuntimeError(
                                "Groq rate limit persisted after its single retry; "
                                f"waited {total_wait:.1f} seconds. "
                                f"Provider detail: {reason}"
                            )

                    if self.vlm_mode == "cache-only" and (
                        not results or any(result.skipped_quota for result in results)
                    ):
                        vlm_skipped_quota = True
                        vlm_error = vlm_error or "vlm_skipped_quota"
                        self.state["vlm_skipped_quota_frames"] += 1

                    if is_keyframe and results:
                        graph = results[0].graph
                    else:
                        graph = self._detector_graph(frame, tracked)
                        if any(
                            not result.vlm_failed and result.graph.source == "real_vlm"
                            for result in results
                        ):
                            graph = graph.model_copy(update={"source": "real_vlm"})
                    graph = graph.model_copy(update={"frame_id": frame.frame_id, "ts": frame.ts})
                    if graph.source == "real_vlm":
                        self.state["vlm_captioned_frames"] += 1
                    vlm_status = (
                        "vlm_skipped_quota"
                        if vlm_skipped_quota
                        else "answered"
                        if graph.source == "real_vlm"
                        else "failed"
                        if vlm_failed
                        else "not_requested"
                    )

                    for item in tracked:
                        if item.track_id in self.seen_tracks:
                            continue
                        self.seen_tracks.add(item.track_id)
                        attributes = self.attributes_by_track.get(item.track_id, ({}, "unknown", 0))[0]
                        label_parts = [
                            attributes.get("color"),
                            attributes.get("make"),
                            attributes.get("model"),
                            item.cls,
                        ]
                        label = " ".join(
                            value for value in label_parts if value and value != "unknown"
                        )
                        message = (
                            f"{label} first observed at {item.zone or 'unknown'} "
                            f"(track {item.track_id})"
                        )
                        self._append_event(frame, message)

                    observed_zones = {item.zone or "unknown" for item in tracked}
                    frame_zone = (
                        next(iter(observed_zones))
                        if len(observed_zones) == 1
                        else "multiple"
                        if observed_zones
                        else "unknown"
                    )
                    graph_objects = {
                        int(item.local_id.removeprefix("track-")): item
                        for item in graph.objects
                        if item.local_id.startswith("track-")
                        and item.local_id.removeprefix("track-").isdigit()
                    }
                    self.database.index_frame(
                        frame,
                        graph,
                        zone=frame_zone,
                        zone_confidence=min(
                            (item.zone_confidence or 0 for item in tracked),
                            default=0,
                        ),
                        keyframe=is_keyframe,
                        key_ref=key_ref,
                        provenance=graph.source,
                    )
                    for item in tracked:
                        graph_object = graph_objects.get(item.track_id)
                        attributes = (
                            graph_object.attributes
                            if graph_object is not None and graph_object.attributes
                            else {"track_marker": str(item.track_id)}
                        )
                        entity_observation = self.entity_tracker.observe(
                            frame.ts,
                            item.cls,
                            attributes,
                            item.zone or "unknown",
                            track_id=f"{self.clip_name}:{item.track_id}",
                        )
                        entity = self.entity_tracker.entities[entity_observation.entity_id]
                        entity_id = f"{self.clip_name}:{entity.entity_id}"
                        self.database.record_entity_observation(
                            entity_id=entity_id,
                            cls=entity.cls,
                            attributes=entity.attributes,
                            first_seen=entity.first_seen.isoformat(),
                            last_seen=entity.last_seen.isoformat(),
                            visit_count=self.entity_tracker.visit_count(entity.entity_id),
                            frame_id=frame.frame_id,
                            track_id=f"{self.clip_name}:{item.track_id}",
                            zone=item.zone or "unknown",
                            ts=frame.ts.isoformat(),
                            visit_number=self.entity_tracker.visit_count(entity_observation.entity_id),
                            provenance=graph.source,
                        )

                        dwell_minute = int((item.dwell_s or 0) // 60)
                        if (
                            item.cls == "person"
                            and dwell_minute >= 1
                            and dwell_minute > self.reported_dwell_minute.get(item.track_id, 0)
                        ):
                            self.reported_dwell_minute[item.track_id] = dwell_minute
                            self._append_event(
                                frame,
                                f"Person observed at {item.zone} (track {item.track_id}, "
                                f"dwell {int(item.dwell_s or 0)} s)",
                            )

                        action = graph_object.action if graph_object is not None else "unknown"
                        for candidate in self._evaluate_rules(item, action, frame.ts):
                            if not self.alert_deduper.accept(
                                candidate.alert_type,
                                candidate.zone,
                                frame.ts,
                            ):
                                continue
                            alert_id = (
                                f"{self.clip_name}:{candidate.alert_type}:{frame.ts.isoformat()}"
                            )
                            self.database.add_alert(
                                alert_id=alert_id,
                                alert_type=candidate.alert_type,
                                severity=candidate.severity,
                                zone=candidate.zone,
                                ts=frame.ts.isoformat(),
                                frame_id=frame.frame_id,
                                detail=candidate.evidence,
                                provenance=graph.source,
                            )
                            alert_entry = {
                                "alert_id": alert_id,
                                "alert_type": candidate.alert_type,
                                "severity": candidate.severity,
                                "zone": candidate.zone,
                                "frame_id": frame.frame_id,
                                "ts": frame.ts.isoformat(),
                                "provenance": graph.source,
                            }
                            self.state["recent_alerts"] = (
                                [alert_entry] + self.state["recent_alerts"]
                            )[:10]
                            self.state["alerts_fired"] += 1
                            self._append_event(
                                frame,
                                f"ALERT {candidate.severity}: {candidate.evidence}",
                            )

                    record = FrameDetections(
                        frame_id=frame.frame_id,
                        ts=frame.ts,
                        width=width,
                        height=height,
                        source=self.source_mode,
                        provenance=(
                            "real_detector" if self.source_mode == "real" else "sim_mock"
                        ),
                        scene_change_score=frame.scene_change_score,
                        vlm_failed=vlm_failed,
                        vlm_error=vlm_error,
                        vlm_status=vlm_status,
                        vlm_latency_ms=vlm_latency_ms,
                        vlm_cache_hit=vlm_cache_hit,
                        detections=[
                            item.model_copy(
                                update={
                                    "vlm_failed": vlm_failed,
                                    "vlm_error": vlm_error,
                                    "vlm_latency_ms": vlm_latency_ms,
                                    "vlm_cache_hit": vlm_cache_hit,
                                }
                            )
                            for item in tracked
                        ],
                    )
                    output.write(record.model_dump_json() + "\n")
                    output.flush()
                    self._draw_preview(image, tracked, frame)

                    self.state["frames_processed"] += 1
                    self.state["keyframes"] += int(is_keyframe)
                    self.state["entities_tracked"] = len(self.entity_tracker.entities)
                    self.state["provenance_mix"][graph.source] += 1
                    if frame.telemetry is not None:
                        self.state["provenance_mix"][frame.telemetry.provenance] += 1
                    self.state["latest_frame_id"] = frame.frame_id
                    self.state["latest_scene_graph"] = graph.model_dump(mode="json")
                    self._write_state()
                    print(
                        f"[{'ASSUMED CLOCK ' if frame.assumed_wallclock else ''}"
                        f"{frame.ts.strftime('%H:%M:%S')}] {graph.caption} "
                        f"({frame.frame_id}, {graph.source})"
                    )

            if self.state["frames_processed"] == 0:
                raise ValueError(f"Frame sidecar is empty: {self.frames_jsonl}")
        except Exception as exc:
            self.state["status"] = "failed"
            self.state["error"] = str(exc)
            self._write_state()
            raise

        self.state["status"] = "completed"
        self._write_state()
        return self.state

    def _append_event(
        self,
        frame: FrameInput,
        message: str,
    ) -> None:
        if self.first_frame_ts is None:
            self.first_frame_ts = frame.ts
        elapsed = max(0, int((frame.ts - self.first_frame_ts).total_seconds()))
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        prefix = "ASSUMED CLOCK " if frame.assumed_wallclock else ""
        event = (
            f"[{prefix}{hours:02d}:{minutes:02d}:{seconds:02d}] "
            f"{message} | {frame.frame_id}"
        )
        self.state["recent_events"] = (self.state["recent_events"] + [event])[-100:]
        print(event)
