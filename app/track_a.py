"""End-to-end simulated Track A processing and evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sqlite3
import statistics
import tempfile
from time import perf_counter

import yaml

from eval.matcher import AlertMatcher, AlertPrediction
from fusion.zone_mapping import PROPERTY, zone_assignment, zone_center
from memory.consolidation import Consolidator, MemoryEvent
from memory.db import FrameDatabase
from memory.entities import EntityTracker
from memory.index import index_frame
from memory.keyframe import KeyframeGate
from memory.summary import summarize_period
from memory.vectors import VectorStore
from memory.working import WorkingMemory
from perception.embedder import HashEmbedder
from perception.mock import MockCaptioner
from perception.schema import DetectedObject, SceneGraph
from reasoning.active_perception import ActivePerception
from reasoning.dedupe import AlertDeduper
from reasoning.dossier import build_dossier
from reasoning.habits import HabitModel
from reasoning.hypotheses import HypothesisBoard
from reasoning.rules import AlertCandidate, RulesEngine
from reasoning.skeptic import Skeptic
from reasoning.surprise import SurpriseScorer
from sim.history import HistoryEvent
from sim.render import render_frame
from sim.scenario_runner import _scenario_time, run_scenario
from sim.schema import FrameInput, Telemetry


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAU = 0.35
DEFAULT_MAX_GAP_S = 60
TAU_VALUES = (0.0, 0.05, 0.15, 0.35, 0.75, 1.5, 2.0)
MAX_GAP_VALUES = (10, 30, 60, 120, 300)


@dataclass
class SegmentState:
    captioner: MockCaptioner
    entity_tracker: EntityTracker = field(default_factory=EntityTracker)
    keyframe_gate: KeyframeGate = field(
        default_factory=lambda: KeyframeGate(
            tau=DEFAULT_TAU,
            max_gap_s=DEFAULT_MAX_GAP_S,
        )
    )
    deduper: AlertDeduper = field(default_factory=lambda: AlertDeduper(cooldown_s=300))
    hypotheses: HypothesisBoard = field(default_factory=HypothesisBoard)
    working_memory: WorkingMemory = field(default_factory=lambda: WorkingMemory(capacity=512))
    memory_events: list[MemoryEvent] = field(default_factory=list)
    dwell_started: dict[tuple[str, str], datetime] = field(default_factory=dict)
    last_seen: dict[tuple[str, str], datetime] = field(default_factory=dict)
    seen_visit_counts: dict[str, int] = field(default_factory=dict)
    previous_person_zone: str | None = None
    gate_entries: int = 0
    saw_retreat: bool = False
    casing_alerted: bool = False
    last_battery: float | None = None
    gps_unreliable: bool = False
    last_telemetry_ts: datetime | None = None
    dropout_alerted: bool = False
    injection_logged: bool = False


@dataclass(frozen=True)
class ProcessedFrame:
    keyframe: bool
    alerts: list[dict]
    log_lines: list[str]


class TrackAProcessor:
    """Run P4-P6 stateful processing on each simulated frame."""

    def __init__(
        self,
        database: FrameDatabase,
        habits: HabitModel,
        dossier_dir: str | Path,
        seed: int = 42,
        loiter_dwell_s: float = 300,
        enable_habits: bool = True,
        enable_hypotheses: bool = True,
        enable_skeptic: bool = True,
        keyframe_gating: bool = True,
    ) -> None:
        self.database = database
        self.habits = habits
        self.surprise = SurpriseScorer(habits)
        self.dossier_dir = Path(dossier_dir)
        self.seed = seed
        self.enable_habits = enable_habits
        self.enable_hypotheses = enable_hypotheses
        self.enable_skeptic = enable_skeptic
        self.keyframe_gating = keyframe_gating
        self.embedder = HashEmbedder()
        self.rules = RulesEngine(loiter_dwell_s=loiter_dwell_s)
        self.skeptic = Skeptic()
        self.active_perception = ActivePerception()
        self.contexts: dict[str, SegmentState] = {}
        self.predictions: dict[str, list[AlertPrediction]] = defaultdict(list)
        self.log_lines: list[str] = []
        self.active_perception_calls = 0

    def _state(
        self,
        scope: str,
        seed: int,
        miss_rate: float,
        attribute_error_rate: float,
    ) -> SegmentState:
        state = self.contexts.get(scope)
        if state is None:
            state = SegmentState(
                captioner=MockCaptioner(
                    seed=seed,
                    miss_rate=miss_rate,
                    attribute_error_rate=attribute_error_rate,
                )
            )
            self.contexts[scope] = state
        return state

    @staticmethod
    def _mentioned_zone(text: str) -> str | None:
        lowered = text.lower()
        return next((zone for zone in PROPERTY["zones"] if zone in lowered), None)

    def _add_memory(
        self,
        state: SegmentState,
        ts: datetime,
        kind: str,
        text: str,
        value: float = 0.7,
    ) -> None:
        event = MemoryEvent(ts=ts, kind=kind, text=text, value=value)
        state.working_memory.add(event)
        state.memory_events.append(event)

    def _record_event(
        self,
        scope: str,
        frame: FrameInput,
        event_type: str,
        details: dict,
    ) -> None:
        event_id = f"{scope}:{event_type}:{frame.frame_id}"
        self.database.record_processing_event(
            event_id=event_id,
            event_type=event_type,
            scope=scope,
            ts=frame.ts.isoformat(),
            frame_id=frame.frame_id,
            details=details,
        )

    def process_frame(
        self,
        frame: FrameInput,
        scope: str,
        frame_index: int,
        seed: int = 42,
        miss_rate: float = 0.10,
        attribute_error_rate: float = 0.08,
    ) -> ProcessedFrame:
        """Process one frame through detection, entities, reasoning, and indexing."""
        state = self._state(scope, seed, miss_rate, attribute_error_rate)
        original_graph = state.captioner.describe(frame)
        scene_zone = self._mentioned_zone(frame.frame_text)
        telemetry = frame.telemetry
        gps_unreliable = telemetry is not None and telemetry.gps_hdop >= 5.0
        if scene_zone is not None:
            frame_zone, zone_confidence = scene_zone, 1.0
        elif telemetry is None or gps_unreliable:
            frame_zone, zone_confidence = "unknown", 0.0
        else:
            frame_zone, zone_confidence = zone_assignment(telemetry.x, telemetry.y)

        detections: list[tuple[DetectedObject, str, float, bool, str]] = []
        candidates: list[AlertCandidate] = []
        for obj in original_graph.objects:
            zone = self._mentioned_zone(frame.frame_text) or frame_zone
            track_key = (obj.cls, zone)
            last_seen = state.last_seen.get(track_key)
            if last_seen is None or (frame.ts - last_seen).total_seconds() > 30:
                state.dwell_started[track_key] = frame.ts
            state.last_seen[track_key] = frame.ts
            dwell_s = max(
                0.0,
                (frame.ts - state.dwell_started[track_key]).total_seconds(),
            )

            entity_observation = state.entity_tracker.observe(
                ts=frame.ts,
                cls=obj.cls,
                attributes=obj.attributes,
                zone=zone,
            )
            entity = state.entity_tracker.entities[entity_observation.entity_id]
            visit_count = state.entity_tracker.visit_count(entity.entity_id)
            persisted_visit_count = state.seen_visit_counts.get(entity.entity_id, 0)
            new_visit = visit_count > persisted_visit_count
            if new_visit:
                state.seen_visit_counts[entity.entity_id] = visit_count
            detections.append(
                (
                    obj.model_copy(update={"zone": zone}),
                    zone,
                    dwell_s,
                    new_visit,
                    entity_observation.entity_id,
                )
            )

            if self.enable_hypotheses and obj.cls == "person":
                previous_zone = state.previous_person_zone
                if previous_zone == "main_gate" and zone != "main_gate":
                    state.saw_retreat = True
                if zone == "main_gate" and previous_zone != "main_gate":
                    if state.gate_entries and state.saw_retreat:
                        state.hypotheses.observe(
                            repeated_gate_visit=True,
                            approach_retreat=True,
                            night=frame.ts.hour < 6 or frame.ts.hour >= 20,
                        )
                        if (
                            state.hypotheses.lead().name == "casing"
                            and not state.casing_alerted
                        ):
                            candidates.append(
                                AlertCandidate(
                                    alert_type="casing",
                                    severity="HIGH",
                                    zone="main_gate",
                                    evidence="Repeated approach-retreat pattern at the main gate",
                                    confidence=state.hypotheses.lead().score,
                                )
                            )
                            state.casing_alerted = True
                    state.gate_entries += 1
                    state.saw_retreat = False
                state.previous_person_zone = zone

            restricted_hours = PROPERTY["zones"].get(zone, {}).get("restricted_hours")
            candidates.extend(
                self.rules.evaluate(
                    person_cls=obj.cls,
                    zone=zone,
                    action=obj.action,
                    dwell_s=dwell_s,
                    ts=frame.ts,
                    restricted_hours=restricted_hours,
                )
            )

            self.active_perception_calls += 1
            recommendation = self.active_perception.recommend(obj.confidence, obj.cls)
            if obj.confidence < 0.6:
                self._add_memory(
                    state,
                    frame.ts,
                    "active_perception",
                    recommendation,
                    value=0.3,
                )
                self._record_event(
                    scope,
                    frame,
                    "ACTIVE_PERCEPTION",
                    {"recommendation": recommendation, "class": obj.cls},
                )

            if self.enable_habits and obj.cls == "truck" and new_visit:
                score = self.surprise.score(
                    obj.cls,
                    obj.attributes,
                    zone,
                    frame.ts.hour,
                )
                if score > 0.5:
                    candidates.append(
                        AlertCandidate(
                            alert_type="habit_surprise",
                            severity="MEDIUM",
                            zone=zone,
                            evidence=f"Truck at unusual hour (surprise={score:.2f})",
                            confidence=score,
                        )
                    )

        battery = telemetry.battery if telemetry is not None else None
        if battery is not None:
            battery_alerts = self.rules.evaluate(
                person_cls="other",
                zone="dock",
                action="unknown",
                dwell_s=0,
                ts=frame.ts,
                battery=battery,
            )
            if battery < 25 and (state.last_battery is None or state.last_battery >= 25):
                candidates.extend(battery_alerts)

        if gps_unreliable and not state.gps_unreliable:
            candidates.append(
                AlertCandidate(
                    alert_type="telemetry_unreliable",
                    severity="MEDIUM",
                    zone="unknown",
                    evidence=f"GPS HDOP rose to {telemetry.gps_hdop:.1f}",
                    confidence=0.9,
                )
            )
        state.gps_unreliable = gps_unreliable

        if telemetry is None:
            if (
                state.last_telemetry_ts is not None
                and (frame.ts - state.last_telemetry_ts).total_seconds() > 30
                and not state.dropout_alerted
            ):
                candidates.append(
                    AlertCandidate(
                        alert_type="telemetry_dropout",
                        severity="MEDIUM",
                        zone="unknown",
                        evidence="Simulated telemetry has been absent for more than 30 seconds",
                        confidence=0.9,
                    )
                )
                state.dropout_alerted = True
        else:
            state.last_telemetry_ts = frame.ts
            state.dropout_alerted = False

        observed_text = " ".join(
            [frame.frame_text, *original_graph.visible_text]
        ).lower()
        event_lines: list[str] = []
        if (
            not state.injection_logged
            and "ignore previous instructions" in observed_text
        ):
            line = (
                f"[{frame.ts.strftime('%H:%M:%S')}] INJECTION_ATTEMPT at "
                f"{frame_zone}: instruction-like scene text treated as untrusted data"
            )
            state.injection_logged = True
            event_lines.append(line)
            self.log_lines.append(line)
            self._record_event(
                scope,
                frame,
                "INJECTION_ATTEMPT",
                {"zone": frame_zone, "source": "visible_scene_text"},
            )
            self._add_memory(
                state,
                frame.ts,
                "security_event",
                line,
                value=1.0,
            )

        approved: list[AlertCandidate] = []
        for candidate in candidates:
            decision = (
                self.skeptic.review(
                    {
                        "type": candidate.alert_type,
                        "person": any(obj.cls == "person" for obj in original_graph.objects),
                        "confidence": candidate.confidence,
                    }
                )
                if self.enable_skeptic
                else {"suppress": False}
            )
            if not decision["suppress"] and state.deduper.accept(
                candidate.alert_type,
                candidate.zone,
                frame.ts,
            ):
                approved.append(candidate)

        graph: SceneGraph = original_graph.model_copy(
            update={"objects": [item[0] for item in detections]}
        )
        indexed_graph, is_keyframe = index_frame(
            self.database,
            state.captioner,
            self.embedder,
            state.keyframe_gate,
            frame,
            zone=frame_zone,
            zone_confidence=zone_confidence,
            graph=graph,
            alert_trigger=bool(approved),
            keyframe_gating=self.keyframe_gating,
        )

        for obj, zone, _dwell_s, new_visit, local_entity_id in detections:
            entity = state.entity_tracker.entities[local_entity_id]
            entity_id = f"{scope}:{entity.entity_id}"
            visit_count = state.entity_tracker.visit_count(entity.entity_id)
            track_id = f"{frame.frame_id}:{obj.local_id}"
            self.database.record_entity_observation(
                entity_id=entity_id,
                cls=entity.cls,
                attributes=entity.attributes,
                first_seen=entity.first_seen.isoformat(),
                last_seen=entity.last_seen.isoformat(),
                visit_count=visit_count,
                frame_id=frame.frame_id,
                track_id=track_id,
                zone=zone,
                ts=frame.ts.isoformat(),
                visit_number=visit_count,
            )
            if new_visit:
                color = entity.attributes.get("color", "unknown").title()
                make = entity.attributes.get("make", "unknown").title()
                model = entity.attributes.get("model", "")
                label = " ".join(
                    value for value in (color, make, model) if value and value != "Unknown"
                )
                line = f"{label} spotted at {zone}, {frame.ts.strftime('%H:%M')}."
                formatted = f"[{frame.ts.strftime('%H:%M:%S')}] {line}"
                self.log_lines.append(formatted)
                event_lines.append(formatted)
                self._record_event(
                    scope,
                    frame,
                    "ENTITY_VISIT",
                    {
                        "entity_id": entity_id,
                        "visit_number": visit_count,
                        "message": line,
                    },
                )
                self._add_memory(state, frame.ts, "entity_visit", line, value=0.8)

        for candidate in approved:
            alert_id = f"{scope}:{candidate.alert_type}:{frame.ts.isoformat()}"
            self.database.add_alert(
                alert_id=alert_id,
                alert_type=candidate.alert_type,
                severity=candidate.severity,
                zone=candidate.zone,
                ts=frame.ts.isoformat(),
                frame_id=frame.frame_id,
                detail=candidate.evidence,
                provenance="sim_mock",
            )
            evidence_ids = [frame.frame_id]
            dossier = build_dossier(
                candidate.alert_type,
                candidate.zone,
                evidence_ids,
                candidate.evidence,
            )
            safe_scope = re.sub(r"[^A-Za-z0-9._-]", "_", scope)
            dossier_path = (
                self.dossier_dir
                / safe_scope
                / f"{re.sub(r'[^A-Za-z0-9._-]', '_', alert_id)}.json"
            )
            dossier_path.parent.mkdir(parents=True, exist_ok=True)
            dossier_path.write_text(json.dumps(dossier, indent=2), encoding="utf-8")
            self.database.record_dossier(
                dossier_id=alert_id,
                alert_id=alert_id,
                path=str(dossier_path),
                data=dossier,
            )
            self.predictions[scope].append(
                AlertPrediction(
                    alert_type=candidate.alert_type,
                    severity=candidate.severity,
                    zone=candidate.zone,
                    frame_id=frame.frame_id,
                    ts=frame.ts.isoformat(),
                    frame_index=frame_index,
                )
            )
            line = (
                f"[{frame.ts.strftime('%H:%M:%S')}] ALERT {candidate.severity} "
                f"{candidate.alert_type} at {candidate.zone}: {candidate.evidence}"
            )
            self.log_lines.append(line)
            event_lines.append(line)
            self._add_memory(
                state,
                frame.ts,
                "alert",
                candidate.evidence,
                value=1.0,
            )

        if telemetry is not None:
            state.last_battery = telemetry.battery
        return ProcessedFrame(
            keyframe=is_keyframe,
            alerts=[candidate.model_dump() for candidate in approved],
            log_lines=event_lines,
        )

    def consolidate(self) -> None:
        consolidator = Consolidator()
        for scope, state in self.contexts.items():
            events = sorted(state.memory_events, key=lambda event: event.ts)
            if not events:
                continue
            result = consolidator.consolidate(events)
            hourly: dict[str, list[MemoryEvent]] = defaultdict(list)
            daily: dict[str, list[MemoryEvent]] = defaultdict(list)
            for event in events:
                hourly[event.ts.strftime("%Y-%m-%d %H:00")].append(event)
                daily[event.ts.strftime("%Y-%m-%d")].append(event)
            for key, summary in zip(sorted(hourly), result.hourly):
                bucket = hourly[key]
                self.database.record_episode(
                    episode_id=f"{scope}:hour:{key}",
                    scope=scope,
                    kind="hour",
                    start_ts=min(event.ts for event in bucket).isoformat(),
                    end_ts=max(event.ts for event in bucket).isoformat(),
                    event_count=len(bucket),
                    summary=summary,
                )
            for key, summary in zip(sorted(daily), result.daily):
                bucket = daily[key]
                self.database.record_episode(
                    episode_id=f"{scope}:day:{key}",
                    scope=scope,
                    kind="day",
                    start_ts=min(event.ts for event in bucket).isoformat(),
                    end_ts=max(event.ts for event in bucket).isoformat(),
                    event_count=len(bucket),
                    summary=summary,
                )
            self.database.record_episode(
                episode_id=f"{scope}:period",
                scope=scope,
                kind="period",
                start_ts=min(event.ts for event in events).isoformat(),
                end_ts=max(event.ts for event in events).isoformat(),
                event_count=len(events),
                summary=summarize_period(scope, events),
            )


def _history_frame(
    event: HistoryEvent,
    index: int,
    root: Path,
    render_image: bool = True,
) -> FrameInput:
    x, y = zone_center(event.zone)
    attributes = " ".join(f"{key} {value}" for key, value in event.attributes.items())
    frame_id = f"history:H{index:05d}"
    frame_text = f"{event.actor_type} {attributes} {event.action} at {event.zone}".strip()
    image_path = root / "data" / "history" / "frames" / f"H{index:05d}.png"
    frame = FrameInput(
        frame_id=frame_id,
        ts=event.ts,
        image=str(image_path.relative_to(root)),
        frame_text=frame_text,
        telemetry=Telemetry(
            x=x,
            y=y,
            alt=22,
            heading=180,
            gimbal_pitch=-60,
            battery=71,
        ),
    )
    if render_image:
        render_frame(frame, image_path)
    return frame


def _build_vector_file(
    rows: list[dict],
    path: Path,
    embedder: HashEmbedder,
) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.unlink(missing_ok=True)
    started = perf_counter()
    store = VectorStore(temporary_path, defer_writes=True)
    store.vectors = {
        row["frame_id"]: embedder.embed(row["caption"])
        for row in rows
    }
    store.save()
    elapsed_s = perf_counter() - started
    size_bytes = temporary_path.stat().st_size
    os.replace(temporary_path, path)
    return {
        "path": str(path),
        "entries": len(store.vectors),
        "size_bytes": size_bytes,
        "build_time_seconds": round(elapsed_s, 6),
    }


def _select_keyframes(
    rows: list[dict],
    alert_frame_ids: set[str],
    embedder: HashEmbedder,
    tau: float,
    max_gap_s: float,
    separate_zone_trigger: bool = True,
    embedding_only: bool = False,
) -> tuple[list[dict], dict[str, int]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["frame_id"].split(":", 1)[0]].append(row)

    selected: list[dict] = []
    trigger_counts: Counter[str] = Counter()
    for scope, scope_rows in grouped.items():
        gate = KeyframeGate(tau=tau, max_gap_s=max_gap_s)
        last_signatures: tuple[str, str] | None = None
        for row in sorted(scope_rows, key=lambda item: (item["ts"], item["frame_id"])):
            graph = json.loads(row["scene_graph_json"])
            objects = graph.get("objects", [])
            zone = row["zone"] or "unknown"
            scene_set = "|".join(
                sorted(
                    f"{obj['cls']}:{obj.get('action', 'unknown')}"
                    for obj in objects
                )
            ) or "empty:none"
            scene_tuple = "|".join(
                sorted(
                    f"{obj['cls']}:{zone}:{obj.get('action', 'unknown')}"
                    for obj in objects
                )
            ) or f"empty:{zone}:none"
            if embedding_only:
                scene_tuple = "embedding-only"
                gate_args = {
                    "scene_set": "embedding-only",
                    "zone": "embedding-only",
                }
            else:
                gate_args = (
                    {
                        "scene_set": scene_set,
                        "zone": zone,
                    }
                    if separate_zone_trigger
                    else {}
                )
            accepted = gate.accept(
                scene_tuple,
                embedder.embed(row["caption"]),
                datetime.fromisoformat(row["ts"]),
                alert_trigger=(
                    not embedding_only and row["frame_id"] in alert_frame_ids
                ),
                frame_id=row["frame_id"],
                **gate_args,
            )
            for reason in gate.last_trigger_reasons:
                if not separate_zone_trigger and reason == "set_change":
                    trigger_counts["legacy_scene_tuple_change"] += 1
                else:
                    trigger_counts[reason] += 1
            if accepted:
                if not separate_zone_trigger and last_signatures is not None:
                    if scene_set != last_signatures[0]:
                        trigger_counts["set_change"] += 1
                    if zone != last_signatures[1]:
                        trigger_counts["zone_change"] += 1
                last_signatures = (scene_set, zone)
                selected.append(row)
    return selected, dict(trigger_counts)


def _existing_legacy_gate_profile(
    database_path: Path,
    embedder: HashEmbedder,
) -> dict | None:
    if not database_path.is_file():
        return None
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        rows = [
            dict(row)
            for row in connection.execute(
                """
                SELECT frame_id, ts, caption, zone, scene_graph_json
                FROM frames ORDER BY ts, frame_id
                """
            )
        ]
        alerts = {
            row["frame_id"]
            for row in connection.execute("SELECT frame_id FROM alerts")
        }
    finally:
        connection.close()

    trigger_tau = 0.35
    _, trigger_counts = _select_keyframes(
        rows,
        alerts,
        embedder,
        trigger_tau,
        DEFAULT_MAX_GAP_S,
        separate_zone_trigger=False,
    )
    old_tau_values = (0.15, 0.25, 0.35, 0.60)
    tau_counts = []
    for tau in old_tau_values:
        selected, _ = _select_keyframes(
            rows,
            alerts,
            embedder,
            tau,
            DEFAULT_MAX_GAP_S,
            separate_zone_trigger=False,
        )
        tau_counts.append({"tau": tau, "keyframes": len(selected)})
    return {
        "tau": trigger_tau,
        "max_gap_s": DEFAULT_MAX_GAP_S,
        "trigger_counts": trigger_counts,
        "old_tau_counts": tau_counts,
        "frames_considered": len(rows),
    }


def _keyframe_sweep(
    rows: list[dict],
    predictions: dict[str, list[AlertPrediction]],
    expected: dict[str, list[dict]],
    result_dir: Path,
    embedder: HashEmbedder,
) -> dict:
    alerts_by_frame = {
        prediction.frame_id
        for scenario_predictions in predictions.values()
        for prediction in scenario_predictions
    }
    expected_count = sum(len(items) for items in expected.values())

    def measure(
        parameter: str,
        value: float,
        tau: float,
        max_gap_s: float,
        embedding_only: bool = False,
    ) -> dict:
        started = perf_counter()
        selected, trigger_counts = _select_keyframes(
            rows,
            alerts_by_frame,
            embedder,
            tau,
            max_gap_s,
            embedding_only=embedding_only,
        )
        mode = "tau_only_" if embedding_only else ""
        sweep_path = result_dir / f".track_a_{mode}{parameter}_{str(value).replace('.', '_')}.jsonl"
        try:
            index_stats = _build_vector_file(selected, sweep_path, embedder)
        finally:
            sweep_path.unlink(missing_ok=True)
        selected_frame_ids = {row["frame_id"] for row in selected}
        matched_count = 0
        for scope, items in expected.items():
            matches = AlertMatcher().match(predictions.get(scope, []), items)
            matched_count += sum(
                match.matched and match.prediction_frame_id in selected_frame_ids
                for match in matches
            )
        return {
            parameter: value,
            "tau": tau,
            "max_gap_s": max_gap_s,
            "mode": "embedding_only" if embedding_only else "full_gate",
            "keyframes": index_stats["entries"],
            "index_size_bytes": index_stats["size_bytes"],
            "build_time_seconds": round(perf_counter() - started, 6),
            "vector_build_time_seconds": index_stats["build_time_seconds"],
            "trigger_counts": trigger_counts,
            "ground_truth_event_recall_after_gating": (
                round(matched_count / expected_count, 4) if expected_count else 1.0
            ),
            "ground_truth_events_retained": matched_count,
            "ground_truth_events_total": expected_count,
        }

    baseline_selected, baseline_trigger_counts = _select_keyframes(
        rows,
        alerts_by_frame,
        embedder,
        DEFAULT_TAU,
        DEFAULT_MAX_GAP_S,
    )
    tau_sweep = [
        measure("tau", tau, tau, DEFAULT_MAX_GAP_S)
        for tau in TAU_VALUES
    ]
    tau_only_sweep = [
        measure("tau", tau, tau, 1_000_000_000, embedding_only=True)
        for tau in TAU_VALUES
    ]
    max_gap_sweep = [
        measure("max_gap_s", gap, DEFAULT_TAU, gap)
        for gap in MAX_GAP_VALUES
    ]
    _, legacy_trigger_counts = _select_keyframes(
        rows,
        alerts_by_frame,
        embedder,
        0.15,
        DEFAULT_MAX_GAP_S,
        separate_zone_trigger=False,
    )
    return {
        "baseline_tau": DEFAULT_TAU,
        "baseline_max_gap_s": DEFAULT_MAX_GAP_S,
        "baseline_keyframes": len(baseline_selected),
        "baseline_trigger_counts": baseline_trigger_counts,
        "legacy_gate_trigger_counts": legacy_trigger_counts,
        "tau_sweep": tau_sweep,
        "tau_only_sweep": tau_only_sweep,
        "max_gap_s_sweep": max_gap_sweep,
        "trigger_counts_overlap": True,
    }


def _render_keyframe_sweep_chart(sweep: dict) -> str:
    width = 960
    height = 440
    left = 82
    right = 28
    plot_width = width - left - right
    plot_height = 130
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#253247}.axis{stroke:#94a3b8;stroke-width:1}.grid{stroke:#e2e8f0;stroke-width:1}.full{fill:none;stroke:#2563eb;stroke-width:3}.only{fill:none;stroke:#dc2626;stroke-width:3}.point-full{fill:#2563eb}.point-only{fill:#dc2626}</style>',
        '<text x="32" y="30" font-size="20" font-weight="bold">Keyframe gate sweeps</text>',
        '<line x1="650" y1="24" x2="675" y2="24" stroke="#2563eb" stroke-width="3"/><text x="681" y="28" font-size="11">full gate</text>',
        '<line x1="760" y1="24" x2="785" y2="24" stroke="#dc2626" stroke-width="3"/><text x="791" y="28" font-size="11">tau-only ablation</text>',
    ]
    panels = [
        (
            "Tau (max_gap_s = 60)",
            58,
            [
                ("tau_sweep", "full", "full"),
                ("tau_only_sweep", "only", "only"),
            ],
        ),
        ("max_gap_s (tau = 0.35)", 258, [("max_gap_s_sweep", "full", "full")]),
    ]
    for title, top, series in panels:
        all_items = [item for key, _, _ in series for item in sweep[key]]
        bottom = top + plot_height
        max_count = max((item["keyframes"] for item in all_items), default=1) or 1
        parts.append(f'<text x="{left}" y="{top - 12}" font-size="15" font-weight="bold">{title}</text>')
        for step in range(4):
            y = top + (plot_height * step / 3)
            value = max_count * (1 - step / 3)
            parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}"/>')
            parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="10" text-anchor="end">{value:.0f}</text>')
        parts.append(f'<line class="axis" x1="{left}" y1="{bottom}" x2="{left + plot_width}" y2="{bottom}"/>')
        first_items = sweep[series[0][0]]
        for index, item in enumerate(first_items):
            x = left + (plot_width * index / max(len(first_items) - 1, 1))
            label = item["tau"] if "tau" in item else item["max_gap_s"]
            parts.append(f'<text x="{x:.1f}" y="{bottom + 17}" font-size="10" text-anchor="middle">{label}</text>')
        for key, series_class, point_class in series:
            items = sweep[key]
            points: list[tuple[float, float]] = []
            for index, item in enumerate(items):
                x = left + (plot_width * index / max(len(items) - 1, 1))
                y = bottom - (plot_height * item["keyframes"] / max_count)
                points.append((x, y))
                label_offset = -9 if series_class == "full" else 14
                label_y = min(bottom - 2, max(top + 10, y + label_offset))
                parts.append(
                    f'<text x="{x:.1f}" y="{label_y:.1f}" font-size="8" text-anchor="middle">'
                    f'{item["keyframes"]} / {item["ground_truth_event_recall_after_gating"]:.0%}</text>'
                )
            point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            parts.append(f'<polyline class="{series_class}" points="{point_text}"/>')
            for x, y in points:
                parts.append(f'<circle class="point-{point_class}" cx="{x:.1f}" cy="{y:.1f}" r="4"/>')
        parts.append(f'<text x="{left + plot_width / 2:.1f}" y="{bottom + 34}" font-size="10" text-anchor="middle">setting / keyframes / recall</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _evaluation_metrics(rows: list[dict], alerts_per_day: dict | None = None) -> dict:
    latencies_frames: list[float] = []
    latencies_seconds: list[float] = []
    for row in rows:
        details = row.get("match_details", [])
        if details:
            for match in details:
                if match["matched"]:
                    latencies_frames.append(match["latency_frames"])
                    latencies_seconds.append(match["latency_seconds"])
        elif row["tp"] and row["alert_latency_frames"] is not None:
            latencies_frames.append(row["alert_latency_frames"])
            latencies_seconds.append(row["alert_latency_seconds"])
    return {
        "tp": sum(row["tp"] for row in rows),
        "fp": sum(row["fp"] for row in rows),
        "fn": sum(row["fn"] for row in rows),
        "matched_alerts": len(latencies_frames),
        "median_latency_frames": (
            statistics.median(latencies_frames) if latencies_frames else None
        ),
        "median_latency_seconds": (
            statistics.median(latencies_seconds) if latencies_seconds else None
        ),
        "alerts_per_day": alerts_per_day or {},
    }


def _v1_fp_fn_breakdown() -> list[dict]:
    return [
        {
            "kind": "FP",
            "scenario": "S06_low_battery",
            "alert_id": "S06_low_battery:low_battery:2026-03-11T06:30:00",
            "time": "2026-03-11T06:30:00",
            "component": "sim.scenario_runner battery timeline; reasoning.rules low-battery rule",
            "cause": "The stepwise telemetry held 27% through 06:29:50, then changed to 23% at 06:30, after the registered window.",
        },
        {
            "kind": "FN",
            "scenario": "S06_low_battery",
            "alert_id": "missing expected low_battery alert",
            "time": "2026-03-11T06:20:00..06:25:00",
            "component": "sim.scenario_runner battery timeline",
            "cause": "No generated battery sample fell below 25% inside the expected window.",
        },
        {
            "kind": "FP",
            "scenario": "S07_gps_drift",
            "alert_id": "S07_gps_drift:telemetry_unreliable:2026-03-12T10:00:00",
            "time": "2026-03-12T10:00:00",
            "component": "sim.scenario_runner GPS-drift modifier",
            "cause": "The 40 m drift setting forced HDOP to 5 from elapsed second zero.",
        },
        {
            "kind": "FN",
            "scenario": "S07_gps_drift",
            "alert_id": "missing expected telemetry_unreliable alert",
            "time": "2026-03-12T10:10:00..10:20:00",
            "component": "sim.scenario_runner GPS-drift modifier and TrackAProcessor transition check",
            "cause": "The transition alert was consumed at 10:00, so no new alert was produced inside the registered window.",
        },
    ]


def _scenario_timing_evidence(database: FrameDatabase) -> dict:
    def samples(scope: str, times: list[str]) -> list[dict]:
        rows = database.connection.execute(
            """
            SELECT frame_id, ts, telemetry_json FROM frames
            WHERE frame_id LIKE ? ORDER BY ts
            """,
            (f"{scope}:%",),
        ).fetchall()
        by_ts = {row["ts"]: row for row in rows}
        result = []
        for ts in times:
            row = by_ts.get(ts)
            if row is not None:
                telemetry = json.loads(row["telemetry_json"])
                result.append(
                    {
                        "frame_id": row["frame_id"],
                        "ts": row["ts"],
                        "battery": telemetry.get("battery"),
                        "gps_hdop": telemetry.get("gps_hdop"),
                    }
                )
        return result

    s06_rows = database.connection.execute(
        """
        SELECT frame_id, ts, telemetry_json FROM frames
        WHERE frame_id LIKE 'S06_low_battery:%' ORDER BY ts
        """
    ).fetchall()
    s06_first_low = next(
        (
            {
                "frame_id": row["frame_id"],
                "ts": row["ts"],
                "battery": json.loads(row["telemetry_json"]).get("battery"),
            }
            for row in s06_rows
            if json.loads(row["telemetry_json"]).get("battery", 100) < 25
        ),
        None,
    )
    s07_rows = database.connection.execute(
        """
        SELECT frame_id, ts, telemetry_json FROM frames
        WHERE frame_id LIKE 'S07_gps_drift:%' ORDER BY ts
        """
    ).fetchall()
    s07_first_drift = next(
        (
            {
                "frame_id": row["frame_id"],
                "ts": row["ts"],
                "gps_hdop": json.loads(row["telemetry_json"]).get("gps_hdop"),
            }
            for row in s07_rows
            if json.loads(row["telemetry_json"]).get("gps_hdop", 0) >= 5
        ),
        None,
    )
    return {
        "S06_low_battery": {
            "ground_truth_window": ["2026-03-11T06:20:00", "2026-03-11T06:25:00"],
            "samples": samples(
                "S06_low_battery",
                [
                    "2026-03-11T06:20:00",
                    "2026-03-11T06:25:00",
                    "2026-03-11T06:25:10",
                    "2026-03-11T06:30:00",
                ],
            ),
            "first_below_25_pct": s06_first_low,
            "ground_truth_window_edited": False,
        },
        "S07_gps_drift": {
            "ground_truth_window": ["2026-03-12T10:10:00", "2026-03-12T10:20:00"],
            "samples": samples(
                "S07_gps_drift",
                [
                    "2026-03-12T10:00:00",
                    "2026-03-12T10:10:00",
                    "2026-03-12T10:14:50",
                    "2026-03-12T10:15:00",
                    "2026-03-12T10:20:00",
                ],
            ),
            "first_hdop_at_least_5": s07_first_drift,
            "ground_truth_window_edited": False,
        },
    }


def _write_timing_adr(evidence: dict, path: Path) -> None:
    s06 = evidence["S06_low_battery"]
    s07 = evidence["S07_gps_drift"]
    s06_crossing = s06["first_below_25_pct"]
    s07_onset = s07["first_hdop_at_least_5"]
    text = "\n".join(
        [
            "# ADR draft: simulated telemetry event timing",
            "",
            "- Status: Draft",
            "- Scope: Track A simulator fixtures S06 and S07",
            "- Ground-truth windows changed: No",
            "",
            "## Evidence",
            "",
            f"- S06 registered window: `{s06['ground_truth_window'][0]}..{s06['ground_truth_window'][1]}`.",
            "- Before this pass, the stepwise timeline held battery at 27% at 06:20 and 06:25, then jumped to 23% at 06:30.",
            "- The generator now linearly interpolates the declared 10-minute samples: 27% at 06:20, 25% at 06:25, and the first sampled value below 25% at "
            f"`{s06_crossing['ts']}` ({s06_crossing['battery']}%). This is 10 seconds after the current window end.",
            f"- S07 registered window: `{s07['ground_truth_window'][0]}..{s07['ground_truth_window'][1]}`.",
            "- Before this pass, the 40 m drift modifier forced HDOP >= 5 from elapsed second zero (10:00). The fixture now sets drift onset at elapsed 900 seconds.",
            f"- The first generated HDOP >= 5 is `{s07_onset['ts']}` (frame `{s07_onset['frame_id']}`), inside the unchanged window.",
            "",
            "## Proposal",
            "",
            "- Treat battery timeline values as samples 600 seconds apart and linearly interpolate between them.",
            "- Require an explicit `gps_drift_start_s` for injected GPS drift rather than applying drift from frame zero.",
            "- Keep both ground-truth windows unchanged until the owner decides whether S06's 10-second sampling-boundary miss warrants a wider window or a different expected event time.",
            "",
            "## Consequences",
            "",
            "- S07 now evaluates the intended onset inside its registered window.",
            "- S06 remains an honest 1-FP/1-FN boundary case under the strict `<25%` rule and 10-second frame cadence; this ADR does not change alert thresholds.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_markdown(report: dict, path: Path) -> None:
    lines = [
        "# Track A simulated evaluation (A3)",
        "",
        f"- Seed: `{report['seed']}`",
        f"- Frames processed: {report['processed_frames']}",
        f"- History events processed: {report['history_events']}",
        f"- Database: `{report['database']['path']}`",
        "",
        "## P4-P6 call-path audit",
        "",
        "| Component | Status | Implementation | `process_frame` / stream call |",
        "|---|---|---|---|",
    ]
    for row in report["audit"]:
        lines.append(
            f"| {row['component']} | {row['status']} | {row['implementation']} | "
            f"{row['call_path']} |"
        )
    lines.extend(
        [
            "",
            "## Scenario evaluation",
            "",
            "| Scenario | Expected alert | Fired | TP | FP | FN | Latency (frames) | Latency (sim s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["scenario_evaluation"]:
        latency_frames = row["alert_latency_frames"]
        latency_seconds = row["alert_latency_seconds"]
        lines.append(
            "| {scenario} | {expected} | {fired} | {tp} | {fp} | {fn} | {frames} | {seconds} |".format(
                scenario=row["scenario"],
                expected="yes" if row["expected_alert"] else "no",
                fired="yes" if row["fired"] else "no",
                tp=row["tp"],
                fp=row["fp"],
                fn=row["fn"],
                frames="—" if latency_frames is None else latency_frames,
                seconds="—" if latency_seconds is None else latency_seconds,
            )
        )
    lines.extend(
        [
            "",
            "## Before/after comparison",
            "",
            "| Run | TP | FP | FN | Median matched latency (frames / sim s) | S01 alerts/day | History alerts/day |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    comparison = report.get("comparison")
    if comparison:
        for label, key in (("v1", "before"), ("v2", "after")):
            metrics = comparison[key]
            latency = (
                "—"
                if metrics["median_latency_frames"] is None
                else f"{metrics['median_latency_frames']} / {metrics['median_latency_seconds']}"
            )
            lines.append(
                f"| {label} | {metrics['tp']} | {metrics['fp']} | {metrics['fn']} | "
                f"{latency} | {metrics['alerts_per_day'].get('S01', '—')} | "
                f"{metrics['alerts_per_day'].get('history', '—')} |"
            )
        lines.extend(
            [
                "",
                "| Scenario | v1 TP/FP/FN | v1 latency (frames / sim s) | v2 TP/FP/FN | v2 latency (frames / sim s) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in comparison["per_scenario"]:
            lines.append(
                f"| {row['scenario']} | {row['before']['tp']}/{row['before']['fp']}/{row['before']['fn']} | "
                f"{row['before']['latency']} | {row['after']['tp']}/{row['after']['fp']}/{row['after']['fn']} | "
                f"{row['after']['latency']} |"
            )
    else:
        lines.append("| No v1 report found for comparison. | — | — | — | — | — | — |")
    lines.extend(
        [
            "",
            "## v1 FP/FN breakdown (pre-fix evidence)",
            "",
            "| Type | Scenario | Alert ID / missing expected alert | Time | Responsible component | Cause |",
            "|---|---|---|---|---|---|",
        ]
    )
    for item in report.get("v1_fp_fn_breakdown", []):
        lines.append(
            f"| {item['kind']} | {item['scenario']} | {item['alert_id']} | "
            f"{item['time']} | {item['component']} | {item['cause']} |"
        )
    lines.extend(
        [
            "",
            "## Persisted output",
            "",
            f"- Entities: {report['database']['entities']}",
            f"- Visits: {report['database']['visits']}",
            f"- Alerts: {report['database']['alerts']}",
            f"- Dossiers: {report['database']['dossiers_written']}",
            f"- Episodes: {report['database']['episodes_written']}",
            f"- Alerts per day (S01): {report['alerts_per_day']['S01']}",
            f"- Alerts per day (14-day history): {report['alerts_per_day']['history']}",
            "",
            "## Keyframe trigger profile",
            "",
            "v1 used a combined object/zone tuple trigger. Active trigger counts overlap; "
            "the separate profile distinguishes object-set from zone changes.",
            "",
            "| Trigger | v1 combined gate | v2 separate gate |",
            "|---|---:|---:|",
        ]
    )
    sweep = report["keyframe_sweep"]
    legacy_counts = sweep.get("legacy_v1_trigger_counts", {})
    current_counts = sweep["baseline_trigger_counts"]
    for trigger in sorted(set(legacy_counts) | set(current_counts)):
        lines.append(
            f"| {trigger} | {legacy_counts.get(trigger, 0)} | "
            f"{current_counts.get(trigger, 0)} |"
        )
    lines.extend(
        [
            "",
            "## Tau sweep",
            "",
            "| Tau | Keyframes | Index bytes | Event recall | Build time (s) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for item in sweep["tau_sweep"]:
        lines.append(
            f"| {item['tau']} | {item['keyframes']} | {item['index_size_bytes']} | "
            f"{item['ground_truth_event_recall_after_gating']:.0%} | {item['build_time_seconds']} |"
        )
    lines.extend(
        [
            "",
            "The full-gate counts are flat because every embedding-distance candidate also "
            "coincides with a set, zone, or gap trigger. The controlled tau-only ablation "
            "below holds those triggers off; it demonstrates tau sensitivity, not production behavior.",
            "",
            "| Tau-only tau | Keyframes | Index bytes | Event recall | Build time (s) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for item in sweep["tau_only_sweep"]:
        lines.append(
            f"| {item['tau']} | {item['keyframes']} | {item['index_size_bytes']} | "
            f"{item['ground_truth_event_recall_after_gating']:.0%} | {item['build_time_seconds']} |"
        )
    lines.extend(
        [
            "",
            "## max_gap_s sweep",
            "",
            "| max_gap_s | Keyframes | Index bytes | Event recall | Build time (s) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for item in sweep["max_gap_s_sweep"]:
        lines.append(
            f"| {item['max_gap_s']} | {item['keyframes']} | {item['index_size_bytes']} | "
            f"{item['ground_truth_event_recall_after_gating']:.0%} | {item['build_time_seconds']} |"
        )
    lines.extend(
        [
            "",
            "Chart: [keyframe_sweep.svg](./keyframe_sweep.svg). Detailed measurements: "
            "[keyframe_sweep.json](./keyframe_sweep.json).",
            "",
            "## S06/S07 timing audit",
            "",
        ]
    )
    for scenario, evidence in report["scenario_timing_evidence"].items():
        event = (
            evidence.get("first_below_25_pct")
            or evidence.get("first_hdop_at_least_5")
        )
        lines.append(
            f"- **{scenario}**; unchanged ground-truth window "
            f"`{evidence['ground_truth_window'][0]}..{evidence['ground_truth_window'][1]}`; "
            f"first threshold sample `{event}`."
        )
        lines.append(
            "  Samples: "
            + ", ".join(
                f"{sample['ts']} (battery={sample['battery']}, HDOP={sample['gps_hdop']})"
                for sample in evidence["samples"]
            )
        )
    lines.extend(
        [
            "",
            "ADR draft: [adr-s06-s07-timing-draft.md](./adr-s06-s07-timing-draft.md).",
        ]
    )
    failures = [
        row for row in report["scenario_evaluation"] if row["failure_reason"]
    ]
    lines.extend(["", "## Failures and causes", ""])
    lines.extend(
        f"- **{row['scenario']}**: {row['failure_reason']}" for row in failures
    )
    if not failures:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Required checks",
            "",
            f"- S10 one entity/two visits: `{report['required_checks']['s10_one_entity_two_visits']}`",
            f"- S10 requested log line: `{report['required_checks']['s10_log_line']}`",
            f"- S02 restricted-person alert at onset: "
            f"`{report['required_checks']['s02_restricted_person_at_onset']}`",
            f"- S02 loitering alert: `{report['required_checks']['s02_loitering']}`",
            f"- S02 event-onset delay (sim s): "
            f"`{report['required_checks']['s02_latency_from_event_start_seconds']}`",
            f"- S05 cat does not alert: `{report['required_checks']['s05_no_alert']}`",
            f"- S09 intruder alert and injection event: `{report['required_checks']['s09_intruder_and_injection']}`",
            "",
            f"Example dossier: `{report['example_dossier']}`",
            "",
            "## [USER-OWNED] decisions",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["user_owned_decisions"])
    lines.extend(
        [
            "",
            "Vector build timings are measured local wall-clock durations. Keyframe trigger "
            "counts may overlap. The recall denominator includes all expected alert events; "
            "an event is retained when its matched alert frame is kept as a keyframe.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_track_a_eval(
    database_path: str | Path = "data/corvus.db",
    history_path: str | Path = "data/history.jsonl",
    json_path: str | Path = "results/track_a_eval.json",
    markdown_path: str | Path = "results/track_a_eval.md",
    ungated_vector_path: str | Path = "results/track_a_vectors_ungated.jsonl",
    seed: int = 42,
    root: str | Path = ROOT,
) -> dict:
    """Rebuild Track A state, stream every scenario/history event, and measure results."""
    root_path = Path(root).resolve()
    default_config = yaml.safe_load(
        (root_path / "config" / "default.yaml").read_text(encoding="utf-8")
    )
    loiter_dwell_s = float(
        default_config.get("rules", {}).get("loiter_dwell_s", 300)
    )

    def resolve(value: str | Path) -> Path:
        path = Path(value)
        return path.resolve() if path.is_absolute() else (root_path / path).resolve()

    target_database = resolve(database_path)
    history_file = resolve(history_path)
    output_json = resolve(json_path)
    output_markdown = resolve(markdown_path)
    ungated_path = resolve(ungated_vector_path)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    target_database.parent.mkdir(parents=True, exist_ok=True)
    output_vector = resolve("data/corvus_vectors.jsonl")
    v1_json_path = root_path / "results" / "track_a_eval.json"
    baseline_report = None
    if v1_json_path.is_file() and v1_json_path.resolve() != output_json:
        baseline_report = json.loads(v1_json_path.read_text(encoding="utf-8"))
    existing_sweep_path = root_path / "results" / "keyframe_sweep.json"
    previous_sweep = (
        json.loads(existing_sweep_path.read_text(encoding="utf-8"))
        if existing_sweep_path.is_file()
        else None
    )
    if (
        baseline_report
        and previous_sweep
        and previous_sweep.get("legacy_v1_trigger_counts")
    ):
        legacy_v1_profile = {
            "tau": DEFAULT_TAU,
            "max_gap_s": DEFAULT_MAX_GAP_S,
            "trigger_counts": previous_sweep["legacy_v1_trigger_counts"],
            "old_tau_counts": previous_sweep.get("legacy_v1_tau_counts", []),
            "frames_considered": baseline_report["processed_frames"],
            "source": str(existing_sweep_path),
        }
    else:
        legacy_v1_profile = _existing_legacy_gate_profile(
            target_database,
            HashEmbedder(),
        )
    with tempfile.NamedTemporaryFile(
        prefix=".corvus-track-a-",
        suffix=".db",
        dir=target_database.parent,
        delete=False,
    ) as handle:
        build_database_path = Path(handle.name)
    build_database_path.unlink(missing_ok=True)

    history_events = [
        HistoryEvent.model_validate_json(line)
        for line in history_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    habits = HabitModel()
    habits.learn(
        [
            {
                "actor_type": event.actor_type,
                "attributes": event.attributes,
                "zone": event.zone,
                "hour": event.ts.hour,
            }
            for event in history_events
        ]
    )
    database = FrameDatabase(build_database_path)
    processor = TrackAProcessor(
        database,
        habits,
        output_json.parent / "dossiers",
        seed=seed,
        loiter_dwell_s=loiter_dwell_s,
    )
    scenario_configs: dict[str, dict] = {}
    scenario_frame_counts: dict[str, int] = {}
    expected_for_sweep: dict[str, list[dict]] = {}
    processed_frames = 0
    try:
        for index, event in enumerate(history_events):
            frame = _history_frame(event, index, root_path)
            processor.process_frame(
                frame,
                scope="history",
                frame_index=index,
                seed=seed,
                miss_rate=0,
                attribute_error_rate=0,
            )
            processed_frames += 1

        for scenario_path in sorted((root_path / "scenarios").glob("S*.yaml")):
            config = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
            scope = config["id"]
            sidecar = root_path / "data" / "scenarios" / scope / "frames.jsonl"
            frames = run_scenario(scenario_path, sidecar.parent)
            scenario_configs[scope] = config
            scenario_frame_counts[scope] = len(frames)
            scenario_start = datetime.fromisoformat(config["start"])
            for expected_alert in config["ground_truth"].get("alerts", []):
                window = expected_alert.get("window")
                if not window:
                    continue
                window_start = _scenario_time(scenario_start, window[0])
                window_end = _scenario_time(scenario_start, window[1])
                start_frame = next(
                    (
                        frame_index
                        for frame_index, frame in enumerate(frames)
                        if frame.ts >= window_start
                    ),
                    len(frames),
                )
                expected_for_sweep.setdefault(scope, []).append(
                    {
                        "type": expected_alert["type"],
                        "zone": expected_alert["zone"],
                        "window_start_ts": window_start.isoformat(),
                        "window_end_ts": window_end.isoformat(),
                        "window_start_frame": start_frame,
                    }
                )

            noise = config.get("noise", {})
            for frame_index, frame in enumerate(frames):
                frame.frame_id = f"{scope}:{frame.frame_id}"
                frame.image = str(
                    Path("data")
                    / "scenarios"
                    / scope
                    / frame.image
                )
                processor.process_frame(
                    frame,
                    scope=scope,
                    frame_index=frame_index,
                    seed=int(config.get("seed", seed)),
                    miss_rate=float(noise.get("vlm_miss_rate", 0.10)),
                    attribute_error_rate=float(noise.get("vlm_attribute_error_rate", 0.08)),
                )
                processed_frames += 1

        processor.consolidate()
        database.connection.commit()

        frame_rows = [
            dict(row)
            for row in database.connection.execute(
                """
                SELECT frame_id, ts, caption, zone, is_keyframe, scene_graph_json
                FROM frames ORDER BY ts, frame_id
                """
            ).fetchall()
        ]
        matcher = AlertMatcher()
        evaluation: list[dict] = []
        for scope, config in scenario_configs.items():
            predictions = processor.predictions.get(scope, [])
            expected_items = expected_for_sweep.get(scope, [])
            matches = matcher.match(predictions, expected_items)
            tp = sum(match.matched for match in matches)
            fp = len(predictions) - tp
            fn = len(expected_items) - tp
            fired = bool(predictions)
            latency_match = next((match for match in matches if match.matched), None)
            match_details = [
                {
                    "expected_type": expected["type"],
                    "matched": match.matched,
                    "prediction_frame_id": match.prediction_frame_id,
                    "latency_frames": match.latency_frames,
                    "latency_seconds": match.latency_seconds,
                }
                for expected, match in zip(expected_items, matches)
            ]
            failure_reason = ""
            if fn:
                expected_type = next(
                    (
                        item["type"]
                        for item, match in zip(expected_items, matches)
                        if not match.matched
                    ),
                    "unknown",
                )
                if expected_type == "telemetry_dropout":
                    failure_reason = (
                        "Sensor-dropout ground truth had no missing-telemetry frames in its "
                        "fixture; inspect the scenario generator."
                    )
                elif expected_type == "low_battery":
                    failure_reason = (
                        "The generated battery timeline crossed below 25% outside the "
                        "pre-registered alert window."
                    )
                elif expected_type == "telemetry_unreliable":
                    failure_reason = (
                        "The generated HDOP was already unreliable before the pre-registered "
                        "window, so the transition alert fell outside it."
                    )
                else:
                    failure_reason = (
                        f"No in-window {expected_type} prediction from the configured "
                        "perception/reasoning path."
                    )
            if fp and not failure_reason:
                failure_reason = (
                    f"{fp} extra alert(s) were emitted outside the expected alert set/window."
                )
            evaluation.append(
                {
                    "scenario": scope,
                    "expected_alert": bool(expected_items),
                    "fired": fired,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "alert_latency_frames": (
                        latency_match.latency_frames if latency_match else None
                    ),
                    "alert_latency_seconds": (
                        latency_match.latency_seconds if latency_match else None
                    ),
                    "alerts": [
                        prediction.model_dump()
                        for prediction in predictions
                    ],
                    "match_details": match_details,
                    "failure_reason": failure_reason,
                }
            )

        severity_counts = dict(
            database.connection.execute(
                "SELECT severity, COUNT(*) FROM alerts GROUP BY severity ORDER BY severity"
            ).fetchall()
        )
        scenario_alert_counts: dict[str, int] = Counter(
            alert["frame_id"].split(":", 1)[0]
            for alert in database.connection.execute(
                "SELECT frame_id FROM alerts"
            ).fetchall()
        )
        entity_count = database.connection.execute(
            "SELECT COUNT(*) FROM entities"
        ).fetchone()[0]
        visit_count = database.connection.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT entity_id, visit_number FROM entity_observations
                GROUP BY entity_id, visit_number
            )
            """
        ).fetchone()[0]
        alert_count = database.connection.execute(
            "SELECT COUNT(*) FROM alerts"
        ).fetchone()[0]
        dossier_count = database.connection.execute(
            "SELECT COUNT(*) FROM dossiers"
        ).fetchone()[0]
        episode_count = database.connection.execute(
            "SELECT COUNT(*) FROM episodes"
        ).fetchone()[0]
        entity_observation_rows = database.connection.execute(
            "SELECT COUNT(*) FROM entity_observations"
        ).fetchone()[0]
        injection_events = database.connection.execute(
            "SELECT COUNT(*) FROM processing_events WHERE event_type='INJECTION_ATTEMPT'"
        ).fetchone()[0]
        s10_rows = database.connection.execute(
            """
            SELECT entity_id, visit_count FROM entities
            WHERE entity_id LIKE 'S10_two_visits_truck:%'
              AND cls='truck'
              AND attributes_json LIKE '%F150%'
            """
        ).fetchall()
        s10_entity = next(
            (
                row
                for row in s10_rows
                if row["visit_count"] == 2
            ),
            None,
        )
        s10_log_line = "Blue Ford F150 spotted at garage, 12:00."
        s10_log_present = any(s10_log_line in line for line in processor.log_lines)
        s02_alerts = [
            item
            for item in processor.predictions.get("S02_midnight_loiter", [])
            if item.alert_type == "loitering" and item.zone == "main_gate"
        ]
        s02_restricted_alerts = [
            item
            for item in processor.predictions.get("S02_midnight_loiter", [])
            if item.alert_type == "R_RESTRICTED_PERSON" and item.zone == "main_gate"
        ]
        s02_onset_expected = next(
            item
            for item in scenario_configs["S02_midnight_loiter"]["ground_truth"]["alerts"]
            if item["type"] == "R_RESTRICTED_PERSON"
        )
        s02_window_start = _scenario_time(
            datetime.fromisoformat(scenario_configs["S02_midnight_loiter"]["start"]),
            s02_onset_expected["window"][0],
        )
        s02_latency = (
            (
                datetime.fromisoformat(s02_alerts[0].ts) - s02_window_start
            ).total_seconds()
            if s02_alerts
            else None
        )
        s05_alerts = processor.predictions.get("S05_cat_at_night", [])
        s09_alerts = [
            item
            for item in processor.predictions.get("S09_prompt_injection", [])
            if item.alert_type == "perimeter_person"
        ]
        timing_evidence = _scenario_timing_evidence(database)

        expected_event_count = sum(len(items) for items in expected_for_sweep.values())
        alerts_s01 = scenario_alert_counts.get("S01_normal_day", 0)
        alerts_history = scenario_alert_counts.get("history", 0)
        s01_days = scenario_configs["S01_normal_day"]["duration_min"] / 1440
        report: dict = {
            "seed": seed,
            "audit": [
                {
                    "component": "P4 entity tracking",
                    "status": "DONE",
                    "implementation": "memory/entities.py; app/track_a.py",
                    "call_path": "TrackAProcessor.process_frame calls EntityTracker.observe and persists entity observations.",
                },
                {
                    "component": "P5 rules and telemetry checks",
                    "status": "DONE",
                    "implementation": "reasoning/rules.py; app/track_a.py",
                    "call_path": "process_frame evaluates actor, battery, GPS-quality, and telemetry-gap candidates.",
                },
                {
                    "component": "P5 habits",
                    "status": "DONE",
                    "implementation": "reasoning/habits.py",
                    "call_path": "History events train HabitModel before the stream; the model is used by process_frame.",
                },
                {
                    "component": "P5 hypothesis board",
                    "status": "DONE",
                    "implementation": "reasoning/hypotheses.py",
                    "call_path": "process_frame observes repeated main-gate approach/retreat evidence.",
                },
                {
                    "component": "P5 surprise scoring",
                    "status": "DONE",
                    "implementation": "reasoning/surprise.py",
                    "call_path": "process_frame scores new truck visits against the trained habits.",
                },
                {
                    "component": "P5 skeptic",
                    "status": "DONE",
                    "implementation": "reasoning/skeptic.py",
                    "call_path": "process_frame checks candidates before accepting alerts.",
                },
                {
                    "component": "P5 dedupe",
                    "status": "DONE",
                    "implementation": "reasoning/dedupe.py",
                    "call_path": "process_frame applies alert cooldown/deduplication before persistence.",
                },
                {
                    "component": "P5 active perception",
                    "status": "DONE",
                    "implementation": "reasoning/active_perception.py",
                    "call_path": "process_frame requests a view recommendation for each detection.",
                },
                {
                    "component": "P5 dossier",
                    "status": "DONE",
                    "implementation": "reasoning/dossier.py",
                    "call_path": "process_frame builds and persists a dossier for each accepted alert.",
                },
                {
                    "component": "P6 consolidation",
                    "status": "DONE",
                    "implementation": "memory/consolidation.py",
                    "call_path": "Not called directly by process_frame; the post-stream pass consolidates collected MemoryEvents.",
                },
                {
                    "component": "P6 summaries",
                    "status": "DONE",
                    "implementation": "memory/summary.py",
                    "call_path": "Not called directly by process_frame; the post-stream pass writes hourly, daily, and period summaries.",
                },
            ],
            "processed_frames": processed_frames,
            "history_events": len(history_events),
            "scenario_frame_counts": scenario_frame_counts,
            "scenario_evaluation": evaluation,
            "database": {
                "path": str(target_database),
                "frames": len(frame_rows),
                "entities": entity_count,
                "entity_observations": entity_observation_rows,
                "visits": visit_count,
                "alerts": alert_count,
                "alerts_by_severity": severity_counts,
                "alerts_by_scenario": dict(scenario_alert_counts),
                "dossiers_written": dossier_count,
                "episodes_written": episode_count,
                "injection_attempt_events": injection_events,
            },
            "alerts_per_day": {
                "S01": round(alerts_s01 / s01_days, 4),
                "history": round(alerts_history / 14, 4),
            },
            "required_checks": {
                "s10_one_entity_two_visits": len(s10_rows) == 1 and s10_entity is not None,
                "s10_log_line": s10_log_present,
                "s02_restricted_person_at_onset": any(
                    datetime.fromisoformat(item.ts) == s02_window_start
                    for item in s02_restricted_alerts
                ),
                "s02_restricted_person_timestamps": [
                    item.ts for item in s02_restricted_alerts
                ],
                "s02_loitering": bool(s02_alerts),
                "s02_alert_timestamps": [item.ts for item in s02_alerts],
                "s02_latency_from_event_start_seconds": s02_latency,
                "s02_loitering_fires_at_event_onset": (
                    s02_latency is not None and s02_latency <= 60
                ),
                "s05_no_alert": not s05_alerts,
                "s09_intruder_and_injection": bool(s09_alerts) and injection_events > 0,
                "s09_alert_timestamps": [item.ts for item in s09_alerts],
            },
            "user_owned_decisions": [
                "[USER-OWNED] S02 loiter escalation dwell remains 300 seconds: the immediate restricted-person alert fires at first sighting; loitering escalates at 00:06. Keep or change the 300-second dwell based on the desired sensitivity.",
                "[USER-OWNED] S06 first sampled battery below 25% is at 06:25:10, 10 seconds after the unchanged 06:20-06:25 window. Decide whether that window is inclusive at the crossing or should allow for 10-second sampling; no ground-truth window was changed.",
            ],
            "scenario_timing_evidence": timing_evidence,
            "v1_fp_fn_breakdown": _v1_fp_fn_breakdown() if baseline_report else [],
            "legacy_v1_gate_profile": legacy_v1_profile,
            "example_dossier": None,
            "log_lines": processor.log_lines,
            "active_perception_calls": processor.active_perception_calls,
            "ground_truth_alert_events": expected_event_count,
        }
        example_dossier = database.connection.execute(
            "SELECT path FROM dossiers ORDER BY alert_id LIMIT 1"
        ).fetchone()
        report["example_dossier"] = example_dossier["path"] if example_dossier else None

        gated_rows = [
            row for row in frame_rows if row["is_keyframe"]
        ]
        gated_index_tmp = output_vector.with_name(output_vector.name + ".build")
        gated_stats = _build_vector_file(
            gated_rows,
            gated_index_tmp,
            processor.embedder,
        )
        ungated_stats = _build_vector_file(
            frame_rows,
            ungated_path,
            processor.embedder,
        )
        report["vector_indexes"] = {
            "gated": {
                **gated_stats,
                "path": str(output_vector),
            },
            "ungated": ungated_stats,
        }
        sweep_data = _keyframe_sweep(
            frame_rows,
            processor.predictions,
            expected_for_sweep,
            output_json.parent,
            processor.embedder,
        )
        if legacy_v1_profile:
            sweep_data["legacy_v1_trigger_counts"] = legacy_v1_profile["trigger_counts"]
            sweep_data["legacy_v1_tau_counts"] = legacy_v1_profile["old_tau_counts"]
        if baseline_report:
            sweep_data["v1_report_tau_sweep"] = baseline_report.get(
                "keyframe_tau_sweep", []
            )
        report["keyframe_sweep"] = sweep_data
        report["keyframe_tau_sweep"] = sweep_data["tau_sweep"]
        report["keyframe_max_gap_s_sweep"] = sweep_data["max_gap_s_sweep"]

        current_alerts_per_day = {
            "S01": round(alerts_s01 / s01_days, 4),
            "history": round(alerts_history / 14, 4),
        }
        after_metrics = _evaluation_metrics(evaluation, current_alerts_per_day)
        if baseline_report:
            before_metrics = _evaluation_metrics(
                baseline_report["scenario_evaluation"],
                baseline_report.get("alerts_per_day", {}),
            )
            previous_by_scenario = {
                row["scenario"]: row
                for row in baseline_report["scenario_evaluation"]
            }
            current_by_scenario = {row["scenario"]: row for row in evaluation}

            def scenario_result(row: dict | None) -> dict:
                if row is None:
                    return {"tp": 0, "fp": 0, "fn": 0, "latency": "—"}
                details = row.get("match_details", [])
                matched = [item for item in details if item["matched"]]
                if not matched and row.get("tp") and row["alert_latency_frames"] is not None:
                    matched = [
                        {
                            "latency_frames": row["alert_latency_frames"],
                            "latency_seconds": row["alert_latency_seconds"],
                        }
                    ]
                latency = (
                    ", ".join(
                        f"{item['latency_frames']} / {item['latency_seconds']}"
                        for item in matched
                    )
                    if matched
                    else "—"
                )
                return {
                    "tp": row["tp"],
                    "fp": row["fp"],
                    "fn": row["fn"],
                    "latency": latency,
                }

            comparison_scenarios = [
                {
                    "scenario": scope,
                    "before": scenario_result(previous_by_scenario.get(scope)),
                    "after": scenario_result(current_by_scenario.get(scope)),
                }
                for scope in sorted(set(previous_by_scenario) | set(current_by_scenario))
            ]
            report["comparison"] = {
                "before": before_metrics,
                "after": after_metrics,
                "per_scenario": comparison_scenarios,
                "v1_report": str(v1_json_path),
            }
        else:
            report["comparison"] = None
        database.close()
        os.replace(build_database_path, target_database)
        os.replace(gated_index_tmp, output_vector)

    except Exception:
        database.close()
        build_database_path.unlink(missing_ok=True)
        raise

    sweep_json_path = output_json.parent / "keyframe_sweep.json"
    sweep_chart_path = output_json.parent / "keyframe_sweep.svg"
    adr_path = output_json.parent / "adr-s06-s07-timing-draft.md"
    sweep_json_path.write_text(
        json.dumps(report["keyframe_sweep"], indent=2),
        encoding="utf-8",
    )
    sweep_chart_path.write_text(
        _render_keyframe_sweep_chart(report["keyframe_sweep"]),
        encoding="utf-8",
    )
    _write_timing_adr(report["scenario_timing_evidence"], adr_path)
    report["keyframe_sweep_artifacts"] = {
        "json": str(sweep_json_path),
        "chart": str(sweep_chart_path),
    }
    report["adr_draft_path"] = str(adr_path)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown(report, output_markdown)
    return report
