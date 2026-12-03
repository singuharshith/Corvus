"""SQLite frame index with FTS5 and exact metadata fields.

Purpose: persist all frame metadata and scene objects.
Inputs: FrameInput plus SceneGraph.
Outputs: queryable SQLite database.
"""

import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from perception.schema import SceneGraph
from sim.schema import FrameInput


PROVENANCE_VALUES = {
    "sim_mock",
    "sim_telemetry",
    "real_detector",
    "real_vlm",
    "real_llm",
}


class FrameDatabase:
    """Small SQLite database for frame-level recall."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id TEXT PRIMARY KEY,
                ts TEXT NOT NULL,
                image TEXT NOT NULL,
                caption TEXT NOT NULL,
                zone TEXT,
                zone_confidence REAL NOT NULL DEFAULT 1.0,
                keyframe INTEGER NOT NULL DEFAULT 0,
                is_keyframe INTEGER NOT NULL DEFAULT 0,
                key_ref TEXT,
                telemetry_json TEXT NOT NULL DEFAULT '{}',
                scene_graph_json TEXT NOT NULL DEFAULT '{}',
                provenance TEXT NOT NULL DEFAULT 'sim_mock',
                assumed_wallclock INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS objects (
                frame_id TEXT NOT NULL,
                cls TEXT NOT NULL,
                attributes TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL NOT NULL,
                zone TEXT,
                provenance TEXT NOT NULL DEFAULT 'sim_mock',
                FOREIGN KEY(frame_id) REFERENCES frames(frame_id)
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                frame_id UNINDEXED,
                caption
            );
            CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
            CREATE INDEX IF NOT EXISTS idx_objects_cls ON objects(cls);
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                zone TEXT NOT NULL,
                ts TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                detail TEXT NOT NULL,
                provenance TEXT NOT NULL DEFAULT 'sim_mock'
            );
            CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);
            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT PRIMARY KEY,
                cls TEXT NOT NULL,
                attributes_json TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                visit_count INTEGER NOT NULL,
                observation_count INTEGER NOT NULL DEFAULT 1,
                provenance TEXT NOT NULL DEFAULT 'sim_mock'
            );
            CREATE TABLE IF NOT EXISTS entity_observations (
                entity_id TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                track_id TEXT NOT NULL,
                ts TEXT NOT NULL,
                zone TEXT NOT NULL,
                visit_number INTEGER NOT NULL,
                provenance TEXT NOT NULL DEFAULT 'sim_mock',
                PRIMARY KEY(entity_id, frame_id, track_id),
                FOREIGN KEY(frame_id) REFERENCES frames(frame_id)
            );
            CREATE INDEX IF NOT EXISTS idx_entity_observations_entity
                ON entity_observations(entity_id, ts);
            CREATE TABLE IF NOT EXISTS processing_events (
                event_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                scope TEXT NOT NULL,
                ts TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                details_json TEXT NOT NULL,
                provenance TEXT NOT NULL DEFAULT 'sim_mock'
            );
            CREATE INDEX IF NOT EXISTS idx_processing_events_scope_ts
                ON processing_events(scope, ts);
            CREATE TABLE IF NOT EXISTS dossiers (
                dossier_id TEXT PRIMARY KEY,
                alert_id TEXT NOT NULL UNIQUE,
                path TEXT NOT NULL,
                data_json TEXT NOT NULL,
                provenance TEXT NOT NULL DEFAULT 'sim_mock'
            );
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                kind TEXT NOT NULL,
                start_ts TEXT NOT NULL,
                end_ts TEXT NOT NULL,
                event_count INTEGER NOT NULL,
                summary TEXT NOT NULL,
                provenance TEXT NOT NULL DEFAULT 'sim_mock'
            );
            CREATE INDEX IF NOT EXISTS idx_episodes_scope_start
                ON episodes(scope, start_ts);
            CREATE TABLE IF NOT EXISTS agent_interactions (
                interaction_id TEXT PRIMARY KEY,
                ts TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                tool_used TEXT,
                provenance TEXT NOT NULL DEFAULT 'sim_mock'
            );
            CREATE INDEX IF NOT EXISTS idx_agent_interactions_ts
                ON agent_interactions(ts);
            """
        )
        self._ensure_frame_column("is_keyframe", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_frame_column("key_ref", "TEXT")
        self._ensure_frame_column("telemetry_json", "TEXT NOT NULL DEFAULT '{}'")
        self._ensure_frame_column("scene_graph_json", "TEXT NOT NULL DEFAULT '{}'")
        self._ensure_frame_column("provenance", "TEXT NOT NULL DEFAULT 'sim_mock'")
        self._ensure_frame_column("assumed_wallclock", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_object_column("zone", "TEXT")
        self._ensure_object_column("provenance", "TEXT NOT NULL DEFAULT 'sim_mock'")
        self._ensure_table_column("alerts", "provenance", "TEXT NOT NULL DEFAULT 'sim_mock'")
        self._ensure_table_column("entities", "provenance", "TEXT NOT NULL DEFAULT 'sim_mock'")
        self._ensure_table_column(
            "entity_observations",
            "provenance",
            "TEXT NOT NULL DEFAULT 'sim_mock'",
        )
        self._migrate_legacy_telemetry_provenance()
        self.connection.commit()

    def _migrate_legacy_telemetry_provenance(self) -> None:
        required_fields = {"x", "y", "alt", "heading", "gimbal_pitch", "battery"}
        rows = self.connection.execute(
            "SELECT frame_id, telemetry_json FROM frames WHERE telemetry_json NOT IN ('null', '{}')"
        ).fetchall()
        for row in rows:
            telemetry = json.loads(row["telemetry_json"])
            if (
                isinstance(telemetry, dict)
                and required_fields.issubset(telemetry)
                and not telemetry.get("provenance")
            ):
                telemetry["provenance"] = "sim_telemetry"
                self.connection.execute(
                    "UPDATE frames SET telemetry_json = ? WHERE frame_id = ?",
                    (json.dumps(telemetry), row["frame_id"]),
                )

    def _ensure_table_column(self, table: str, column: str, definition: str) -> None:
        columns = {
            row["name"]
            for row in self.connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            self.connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _ensure_frame_column(self, column: str, definition: str) -> None:
        columns = {
            row["name"] for row in self.connection.execute("PRAGMA table_info(frames)").fetchall()
        }
        if column not in columns:
            self.connection.execute(f"ALTER TABLE frames ADD COLUMN {column} {definition}")

    def _ensure_object_column(self, column: str, definition: str) -> None:
        columns = {
            row["name"] for row in self.connection.execute("PRAGMA table_info(objects)").fetchall()
        }
        if column not in columns:
            self.connection.execute(f"ALTER TABLE objects ADD COLUMN {column} {definition}")

    def index_frame(
        self,
        frame: FrameInput,
        graph: SceneGraph,
        zone: str = "unknown",
        zone_confidence: float = 1.0,
        keyframe: bool = False,
        key_ref: str | None = None,
        provenance: str = "sim_mock",
    ) -> None:
        """Insert or replace one frame and its detected objects."""
        if provenance not in PROVENANCE_VALUES:
            raise ValueError(f"Unsupported provenance value: {provenance}")
        ts = frame.ts.isoformat()
        self.connection.execute(
            """
            INSERT OR REPLACE INTO frames
                (frame_id, ts, image, caption, zone, zone_confidence, keyframe,
                 is_keyframe, key_ref, telemetry_json, scene_graph_json, provenance,
                 assumed_wallclock)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                frame.frame_id,
                ts,
                frame.image,
                graph.caption,
                zone,
                zone_confidence,
                int(keyframe),
                int(keyframe),
                key_ref,
                frame.telemetry.model_dump_json() if frame.telemetry is not None else "null",
                graph.model_dump_json(),
                provenance,
                int(frame.assumed_wallclock),
            ),
        )
        self.connection.execute("DELETE FROM objects WHERE frame_id = ?", (frame.frame_id,))
        self.connection.execute("DELETE FROM frames_fts WHERE frame_id = ?", (frame.frame_id,))
        self.connection.execute(
            "INSERT INTO frames_fts(frame_id, caption) VALUES (?, ?)",
            (frame.frame_id, graph.caption),
        )
        for detected in graph.objects:
            self.connection.execute(
                """
                INSERT INTO objects(
                    frame_id, cls, attributes, action, confidence, zone, provenance
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_id,
                    detected.cls,
                    json.dumps(detected.attributes),
                    detected.action,
                    detected.confidence,
                    detected.zone or zone,
                    provenance,
                ),
            )
        self.connection.commit()

    def get_frame(self, frame_id: str) -> dict | None:
        """Return full persisted frame detail or None."""
        row = self.connection.execute(
            "SELECT * FROM frames WHERE frame_id = ?", (frame_id,)
        ).fetchone()
        return dict(row) if row else None

    def add_alert(
        self,
        alert_id: str,
        alert_type: str,
        severity: str,
        zone: str,
        ts: str,
        frame_id: str,
        detail: str,
        provenance: str = "sim_mock",
    ) -> None:
        """Persist one evidence-linked alert idempotently."""
        if provenance not in PROVENANCE_VALUES:
            raise ValueError(f"Unsupported provenance value: {provenance}")
        self.connection.execute(
            """
            INSERT OR IGNORE INTO alerts
                (alert_id, alert_type, severity, zone, ts, frame_id, detail, provenance)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (alert_id, alert_type, severity, zone, ts, frame_id, detail, provenance),
        )
        self.connection.commit()

    def list_alerts(self, limit: int = 50) -> list[dict]:
        """Return newest alerts first."""
        rows = self.connection.execute(
            "SELECT * FROM alerts ORDER BY ts DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

    def record_entity_observation(
        self,
        entity_id: str,
        cls: str,
        attributes: dict[str, str],
        first_seen: str,
        last_seen: str,
        visit_count: int,
        frame_id: str,
        track_id: str,
        zone: str,
        ts: str,
        visit_number: int,
        provenance: str = "sim_mock",
    ) -> None:
        """Persist entity metadata and one frame-linked observation."""
        if provenance not in PROVENANCE_VALUES:
            raise ValueError(f"Unsupported provenance value: {provenance}")
        cursor = self.connection.execute(
            """
            INSERT OR IGNORE INTO entity_observations
                (entity_id, frame_id, track_id, ts, zone, visit_number, provenance)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (entity_id, frame_id, track_id, ts, zone, visit_number, provenance),
        )
        if cursor.rowcount:
            self.connection.execute(
                """
                INSERT INTO entities
                    (entity_id, cls, attributes_json, first_seen, last_seen,
                     visit_count, observation_count, provenance)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    cls=excluded.cls,
                    attributes_json=excluded.attributes_json,
                    first_seen=MIN(entities.first_seen, excluded.first_seen),
                    last_seen=MAX(entities.last_seen, excluded.last_seen),
                    visit_count=excluded.visit_count,
                    provenance=excluded.provenance,
                    observation_count=entities.observation_count + 1
                """,
                (
                    entity_id,
                    cls,
                    json.dumps(attributes, sort_keys=True),
                    first_seen,
                    last_seen,
                    visit_count,
                    provenance,
                ),
            )
        self.connection.commit()

    def record_agent_interaction(
        self,
        question: str,
        answer: str,
        citations: list[str],
        tool_used: str | None,
        provenance: str,
        ts: str,
    ) -> str:
        """Persist a local Q&A response with its model provenance and citations."""
        if provenance not in PROVENANCE_VALUES:
            raise ValueError(f"Unsupported provenance value: {provenance}")
        interaction_id = uuid4().hex
        self.connection.execute(
            """
            INSERT INTO agent_interactions
                (interaction_id, ts, question, answer, citations_json, tool_used, provenance)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                interaction_id,
                ts,
                question,
                answer,
                json.dumps(citations),
                tool_used,
                provenance,
            ),
        )
        self.connection.commit()
        return interaction_id

    def record_processing_event(
        self,
        event_id: str,
        event_type: str,
        scope: str,
        ts: str,
        frame_id: str,
        details: dict,
        provenance: str = "sim_mock",
    ) -> None:
        if provenance not in PROVENANCE_VALUES:
            raise ValueError(f"Unsupported provenance value: {provenance}")
        self.connection.execute(
            """
            INSERT OR IGNORE INTO processing_events
                (event_id, event_type, scope, ts, frame_id, details_json, provenance)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                event_type,
                scope,
                ts,
                frame_id,
                json.dumps(details, sort_keys=True),
                provenance,
            ),
        )
        self.connection.commit()

    def record_dossier(
        self,
        dossier_id: str,
        alert_id: str,
        path: str,
        data: dict,
        provenance: str = "sim_mock",
    ) -> None:
        if provenance not in PROVENANCE_VALUES:
            raise ValueError(f"Unsupported provenance value: {provenance}")
        self.connection.execute(
            """
            INSERT OR REPLACE INTO dossiers
                (dossier_id, alert_id, path, data_json, provenance)
            VALUES (?, ?, ?, ?, ?)
            """,
            (dossier_id, alert_id, path, json.dumps(data, sort_keys=True), provenance),
        )
        self.connection.commit()

    def record_episode(
        self,
        episode_id: str,
        scope: str,
        kind: str,
        start_ts: str,
        end_ts: str,
        event_count: int,
        summary: str,
        provenance: str = "sim_mock",
    ) -> None:
        if provenance not in PROVENANCE_VALUES:
            raise ValueError(f"Unsupported provenance value: {provenance}")
        self.connection.execute(
            """
            INSERT OR REPLACE INTO episodes
                (episode_id, scope, kind, start_ts, end_ts, event_count, summary, provenance)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                episode_id,
                scope,
                kind,
                start_ts,
                end_ts,
                event_count,
                summary,
                provenance,
            ),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
