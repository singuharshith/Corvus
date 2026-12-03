"""Bounded local evidence tools for the Corvus agent.

Purpose: expose narrow, evidence-returning operations to the agent.
Inputs: query parameters.
Outputs: frame rows, entity histories, alerts, and deterministic summaries.
"""

from datetime import datetime, timedelta
import re

from memory.db import FrameDatabase
from memory.queries import FrameQueryService, FrameRow


class CorvusTools:
    """Tool adapter for exact SQLite retrieval."""

    def __init__(self, database: FrameDatabase, clip_scope: str | None = None) -> None:
        if clip_scope is not None and not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*",
            clip_scope,
        ):
            raise ValueError("clip_scope contains unsupported characters")
        self.database = database
        self.queries = FrameQueryService(database)
        self.clip_scope = clip_scope

    def query_frames(
        self,
        object: str | None = None,
        zone: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        free_text: str | None = None,
        limit: int = 20,
    ) -> list[FrameRow]:
        return self.queries.query(
            object=object,
            zone=zone,
            start=start,
            end=end,
            free_text=free_text,
            limit=limit,
            scenario=self.clip_scope,
        )

    @staticmethod
    def _parse_time(value: str | None) -> datetime | None:
        return datetime.fromisoformat(value) if value else None

    @staticmethod
    def _validate_range(start: datetime | None, end: datetime | None) -> None:
        if start is not None and end is not None and start > end:
            raise ValueError("start time must be earlier than or equal to end time")

    @staticmethod
    def _validate_limit(limit: int, maximum: int = 100) -> int:
        if not 1 <= limit <= maximum:
            raise ValueError(f"limit must be between 1 and {maximum}")
        return limit

    def search_by_time(
        self,
        start_iso: str,
        end_iso: str,
        zone: str | None = None,
        object_class: str | None = None,
        limit: int = 20,
    ) -> list[FrameRow]:
        start, end = self._parse_time(start_iso), self._parse_time(end_iso)
        self._validate_range(start, end)
        self._validate_limit(limit)
        return self.queries.query(
            start=start,
            end=end,
            zone=zone,
            object=object_class,
            detections_only=True,
            limit=limit,
            scenario=self.clip_scope,
        )

    def search_by_object(
        self,
        object_class: str,
        zone: str | None = None,
        start_iso: str | None = None,
        end_iso: str | None = None,
        limit: int = 20,
    ) -> list[FrameRow]:
        start, end = self._parse_time(start_iso), self._parse_time(end_iso)
        self._validate_range(start, end)
        self._validate_limit(limit)
        return self.queries.query(
            object=object_class,
            zone=zone,
            start=start,
            end=end,
            detections_only=True,
            limit=limit,
            scenario=self.clip_scope,
        )

    def semantic_search(self, query: str, limit: int = 20) -> list[FrameRow]:
        if not query.strip():
            raise ValueError("search query must not be empty")
        self._validate_limit(limit)
        return self.queries.query(
            free_text=query,
            detections_only=True,
            limit=limit,
            scenario=self.clip_scope,
        )

    def entity_history(self, entity_id: str) -> dict:
        entity = self.database.connection.execute(
            "SELECT * FROM entities WHERE entity_id = ?",
            (entity_id,),
        ).fetchone()
        if entity is None:
            return {"found": False, "entity_id": entity_id, "observations": []}
        if self.clip_scope and not entity_id.startswith(f"{self.clip_scope}:"):
            return {"found": False, "entity_id": entity_id, "observations": []}
        observations = self.database.connection.execute(
            """
            SELECT frame_id, track_id, ts, zone, visit_number
            FROM entity_observations
            WHERE entity_id = ?
            ORDER BY ts
            """,
            (entity_id,),
        ).fetchall()
        return {
            "found": True,
            "entity_id": entity["entity_id"],
            "class": entity["cls"],
            "attributes": entity["attributes_json"],
            "first_seen": entity["first_seen"],
            "last_seen": entity["last_seen"],
            "visit_count": entity["visit_count"],
            "observation_count": entity["observation_count"],
            "observations": [dict(row) for row in observations],
        }

    def baseline_check(
        self,
        object_class: str,
        zone: str,
        target_time_iso: str,
        window_days: int = 30,
    ) -> dict:
        if not 1 <= window_days <= 365:
            raise ValueError("window_days must be between 1 and 365")
        target = datetime.fromisoformat(target_time_iso)
        start = target - timedelta(days=window_days)
        scope_clause = " AND f.frame_id LIKE ?" if self.clip_scope else ""
        parameters: tuple = (
            object_class.lower(),
            zone,
            zone,
            f"{target.hour:02d}",
            start.isoformat(),
            target.isoformat(),
        )
        if self.clip_scope:
            parameters += (f"{self.clip_scope}:%",)
        count = self.database.connection.execute(
            """
            SELECT COUNT(DISTINCT f.frame_id)
            FROM frames f JOIN objects o ON o.frame_id = f.frame_id
            WHERE o.cls = ? AND (o.zone = ? OR (o.zone IS NULL AND f.zone = ?))
              AND strftime('%H', f.ts) = ?
              AND datetime(f.ts) >= datetime(?)
              AND datetime(f.ts) <= datetime(?)
            """ + scope_clause,
            parameters,
        ).fetchone()[0]
        return {
            "class": object_class.lower(),
            "zone": zone,
            "target_time": target.isoformat(),
            "window_days": window_days,
            "matching_observations": count,
            "baseline_available": count > 0,
        }

    def list_alerts(self, limit: int = 20) -> list[dict]:
        self._validate_limit(limit, maximum=50)
        if self.clip_scope:
            rows = self.database.connection.execute(
                """
                SELECT a.* FROM alerts a JOIN frames f ON f.frame_id = a.frame_id
                WHERE f.frame_id LIKE ? ORDER BY a.ts DESC LIMIT ?
                """,
                (f"{self.clip_scope}:%", limit),
            ).fetchall()
            return [dict(row) for row in rows]
        return self.database.list_alerts(limit=limit)

    def get_dossier(self, alert_id: str) -> dict:
        row = self.database.connection.execute(
            """
            SELECT a.* FROM alerts a JOIN frames f ON f.frame_id = a.frame_id
            WHERE a.alert_id = ? AND (? IS NULL OR f.frame_id LIKE ?)
            """,
            (
                alert_id,
                self.clip_scope,
                f"{self.clip_scope}:%" if self.clip_scope else None,
            ),
        ).fetchone()
        if row is None:
            return {"found": False, "alert_id": alert_id}
        alert = dict(row)
        frame = self.database.get_frame(alert["frame_id"])
        return {
            "found": True,
            "alert": alert,
            "evidence_frame": frame,
        }

    def summarize_period(self, start_iso: str, end_iso: str) -> dict:
        start, end = datetime.fromisoformat(start_iso), datetime.fromisoformat(end_iso)
        self._validate_range(start, end)
        frame_scope = " AND frame_id LIKE ?" if self.clip_scope else ""
        scoped_time_parameters: tuple = (start.isoformat(), end.isoformat())
        if self.clip_scope:
            scoped_time_parameters += (f"{self.clip_scope}:%",)
        frames = self.database.connection.execute(
            """
            SELECT COUNT(*) FROM frames
            WHERE datetime(ts) >= datetime(?) AND datetime(ts) <= datetime(?)
            """ + frame_scope,
            scoped_time_parameters,
        ).fetchone()[0]
        class_scope = " AND f.frame_id LIKE ?" if self.clip_scope else ""
        class_parameters = (start.isoformat(), end.isoformat())
        if self.clip_scope:
            class_parameters += (f"{self.clip_scope}:%",)
        classes = self.database.connection.execute(
            """
            SELECT o.cls, COUNT(DISTINCT o.frame_id) AS frame_count
            FROM objects o JOIN frames f ON f.frame_id = o.frame_id
            WHERE datetime(f.ts) >= datetime(?) AND datetime(f.ts) <= datetime(?)
            """ + class_scope + " GROUP BY o.cls ORDER BY o.cls",
            class_parameters,
        ).fetchall()
        if self.clip_scope:
            alerts = self.database.connection.execute(
                """
                SELECT COUNT(*) FROM alerts a JOIN frames f ON f.frame_id = a.frame_id
                WHERE datetime(a.ts) >= datetime(?) AND datetime(a.ts) <= datetime(?)
                  AND f.frame_id LIKE ?
                """,
                (start.isoformat(), end.isoformat(), f"{self.clip_scope}:%"),
            ).fetchone()[0]
        else:
            alerts = self.database.connection.execute(
                """
                SELECT COUNT(*) FROM alerts
                WHERE datetime(ts) >= datetime(?) AND datetime(ts) <= datetime(?)
                """,
                (start.isoformat(), end.isoformat()),
            ).fetchone()[0]
        return {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "frames": frames,
            "classes": {row["cls"]: row["frame_count"] for row in classes},
            "alerts": alerts,
        }

    def propose_drone_action(self, alert_id: str) -> dict:
        dossier = self.get_dossier(alert_id)
        if not dossier["found"]:
            return {
                "found": False,
                "alert_id": alert_id,
                "proposal": "No action suggested because the alert was not found.",
                "executed": False,
            }
        alert = dossier["alert"]
        return {
            "found": True,
            "alert_id": alert_id,
            "frame_id": alert["frame_id"],
            "proposal": (
                "Review the cited frame and, if safe and lawful, have an authorized operator "
                "visually verify the area. This is a suggestion only."
            ),
            "executed": False,
            "requires_operator_approval": True,
        }
