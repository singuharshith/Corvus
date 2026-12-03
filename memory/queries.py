"""Frame query service.

Purpose: combine exact object/time filters with FTS5 keyword retrieval.
Inputs: object, zone, start/end, and free-text options.
Outputs: ordered FrameRow records.
"""

from datetime import datetime
import re

from pydantic import BaseModel

from memory.db import FrameDatabase


class FrameRow(BaseModel):
    """One queryable frame result."""

    frame_id: str
    ts: str
    image: str
    caption: str
    zone: str
    zone_confidence: float
    is_keyframe: bool = False
    key_ref: str | None = None
    provenance: str = "sim_mock"
    assumed_wallclock: bool = False


class FrameQueryService:
    """Run metadata filters and FTS5 text searches."""

    def __init__(self, database: FrameDatabase) -> None:
        self.database = database

    def query(
        self,
        object: str | None = None,
        zone: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        free_text: str | None = None,
        limit: int = 100,
        scenario: str | None = None,
        detections_only: bool = False,
        newest_first: bool = False,
    ) -> list[FrameRow]:
        clauses: list[str] = []
        parameters: list[object] = []

        if object and zone:
            clauses.append(
                "EXISTS (SELECT 1 FROM objects object_filter "
                "WHERE object_filter.frame_id = f.frame_id AND object_filter.cls = ? "
                "AND (object_filter.zone = ? OR (object_filter.zone IS NULL AND f.zone = ?)))"
            )
            parameters.extend((object.lower(), zone, zone))
        elif object:
            clauses.append(
                "EXISTS (SELECT 1 FROM objects object_filter "
                "WHERE object_filter.frame_id = f.frame_id AND object_filter.cls = ?)"
            )
            parameters.append(object.lower())
        if detections_only:
            clauses.append(
                "EXISTS (SELECT 1 FROM objects detection WHERE detection.frame_id = f.frame_id)"
            )
        if zone and not object:
            clauses.append(
                "(f.zone = ? OR EXISTS (SELECT 1 FROM objects zone_filter "
                "WHERE zone_filter.frame_id = f.frame_id AND zone_filter.zone = ?))"
            )
            parameters.extend((zone, zone))
        if scenario:
            clauses.append("f.frame_id LIKE ?")
            parameters.append(f"{scenario}:%")
        if start:
            clauses.append("f.ts >= ?")
            parameters.append(start.isoformat())
        if end:
            clauses.append("f.ts <= ?")
            parameters.append(end.isoformat())

        if free_text:
            terms = [
                term
                for term in re.findall(r"[A-Za-z0-9]+", free_text)
                if len(term) >= 2
            ]
            if not terms:
                return []
            fts_query = " AND ".join(f'"{term}"' for term in terms)
            clauses.append(
                "f.frame_id IN (SELECT frame_id FROM frames_fts "
                "WHERE frames_fts MATCH ?)"
            )
            parameters.append(fts_query)

        where = " AND ".join(clauses)
        if where:
            where = " WHERE " + where
        ordering = "DESC" if newest_first else "ASC"
        sql = f"""
            SELECT DISTINCT f.frame_id, f.ts, f.image, f.caption, f.zone,
                f.zone_confidence, f.is_keyframe, f.key_ref, f.provenance,
                f.assumed_wallclock
            FROM frames f
            {where}
            ORDER BY f.ts {ordering}
            LIMIT ?
        """
        parameters.append(limit)
        rows = self.database.connection.execute(sql, parameters).fetchall()
        return [FrameRow.model_validate(dict(row)) for row in rows]
