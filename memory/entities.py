"""Entity re-identification and visit tracking.

Purpose: associate attributes and zones across frames into visits.
Inputs: object class, attributes, zone, and observation timestamp.
Outputs: EntityObservation records and visit counts.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class Entity(BaseModel):
    """One tracked known or unknown entity."""

    entity_id: str
    cls: str
    attributes: dict[str, str]
    zone: str
    first_seen: datetime
    last_seen: datetime
    observation_count: int = 1
    visits: list[tuple[datetime, datetime]] = Field(default_factory=list)
    track_ids: set[str] = Field(default_factory=set)


class EntityObservation(BaseModel):
    """Association result for one frame."""

    entity_id: str
    identity_status: str
    similarity: float


class EntityTracker:
    """Conservative track-ID and attribute association across entity observations."""

    def __init__(self, visit_gap_s: float = 900.0) -> None:
        self.visit_gap_s = visit_gap_s
        self.entities: dict[str, Entity] = {}

    def _attribute_similarity(self, left: dict[str, str], right: dict[str, str]) -> float:
        keys = set(left) | set(right)
        if not keys:
            return 1.0
        comparable = [
            key
            for key in keys
            if left.get(key) not in (None, "unknown")
            and right.get(key) not in (None, "unknown")
        ]
        if not comparable:
            return 1.0
        matches = sum(left[key] == right[key] for key in comparable)
        return matches / len(comparable)

    def observe(
        self,
        ts: datetime,
        cls: str,
        attributes: dict[str, str],
        zone: str,
        track_id: str | None = None,
    ) -> EntityObservation:
        """Associate an object with an entity or create a tentative new one."""
        best: Entity | None = None
        best_similarity = 0.0

        if track_id is not None:
            best = next(
                (
                    candidate
                    for candidate in self.entities.values()
                    if candidate.cls == cls and track_id in candidate.track_ids
                ),
                None,
            )
            if best is not None:
                best_similarity = 1.0
        if best is None:
            for candidate in self.entities.values():
                if candidate.cls != cls:
                    continue
                attribute_similarity = self._attribute_similarity(candidate.attributes, attributes)
                zone_match = 1.0 if candidate.zone == zone else 0.5
                similarity = attribute_similarity * 0.8 + zone_match * 0.2
                if similarity > best_similarity:
                    best = candidate
                    best_similarity = similarity

        if best is not None and best_similarity >= 0.80:
            gap_s = (ts - best.last_seen).total_seconds()
            if gap_s > self.visit_gap_s:
                best.visits.append((ts, ts))
            elif best.visits:
                start, _ = best.visits[-1]
                best.visits[-1] = (start, ts)
            else:
                best.visits.append((best.first_seen, ts))
            best.last_seen = ts
            best.observation_count += 1
            if any(value != "unknown" for value in attributes.values()):
                best.attributes.pop("track_marker", None)
            for key, value in attributes.items():
                if value != "unknown" and best.attributes.get(key) in (None, "unknown"):
                    best.attributes[key] = value
            best.zone = zone
            if track_id is not None:
                best.track_ids.add(track_id)
            identity_status = "confirmed"
            entity_id = best.entity_id
        else:
            entity_id = f"E{len(self.entities) + 1:04d}"
            status = "tentative"
            visits = [(ts, ts)]
            entity = Entity(
                entity_id=entity_id,
                cls=cls,
                attributes=attributes,
                zone=zone,
                first_seen=ts,
                last_seen=ts,
                visits=visits,
                track_ids={track_id} if track_id is not None else set(),
            )
            self.entities[entity_id] = entity
            identity_status = status

        return EntityObservation(
            entity_id=entity_id,
            identity_status=identity_status,
            similarity=round(best_similarity if best is not None else 0.0, 3),
        )

    def visit_count(self, entity_id: str) -> int:
        """Return distinct visit episodes for an entity."""
        entity = self.entities[entity_id]
        return len(entity.visits)

    def sample_log(self, entity_id: str) -> str:
        """Format the assignment example for a tracked entity."""
        entity = self.entities[entity_id]
        color = entity.attributes.get("color", "Unknown").title()
        make = entity.attributes.get("make", "Unknown").title()
        model = entity.attributes.get("model", "")
        label = f"{color} {make} {model}".strip()
        ts = entity.first_seen.strftime("%H:%M")
        return f"{label} spotted at {entity.zone}, {ts}."
