"""Hierarchical memory summaries and forgetting.

Purpose: consolidate minute-level observations into hour/day summaries.
Inputs: MemoryEvent lists and retention policy.
Outputs: ConsolidationResult with hourly and daily summaries.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class MemoryEvent(BaseModel):
    """One bounded memory item."""

    ts: datetime
    kind: str
    text: str
    value: float = Field(default=0.5, ge=0, le=1)


class ConsolidationResult(BaseModel):
    """Compressed tiers after a consolidation pass."""

    hourly: list[str]
    daily: list[str]
    retained_events: list[MemoryEvent]


class Consolidator:
    """Create hierarchical summaries and drop low-value old events."""

    def consolidate(self, events: list[MemoryEvent]) -> ConsolidationResult:
        if not events:
            return ConsolidationResult(hourly=[], daily=[], retained_events=[])

        hourly: dict[str, list[MemoryEvent]] = {}
        for event in sorted(events, key=lambda item: item.ts):
            key = event.ts.strftime("%Y-%m-%d %H:00")
            hourly.setdefault(key, []).append(event)

        hourly_summaries: list[str] = []
        for hour, items in hourly.items():
            kinds = sorted(set(item.kind for item in items))
            hourly_summaries.append(
                f"{hour}: {len(items)} observations; kinds={','.join(kinds)}"
            )

        daily: dict[str, list[MemoryEvent]] = {}
        for event in events:
            key = event.ts.strftime("%Y-%m-%d")
            daily.setdefault(key, []).append(event)
        daily_summaries = [
            f"{day}: {len(items)} observations"
            for day, items in sorted(daily.items())
        ]
        return ConsolidationResult(
            hourly=hourly_summaries,
            daily=daily_summaries,
            retained_events=events,
        )

    def forget(
        self,
        events: list[MemoryEvent],
        cutoff: datetime,
        minimum_value: float = 0.5,
    ) -> list[MemoryEvent]:
        """Retain recent or high-value evidence."""
        return [
            event
            for event in events
            if event.ts >= cutoff or event.value >= minimum_value
        ]
