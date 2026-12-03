"""P6 memory demonstration over generated history."""

from datetime import datetime

from memory.consolidation import Consolidator, MemoryEvent
from memory.context_budget import ContextBudgetManager
from memory.summary import summarize_period
from memory.working import WorkingMemory


def run_demo() -> dict:
    """Show recent memory, one-day summary, and bounded context."""
    working = WorkingMemory(capacity=20)
    for index in range(100):
        working.add(
            MemoryEvent(
                ts=datetime(2026, 3, 1, 0, index % 60),
                kind="frame",
                text=f"frame {index}",
                value=0.2,
            )
        )
    events = list(working.items)
    consolidated = Consolidator().consolidate(events)
    context = ContextBudgetManager(max_chars=250).build(
        "last night",
        ["Person loitering at main gate"],
        [event.text for event in events],
    )
    return {
        "working_count": len(events),
        "hourly_summaries": consolidated.hourly,
        "one_sentence": summarize_period("last night", events),
        "context_chars": len(context),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_demo(), indent=2))
