"""One-sentence period summary bonus.

Purpose: create a concise deterministic summary of activity.
Inputs: period label and memory events.
Outputs: a short natural-language summary.
"""

from memory.consolidation import MemoryEvent


def summarize_period(period: str, events: list[MemoryEvent]) -> str:
    """Return one bounded sentence for a period."""
    if not events:
        return f"No activity was recorded during {period}."
    kinds = sorted(set(event.kind for event in events))
    return (
        f"During {period}, Corvus recorded {len(events)} observations "
        f"across {', '.join(kinds)}."
    )
