"""P6 working memory and consolidation tests."""

from datetime import datetime

from memory.working import WorkingMemory
from memory.consolidation import Consolidator, MemoryEvent
from memory.context_budget import ContextBudgetManager


def test_working_memory_evicts_oldest():
    memory = WorkingMemory(capacity=2)
    memory.add(MemoryEvent(ts=datetime(2026, 3, 1, 1), kind="frame", text="one"))
    memory.add(MemoryEvent(ts=datetime(2026, 3, 1, 2), kind="frame", text="two"))
    memory.add(MemoryEvent(ts=datetime(2026, 3, 1, 3), kind="frame", text="three"))
    assert [event.text for event in memory.items] == ["two", "three"]


def test_consolidator_creates_hour_then_day_summaries():
    events = [
        MemoryEvent(ts=datetime(2026, 3, 1, 1, minute), kind="frame", text=f"person at gate {minute}")
        for minute in (0, 10, 20)
    ]
    result = Consolidator().consolidate(events)
    assert result.hourly
    assert result.daily


def test_forgetting_drops_old_low_value_events():
    old = datetime(2026, 1, 1)
    events = [
        MemoryEvent(ts=old, kind="frame", text="old frame", value=0.1),
        MemoryEvent(ts=datetime(2026, 3, 1), kind="alert", text="recent alert", value=1.0),
    ]
    forgotten = Consolidator().forget(events, cutoff=datetime(2026, 2, 1), minimum_value=0.5)
    assert len(forgotten) == 1
    assert forgotten[0].kind == "alert"


def test_context_budget_sizes_flat_after_history_growth():
    manager = ContextBudgetManager(max_chars=100)
    short = manager.build("night", ["alert"], ["A"] * 20)
    long = manager.build("night", ["alert"] * 100, ["A"] * 100)
    assert len(short) <= 100
    assert len(long) <= 100


def test_context_budget_always_keeps_recent_alerts():
    text = ContextBudgetManager(max_chars=80).build("dawn", ["recent alert"], ["frame"] * 100)
    assert "recent alert" in text
