"""Generate P1 simulator fixtures.

Purpose: create scenario sidecars, rendered frames, and 14-day history.
Inputs: scenario YAML and property configuration.
Outputs: data/scenarios/* and data/history.jsonl.
"""

import json
from datetime import datetime
from pathlib import Path

from sim.history import generate_history
from sim.scenario_runner import run_scenario


ROOT = Path(__file__).resolve().parents[1]


def generate_all() -> None:
    """Generate all P0 scenario fixtures and routine history."""
    data_dir = ROOT / "data"
    for scenario_path in sorted((ROOT / "scenarios").glob("S*.yaml")):
        run_scenario(scenario_path, data_dir / "scenarios" / scenario_path.stem)

    history_path = data_dir / "history.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history = generate_history(datetime(2026, 3, 1), seed=42)
    with history_path.open("w", encoding="utf-8") as handle:
        for event in history:
            handle.write(json.dumps(event.model_dump(mode="json")) + "\n")


if __name__ == "__main__":
    generate_all()
