"""Check saved agent citations against frame and alert records in SQLite."""

import argparse
import json
from pathlib import Path

from agent.citations import validate_citation_references
from memory.db import FrameDatabase


def validate_database(database_path: str | Path) -> dict:
    """Validate persisted citations and answer references against indexed records."""
    database = FrameDatabase(database_path)
    try:
        frame_ids = {
            row["frame_id"]
            for row in database.connection.execute("SELECT frame_id FROM frames")
        }
        alert_ids = {
            row["alert_id"]
            for row in database.connection.execute("SELECT alert_id FROM alerts")
        }
        available = frame_ids | alert_ids
        rows = database.connection.execute(
            "SELECT interaction_id, answer, citations_json FROM agent_interactions"
        ).fetchall()
        failures = []
        for row in rows:
            citations = json.loads(row["citations_json"])
            invalid_stored = set(citations) - available
            invalid_answer = validate_citation_references(row["answer"], citations)
            if invalid_stored or invalid_answer:
                failures.append(
                    {
                        "interaction_id": row["interaction_id"],
                        "invalid_stored": sorted(invalid_stored),
                        "invalid_answer": sorted(invalid_answer),
                    }
                )
        return {
            "interactions_checked": len(rows),
            "valid": not failures,
            "failures": failures,
        }
    finally:
        database.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", default="data/corvus.db")
    args = parser.parse_args()
    result = validate_database(args.database)
    print(
        f"Checked {result['interactions_checked']} agent interaction(s): "
        f"{'PASS' if result['valid'] else 'FAIL'}"
    )
    if result["failures"]:
        print(json.dumps(result["failures"], indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
