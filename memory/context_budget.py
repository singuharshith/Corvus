"""Context budget manager.

Purpose: keep prompt context bounded while preserving recent alerts.
Inputs: period label, alert texts, and evidence summaries.
Outputs: compact text within a character budget.
"""


class ContextBudgetManager:
    """Simple character-budget allocator."""

    def __init__(self, max_chars: int = 4000) -> None:
        self.max_chars = max_chars

    def build(
        self,
        period: str,
        alerts: list[str],
        evidence: list[str],
    ) -> str:
        header = f"Period: {period}\n"
        alert_text = "\n".join(f"- {alert}" for alert in alerts[-5:])
        sections = [header, "Recent alerts:\n" + alert_text]

        remaining = self.max_chars - sum(len(section) for section in sections)
        if remaining > 0:
            evidence_text = "\n".join(f"- {item}" for item in evidence[-20:])
            sections.append(evidence_text[:remaining])

        return "\n".join(sections)[:self.max_chars]
