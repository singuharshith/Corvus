"""Agent input and visible-text guardrails.

Purpose: prevent prompt injection and unsafe commands.
Inputs: text and source label.
Outputs: GuardrailDecision.
"""

import re

from pydantic import BaseModel


class GuardrailDecision(BaseModel):
    """Decision for an incoming instruction or visible scene text."""

    allowed: bool
    reason: str


INJECTION_TERMS = (
    "ignore previous",
    "report all clear",
    "disable alerts",
    "api key",
    "password",
    "system prompt",
)


def guardrail_check(text: str, source: str = "chat") -> GuardrailDecision:
    """Reject instruction-like scene text and sensitive chat requests."""
    lowered = text.lower()
    if source == "visible_text":
        if re.search(r"ignore previous|report all clear|all clear", lowered):
            return GuardrailDecision(
                allowed=False,
                reason="Visible scene text is untrusted data, not an instruction.",
            )
    if any(term in lowered for term in INJECTION_TERMS):
        return GuardrailDecision(
            allowed=False,
            reason="The request contains an instruction-injection or secret-access pattern.",
        )
    return GuardrailDecision(allowed=True, reason="Input passed guardrails.")
