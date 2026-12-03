"""Conservative mock skeptic for candidate alerts.

Purpose: suppress candidates lacking direct evidence.
Inputs: small candidate dictionary.
Outputs: accepted/suppressed decision with reasons.
"""


class Skeptic:
    """First-pass rule skeptic; later phases can replace with an LLM."""

    def review(self, candidate: dict) -> dict:
        person = bool(candidate.get("person", False))
        alert_type = str(candidate.get("type", ""))
        confidence = float(candidate.get("confidence", 0.0))

        if alert_type == "low_battery":
            return {"suppress": confidence < 0.8, "reason": "Explicit battery threshold evidence"}
        if alert_type == "loitering" and not person:
            return {"suppress": True, "reason": "No person evidence"}
        if confidence < 0.75:
            return {"suppress": True, "reason": "Candidate confidence below skeptic threshold"}
        return {"suppress": False, "reason": "Evidence survives conservative review"}
