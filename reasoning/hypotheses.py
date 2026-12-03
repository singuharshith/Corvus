"""Hypothesis board for competing security explanations.

Purpose: maintain evidence-backed hypotheses over a sequence of observations.
Inputs: repeated visit, approach/retreat, night, known entity, and known hours.
Outputs: ranked Hypothesis records.
"""

from pydantic import BaseModel


class Hypothesis(BaseModel):
    """One competing explanation."""

    name: str
    score: float
    evidence: list[str]


class HypothesisBoard:
    """Small additive hypothesis model."""

    def __init__(self) -> None:
        self.hypotheses: dict[str, Hypothesis] = {
            "casing": Hypothesis(name="casing", score=0.05, evidence=[]),
            "loitering": Hypothesis(name="loitering", score=0.10, evidence=[]),
            "delivery": Hypothesis(name="delivery", score=0.20, evidence=[]),
            "resident": Hypothesis(name="resident", score=0.25, evidence=[]),
        }

    def observe(
        self,
        repeated_gate_visit: bool = False,
        approach_retreat: bool = False,
        night: bool = False,
        known_entity: bool = False,
        known_hours: bool = False,
    ) -> None:
        if repeated_gate_visit:
            self.hypotheses["casing"].score += 0.35
            self.hypotheses["casing"].evidence.append("repeated gate visit")
        if approach_retreat:
            self.hypotheses["casing"].score += 0.30
            self.hypotheses["casing"].evidence.append("approach-retreat pattern")
        if night:
            self.hypotheses["casing"].score += 0.20
            self.hypotheses["casing"].evidence.append("night-time activity")
        if known_entity:
            self.hypotheses["resident"].score += 0.45
            self.hypotheses["resident"].evidence.append("known entity")
        if known_hours:
            self.hypotheses["resident"].score += 0.25
            self.hypotheses["resident"].evidence.append("known hours")

    def ranked(self) -> list[Hypothesis]:
        return sorted(self.hypotheses.values(), key=lambda item: (-item.score, item.name))

    def lead(self) -> Hypothesis:
        return self.ranked()[0]
