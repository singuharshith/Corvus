"""Metric definitions registered before pipeline implementation."""

from pydantic import BaseModel, Field

from eval.matcher import AlertMatcher, AlertPrediction


class AlertMetrics(BaseModel):
    """Precision, recall, and latency for scenario alert evaluation."""

    tp: int = Field(default=0, ge=0)
    fp: int = Field(default=0, ge=0)
    fn: int = Field(default=0, ge=0)
    mean_latency_frames: float = Field(default=0.0, ge=0.0)

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        denominator = self.precision + self.recall
        return 2 * self.precision * self.recall / denominator if denominator else 0.0


class EventAlertMetrics(BaseModel):
    """Event recall, alert precision, false alerts, and duplicate matching alerts."""

    total_must_fire_events: int = Field(ge=0)
    detected_events: int = Field(ge=0)
    total_alerts: int = Field(ge=0)
    matching_alerts: int = Field(ge=0)
    redundant_alerts: int = Field(ge=0)
    false_positive_alerts: int = Field(ge=0)
    missed_events: int = Field(ge=0)
    event_level_recall: float | None = Field(default=None, ge=0, le=1)
    alert_level_precision: float | None = Field(default=None, ge=0, le=1)
    matched_prediction_indices: list[int] = Field(default_factory=list)
    redundant_prediction_indices: list[int] = Field(default_factory=list)
    false_positive_prediction_indices: list[int] = Field(default_factory=list)


def score_alert_events(
    predictions: list[AlertPrediction],
    must_fire_events: list[dict],
    tolerance_s: float = 0.0,
) -> EventAlertMetrics:
    """Score one-to-one event detection and all-alert compatibility."""
    matcher = AlertMatcher(tolerance_s=tolerance_s)
    matches = matcher.match(predictions, must_fire_events)
    matched_indices = sorted(
        match.prediction_index
        for match in matches
        if match.matched and match.prediction_index is not None
    )
    matching_indices = sorted(
        {
            index
            for index, prediction in enumerate(predictions)
            if any(matcher.matches_event(prediction, event) for event in must_fire_events)
        }
    )
    matched_set = set(matched_indices)
    redundant_indices = sorted(set(matching_indices) - matched_set)
    false_positive_indices = sorted(set(range(len(predictions))) - set(matching_indices))
    detected_events = len(matched_indices)
    matching_alerts = len(matching_indices)
    total_events = len(must_fire_events)
    total_alerts = len(predictions)
    return EventAlertMetrics(
        total_must_fire_events=total_events,
        detected_events=detected_events,
        total_alerts=total_alerts,
        matching_alerts=matching_alerts,
        redundant_alerts=len(redundant_indices),
        false_positive_alerts=len(false_positive_indices),
        missed_events=total_events - detected_events,
        event_level_recall=detected_events / total_events if total_events else None,
        alert_level_precision=matching_alerts / total_alerts if total_alerts else None,
        matched_prediction_indices=matched_indices,
        redundant_prediction_indices=redundant_indices,
        false_positive_prediction_indices=false_positive_indices,
    )
