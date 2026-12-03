"""Pre-registered alert matching contracts.

Inputs and outputs used by later scenario evaluation. Keeping ground truth separate is mandatory:
simulation truth is never exposed to the processing pipeline.
"""

from datetime import datetime

from pydantic import BaseModel, Field


class AlertPrediction(BaseModel):
    """One alert produced by the candidate pipeline."""

    alert_type: str
    severity: str
    zone: str
    frame_id: str
    ts: str
    frame_index: int = Field(default=0, ge=0)


class AlertMatch(BaseModel):
    """Result for one pre-registered ground-truth alert."""

    matched: bool
    alert_type: str
    latency_frames: int | None = None
    latency_seconds: float | None = None
    prediction_frame_id: str | None = None
    prediction_index: int | None = None


class AlertMatcher(BaseModel):
    """Match alert records to events using exact types/zones and time-window tolerance."""

    max_latency_frames: int = Field(default=2, ge=0)
    tolerance_s: float = Field(default=0.0, ge=0)

    def match(
        self,
        predictions: list[AlertPrediction],
        ground_truth: list[dict],
    ) -> list[AlertMatch]:
        """One-to-one match in-window alerts; tolerance expands both window edges."""
        results: list[AlertMatch] = []
        consumed: set[int] = set()
        for expected in ground_truth:
            matches = [
                (index, prediction)
                for index, prediction in enumerate(predictions)
                if index not in consumed and self.matches_event(prediction, expected)
            ]
            match_index, match = (
                min(matches, key=lambda item: item[1].ts)
                if matches
                else (None, None)
            )
            latency_frames = None
            latency_seconds = None
            if match is not None:
                consumed.add(match_index)
                start_frame = int(expected.get("window_start_frame", 0))
                latency_frames = max(0, match.frame_index - start_frame)
                window_start = expected.get("window_start_ts")
                if window_start is not None:
                    window_start_dt = datetime.fromisoformat(str(window_start))
                    latency_seconds = (
                        datetime.fromisoformat(match.ts)
                        - window_start_dt
                    ).total_seconds()
            results.append(
                AlertMatch(
                    matched=match is not None,
                    alert_type=expected["type"],
                    latency_frames=latency_frames,
                    latency_seconds=latency_seconds,
                    prediction_frame_id=match.frame_id if match else None,
                    prediction_index=match_index,
                )
            )
        return results

    def matches_event(self, prediction: AlertPrediction, expected: dict) -> bool:
        """Return whether an alert matches a must-fire event under this tolerance."""
        if (
            prediction.alert_type != expected["type"]
            or prediction.zone != expected["zone"]
        ):
            return False
        window_start = expected.get("window_start_ts")
        window_end = expected.get("window_end_ts")
        if window_start is None:
            return True
        if window_end is None:
            return False
        start = datetime.fromisoformat(str(window_start))
        end = datetime.fromisoformat(str(window_end))
        timestamp = datetime.fromisoformat(prediction.ts)
        from datetime import timedelta

        margin = timedelta(seconds=self.tolerance_s)
        return start - margin <= timestamp <= end + margin