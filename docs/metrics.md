# Evaluation metrics

The registered evaluation set contains **11 ground-truth `must_fire` events** in S01–S10.
Held-out scenarios are reported separately and are not included in this denominator.

- **EVENT-LEVEL RECALL** = ground-truth `must_fire` events detected / total `must_fire` events.
  An event is detected when at least one alert with the same alert type and zone falls inside
  its registered time window. Strict scores use the window as written.
- **ALERT-LEVEL PRECISION** = alerts matching some ground-truth event / total alerts. Matching
  requires both alert type and zone to agree. A matched duplicate still matches ground truth
  for precision, but is also reported as redundant.
- **REDUNDANCY** = extra alerts matching an already-detected event. The report gives the count;
  the first one-to-one alert match detects the event, and additional compatible alerts are
  redundant rather than false positives.
- **FALSE POSITIVE ALERTS** are alerts matching no registered event. **MISSED EVENTS** are
  `must_fire` events with no matching alert.
- If a scenario has no positive events or no alerts, that scenario's corresponding ratio is
  **n/a** (zero denominator); these cases do not affect aggregate scores with nonzero denominators.

The strict score has **0 s** tolerance. The tolerant score expands every event window by the same globally configured
`evaluation.match_tolerance_s` on both sides. The accepted value is one simulator sampling
interval (10 s), corresponding to `frame_interval_s` in `config/default.yaml`. No scenario
ground-truth windows are modified. The user accepted this global tolerance; always report both
strict and tolerant scores.

These are synthetic scenario metrics, not field accuracy estimates. Report held-out results
separately, and do not use the held-out scenarios to select thresholds or tune the pipeline.
