# ADR 0002: Global alert-match tolerance

## Status

Accepted — approved by the user in FINISH MODE.

## Context

Frames are sampled every 10 seconds. An alert can fall just outside a registered time boundary
because telemetry and event observations are discrete. Changing individual ground-truth windows
after observing results would weaken comparability.

## Proposal

Keep all pre-registered windows unchanged. Report strict matching (0 seconds) and a tolerant
score that expands every `must_fire` window by one global sampling interval (10 seconds) on
both sides. `evaluation.match_tolerance_s: 10` in `config/default.yaml` applies to every
scenario, never selectively.

## Consequences

- The 11-event registered scenario set remains fixed.
- v1 and v2 are rescored with the same strict and tolerant definitions.
- The tolerant score helps expose sampling-boundary cases; it does not replace the strict score.
- Strict and tolerant results remain side-by-side so the accepted tolerance does not hide
  boundary-sensitive outcomes.
