# ADR 0003: Loiter dwell and registered ground truth

## Status

Accepted — user decision in FINISH MODE.

## Decision

- Keep the default loiter escalation dwell at 300 seconds.
- Keep pre-registered ground-truth windows unchanged.
- Continue reporting boundary-sensitive results with strict and globally tolerant scores.

## Consequences

- The first restricted-person alert is distinct from the later 300-second loiter escalation.
- Shorter dwell values remain evaluation-only experiments unless the user approves a new
  decision; they are not silently promoted to the default.
- Ground-truth event windows are not moved to make a score pass.
