# ADR draft: simulated telemetry event timing

- Status: Draft
- Scope: Track A simulator fixtures S06 and S07
- Ground-truth windows changed: No

## Evidence

- S06 registered window: `2026-03-11T06:20:00..2026-03-11T06:25:00`.
- Before this pass, the stepwise timeline held battery at 27% at 06:20 and 06:25, then jumped to 23% at 06:30.
- The generator now linearly interpolates the declared 10-minute samples: 27% at 06:20, 25% at 06:25, and the first sampled value below 25% at `2026-03-11T06:25:10` (24.933333333333334%). This is 10 seconds after the current window end.
- S07 registered window: `2026-03-12T10:10:00..2026-03-12T10:20:00`.
- Before this pass, the 40 m drift modifier forced HDOP >= 5 from elapsed second zero (10:00). The fixture now sets drift onset at elapsed 900 seconds.
- The first generated HDOP >= 5 is `2026-03-12T10:15:00` (frame `S07_gps_drift:F000090`), inside the unchanged window.

## Proposal

- Treat battery timeline values as samples 600 seconds apart and linearly interpolate between them.
- Require an explicit `gps_drift_start_s` for injected GPS drift rather than applying drift from frame zero.
- Keep both ground-truth windows unchanged until the owner decides whether S06's 10-second sampling-boundary miss warrants a wider window or a different expected event time.

## Consequences

- S07 now evaluates the intended onset inside its registered window.
- S06 remains an honest 1-FP/1-FN boundary case under the strict `<25%` rule and 10-second frame cadence; this ADR does not change alert thresholds.
