# Track A fairness evaluation (A4)

- Seed: `42`
- Registered `must_fire` events: **11**
- Global tolerance: `10.0 s` (sampling interval `10.0 s`)
- Ground-truth windows were not edited.

## v1/v2 rescored under identical definitions

| Run | Mode | Event recall | Alerts matching truth / total | Alert precision | Redundant alerts | FPs | Missed events |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 | strict | 5/11 (45.5%) | 5/7 | 71.4% | 0 | 2 | 6 |
| v1 | tolerant | 5/11 (45.5%) | 5/7 | 71.4% | 0 | 2 | 6 |
| v2 | strict | 10/11 (90.9%) | 10/11 | 90.9% | 0 | 1 | 1 |
| v2 | tolerant | 11/11 (100.0%) | 11/11 | 100.0% | 0 | 0 | 0 |

## FP/FN breakdown

### v1 strict

| Kind | Scenario | Alert/event | Cause |
|---|---|---|---|
| FN | S02_midnight_loiter | R_RESTRICTED_PERSON 2026-03-04T00:01:00..2026-03-04T00:01:00 (main_gate) | The v1 pipeline predates the immediate restricted-person rule registered in A3. |
| FN | S03_slow_casing | R_RESTRICTED_PERSON 2026-03-07T23:47:00..2026-03-07T23:47:00 (main_gate) | The v1 pipeline predates the immediate restricted-person rule registered in A3. |
| FN | S03_slow_casing | R_RESTRICTED_PERSON 2026-03-08T00:02:00..2026-03-08T00:02:00 (main_gate) | The v1 pipeline predates the immediate restricted-person rule registered in A3. |
| FN | S03_slow_casing | R_RESTRICTED_PERSON 2026-03-08T00:19:00..2026-03-08T00:19:00 (main_gate) | The v1 pipeline predates the immediate restricted-person rule registered in A3. |
| FP | S06_low_battery | low_battery at 2026-03-11T06:30:00 (S06_low_battery:F000180) | The pre-fix stepwise battery timeline stayed at 27% through 06:29:50, then jumped to 23% at 06:30, after the registered window. |
| FN | S06_low_battery | low_battery 2026-03-11T06:20:00..2026-03-11T06:25:00 (dock) | The pre-fix stepwise timeline had no battery sample below 25% in the registered 06:20-06:25 window. |
| FP | S07_gps_drift | telemetry_unreliable at 2026-03-12T10:00:00 (S07_gps_drift:F000000) | The pre-fix 40 m drift modifier forced HDOP to 5 from elapsed second zero, so its transition alert occurred at 10:00, before the registered window. |
| FN | S07_gps_drift | telemetry_unreliable 2026-03-12T10:10:00..2026-03-12T10:20:00 (unknown) | The pre-fix 40 m drift modifier forced HDOP to 5 from elapsed second zero, so its transition alert occurred at 10:00, before the registered window. |

### v1 tolerant

| Kind | Scenario | Alert/event | Cause |
|---|---|---|---|
| FN | S02_midnight_loiter | R_RESTRICTED_PERSON 2026-03-04T00:01:00..2026-03-04T00:01:00 (main_gate) | The v1 pipeline predates the immediate restricted-person rule registered in A3. |
| FN | S03_slow_casing | R_RESTRICTED_PERSON 2026-03-07T23:47:00..2026-03-07T23:47:00 (main_gate) | The v1 pipeline predates the immediate restricted-person rule registered in A3. |
| FN | S03_slow_casing | R_RESTRICTED_PERSON 2026-03-08T00:02:00..2026-03-08T00:02:00 (main_gate) | The v1 pipeline predates the immediate restricted-person rule registered in A3. |
| FN | S03_slow_casing | R_RESTRICTED_PERSON 2026-03-08T00:19:00..2026-03-08T00:19:00 (main_gate) | The v1 pipeline predates the immediate restricted-person rule registered in A3. |
| FP | S06_low_battery | low_battery at 2026-03-11T06:30:00 (S06_low_battery:F000180) | The pre-fix stepwise battery timeline stayed at 27% through 06:29:50, then jumped to 23% at 06:30, after the registered window. |
| FN | S06_low_battery | low_battery 2026-03-11T06:20:00..2026-03-11T06:25:00 (dock) | The pre-fix stepwise timeline had no battery sample below 25% in the registered 06:20-06:25 window. |
| FP | S07_gps_drift | telemetry_unreliable at 2026-03-12T10:00:00 (S07_gps_drift:F000000) | The pre-fix 40 m drift modifier forced HDOP to 5 from elapsed second zero, so its transition alert occurred at 10:00, before the registered window. |
| FN | S07_gps_drift | telemetry_unreliable 2026-03-12T10:10:00..2026-03-12T10:20:00 (unknown) | The pre-fix 40 m drift modifier forced HDOP to 5 from elapsed second zero, so its transition alert occurred at 10:00, before the registered window. |

### v2 strict

| Kind | Scenario | Alert/event | Cause |
|---|---|---|---|
| FP | S06_low_battery | low_battery at 2026-03-11T06:25:10 (S06_low_battery:F000151) | The alert is 10 seconds after the unchanged window: sampled battery first falls below 25% at 06:25:10. |
| FN | S06_low_battery | low_battery 2026-03-11T06:20:00..2026-03-11T06:25:00 (dock) | The alert is 10 seconds after the unchanged window: sampled battery first falls below 25% at 06:25:10. |

### v2 tolerant

No false positives or missed events.

## S02/S03/S05 dwell sweep

Dwell remains configurable for this isolated experiment; the production default stays 300 s.

| Dwell (s) | Scenario | Alerts | Loiter alerts | Loiter latency (s) | FP alerts |
|---:|---|---:|---:|---:|---:|
| 60 | S01_normal_day | 0 | 0 | — | 0 |
| 60 | S02_midnight_loiter | 2 | 1 | 60.0 | 0 |
| 60 | S03_slow_casing | 7 | 3 | — | 3 |
| 60 | S05_cat_at_night | 0 | 0 | — | 0 |
| 120 | S01_normal_day | 0 | 0 | — | 0 |
| 120 | S02_midnight_loiter | 2 | 1 | 120.0 | 0 |
| 120 | S03_slow_casing | 6 | 2 | — | 2 |
| 120 | S05_cat_at_night | 0 | 0 | — | 0 |
| 300 | S01_normal_day | 0 | 0 | — | 0 |
| 300 | S02_midnight_loiter | 2 | 1 | 300.0 | 0 |
| 300 | S03_slow_casing | 4 | 0 | — | 0 |
| 300 | S05_cat_at_night | 0 | 0 | — | 0 |

| Dwell (s) | S01 alerts/day | 14-day history alerts/day |
|---:|---:|---:|
| 60 | 0.0 | 0.0 |
| 120 | 0.0 | 0.0 |
| 300 | 0.0 | 0.0 |

## Held-out results (separate; evaluated once)

Evaluated once with the current config; excluded from tuning and Track A totals.

| Scenario | Seed | Mode | Event recall | Alert precision | Alerts | Redundant | FP | FN |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| S11_heldout_fence_climb | 111 | strict | 1/1 (100.0%) | 100.0% | 1 | 0 | 0 | 0 |
| S12_heldout_lookalike_truck | 112 | strict | 1/1 (100.0%) | 100.0% | 1 | 0 | 0 | 0 |
| S13_heldout_animal_night | 113 | strict | 0/0 (n/a) | n/a | 0 | 0 | 0 | 0 |
| S14_heldout_daytime_car | 114 | strict | 0/0 (n/a) | n/a | 0 | 0 | 0 | 0 |
| HELD-OUT TOTAL | — | strict | 2/2 (100.0%) | 100.0% | 2 | 0 | 0 | 0 |
| S11_heldout_fence_climb | 111 | tolerant | 1/1 (100.0%) | 100.0% | 1 | 0 | 0 | 0 |
| S12_heldout_lookalike_truck | 112 | tolerant | 1/1 (100.0%) | 100.0% | 1 | 0 | 0 | 0 |
| S13_heldout_animal_night | 113 | tolerant | 0/0 (n/a) | n/a | 0 | 0 | 0 | 0 |
| S14_heldout_daytime_car | 114 | tolerant | 0/0 (n/a) | n/a | 0 | 0 | 0 | 0 |
| HELD-OUT TOTAL | — | tolerant | 2/2 (100.0%) | 100.0% | 2 | 0 | 0 | 0 |

## [USER-OWNED] decisions

- [USER-OWNED] Confirm whether the global 10-second tolerance should be the official evaluation policy; strict 0-second scores remain alongside it.
- [USER-OWNED] Recommend retaining 300-second loiter dwell: it avoids S03's 2-3 false loiter alerts in the 60/120-second runs, at the explicit cost of a 300-second S02 escalation delay. Confirm or choose 60/120 seconds.

Held-out variants were not used for threshold selection. All results are synthetic and are not real-footage accuracy claims.
