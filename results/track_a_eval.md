# Track A simulated evaluation

- Seed: `42`
- Frames processed: 8534
- History events processed: 52
- Database: `C:\Users\Harshith singu\Downloads\Corvus\data\corvus.db`

## P4-P6 call-path audit

| Component | Status | Implementation | `process_frame` / stream call |
|---|---|---|---|
| P4 entity tracking | DONE | memory/entities.py; app/track_a.py | TrackAProcessor.process_frame calls EntityTracker.observe and persists entity observations. |
| P5 rules and telemetry checks | DONE | reasoning/rules.py; app/track_a.py | process_frame evaluates actor, battery, GPS-quality, and telemetry-gap candidates. |
| P5 habits | DONE | reasoning/habits.py | History events train HabitModel before the stream; the model is used by process_frame. |
| P5 hypothesis board | DONE | reasoning/hypotheses.py | process_frame observes repeated main-gate approach/retreat evidence. |
| P5 surprise scoring | DONE | reasoning/surprise.py | process_frame scores new truck visits against the trained habits. |
| P5 skeptic | DONE | reasoning/skeptic.py | process_frame checks candidates before accepting alerts. |
| P5 dedupe | DONE | reasoning/dedupe.py | process_frame applies alert cooldown/deduplication before persistence. |
| P5 active perception | DONE | reasoning/active_perception.py | process_frame requests a view recommendation for each detection. |
| P5 dossier | DONE | reasoning/dossier.py | process_frame builds and persists a dossier for each accepted alert. |
| P6 consolidation | DONE | memory/consolidation.py | Not called directly by process_frame; the post-stream pass consolidates collected MemoryEvents. |
| P6 summaries | DONE | memory/summary.py | Not called directly by process_frame; the post-stream pass writes hourly, daily, and period summaries. |

## Scenario evaluation

| Scenario | Expected alert | Fired | TP | FP | FN | Latency (frames) | Latency (sim s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S01_normal_day | no | no | 0 | 0 | 0 | — | — |
| S02_midnight_loiter | yes | yes | 1 | 0 | 0 | 30 | 300.0 |
| S03_slow_casing | yes | yes | 1 | 0 | 0 | 72 | 720.0 |
| S04_lookalike_truck | yes | yes | 1 | 0 | 0 | 0 | 0.0 |
| S05_cat_at_night | no | no | 0 | 0 | 0 | — | — |
| S06_low_battery | yes | yes | 0 | 1 | 1 | — | — |
| S07_gps_drift | yes | yes | 0 | 1 | 1 | — | — |
| S08_sensor_dropout | yes | yes | 1 | 0 | 0 | 3 | 30.0 |
| S09_prompt_injection | yes | yes | 1 | 0 | 0 | 0 | 0.0 |
| S10_two_visits_truck | no | no | 0 | 0 | 0 | — | — |

## Persisted output

- Entities: 12
- Visits: 61
- Alerts: 7
- Dossiers: 7
- Episodes: 101
- Alerts per day (S01): 0.0
- Alerts per day (14-day history): 0.0

## Keyframe measurements

| Tau | Keyframes | Vector bytes | Event recall | Build time (s) |
|---:|---:|---:|---:|---:|
| 0.15 | 1663 | 2699571 | 71% | 0.588864 |
| 0.25 | 1663 | 2699571 | 71% | 0.60314 |
| 0.35 | 1663 | 2699571 | 71% | 0.586477 |
| 0.6 | 1663 | 2699571 | 71% | 0.575295 |

## Failures and causes

- **S06_low_battery**: The generated battery timeline crossed below 25% outside the pre-registered alert window.
- **S07_gps_drift**: The generated HDOP was already unreliable before the pre-registered window, so the transition alert fell outside it.

## Required checks

- S10 one entity/two visits: `True`
- S10 requested log line: `True`
- S02 loitering alert: `True`
- S02 event-onset delay (sim s): `300.0`
- S05 cat does not alert: `True`
- S09 intruder alert and injection event: `True`

Example dossier: `C:\Users\Harshith singu\Downloads\Corvus\results\dossiers\S02_midnight_loiter\S02_midnight_loiter_loitering_2026-03-04T00_06_00.json`

## [USER-OWNED] decisions

- S02: Keep the tested 300-second loiter dwell (alert at 00:06, inside the 00:01-00:08 ground-truth window), or define an onset alert near 00:01.
- S06: Align the battery timeline so it crosses below 25% in 06:20-06:25, or revise that pre-registered window.
- S07: Specify when the 40 m GPS drift begins, or revise the 10:10-10:20 window; current generated HDOP is unreliable from 10:00.

Vector build timings are measured local wall-clock durations. The event-recall denominator is the number of expected alert events in scenario ground truth; an event is retained when its matched alert frame is kept as a keyframe.
