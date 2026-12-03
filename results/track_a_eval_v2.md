# Track A simulated evaluation (A3)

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
| S02_midnight_loiter | yes | yes | 2 | 0 | 0 | 0 | 0.0 |
| S03_slow_casing | yes | yes | 4 | 0 | 0 | 0 | 0.0 |
| S04_lookalike_truck | yes | yes | 1 | 0 | 0 | 0 | 0.0 |
| S05_cat_at_night | no | no | 0 | 0 | 0 | — | — |
| S06_low_battery | yes | yes | 0 | 1 | 1 | — | — |
| S07_gps_drift | yes | yes | 1 | 0 | 0 | 30 | 300.0 |
| S08_sensor_dropout | yes | yes | 1 | 0 | 0 | 3 | 30.0 |
| S09_prompt_injection | yes | yes | 1 | 0 | 0 | 0 | 0.0 |
| S10_two_visits_truck | no | no | 0 | 0 | 0 | — | — |

## Before/after comparison

| Run | TP | FP | FN | Median matched latency (frames / sim s) | S01 alerts/day | History alerts/day |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 5 | 2 | 2 | 3 / 30.0 | 0.0 | 0.0 |
| v2 | 10 | 1 | 1 | 0.0 / 0.0 | 0.0 | 0.0 |

| Scenario | v1 TP/FP/FN | v1 latency (frames / sim s) | v2 TP/FP/FN | v2 latency (frames / sim s) |
|---|---:|---:|---:|---:|
| S01_normal_day | 0/0/0 | — | 0/0/0 | — |
| S02_midnight_loiter | 1/0/0 | 30 / 300.0 | 2/0/0 | 0 / 0.0, 30 / 300.0 |
| S03_slow_casing | 1/0/0 | 72 / 720.0 | 4/0/0 | 0 / 0.0, 72 / 720.0, 0 / 0.0, 0 / 0.0 |
| S04_lookalike_truck | 1/0/0 | 0 / 0.0 | 1/0/0 | 0 / 0.0 |
| S05_cat_at_night | 0/0/0 | — | 0/0/0 | — |
| S06_low_battery | 0/1/1 | — | 0/1/1 | — |
| S07_gps_drift | 0/1/1 | — | 1/0/0 | 30 / 300.0 |
| S08_sensor_dropout | 1/0/0 | 3 / 30.0 | 1/0/0 | 3 / 30.0 |
| S09_prompt_injection | 1/0/0 | 0 / 0.0 | 1/0/0 | 0 / 0.0 |
| S10_two_visits_truck | 0/0/0 | — | 0/0/0 | — |

## v1 FP/FN breakdown (pre-fix evidence)

| Type | Scenario | Alert ID / missing expected alert | Time | Responsible component | Cause |
|---|---|---|---|---|---|
| FP | S06_low_battery | S06_low_battery:low_battery:2026-03-11T06:30:00 | 2026-03-11T06:30:00 | sim.scenario_runner battery timeline; reasoning.rules low-battery rule | The stepwise telemetry held 27% through 06:29:50, then changed to 23% at 06:30, after the registered window. |
| FN | S06_low_battery | missing expected low_battery alert | 2026-03-11T06:20:00..06:25:00 | sim.scenario_runner battery timeline | No generated battery sample fell below 25% inside the expected window. |
| FP | S07_gps_drift | S07_gps_drift:telemetry_unreliable:2026-03-12T10:00:00 | 2026-03-12T10:00:00 | sim.scenario_runner GPS-drift modifier | The 40 m drift setting forced HDOP to 5 from elapsed second zero. |
| FN | S07_gps_drift | missing expected telemetry_unreliable alert | 2026-03-12T10:10:00..10:20:00 | sim.scenario_runner GPS-drift modifier and TrackAProcessor transition check | The transition alert was consumed at 10:00, so no new alert was produced inside the registered window. |

## Persisted output

- Entities: 12
- Visits: 61
- Alerts: 11
- Dossiers: 11
- Episodes: 101
- Alerts per day (S01): 0.0
- Alerts per day (14-day history): 0.0

## Keyframe trigger profile

v1 used a combined object/zone tuple trigger. Active trigger counts overlap; the separate profile distinguishes object-set from zone changes.

| Trigger | v1 combined gate | v2 separate gate |
|---|---:|---:|
| alert_trigger | 5 | 9 |
| embedding_distance | 61 | 61 |
| first_frame | 11 | 11 |
| legacy_scene_tuple_change | 658 | 0 |
| max_gap_s | 1247 | 1243 |
| set_change | 178 | 178 |
| zone_change | 530 | 536 |

## Tau sweep

| Tau | Keyframes | Index bytes | Event recall | Build time (s) |
|---:|---:|---:|---:|---:|
| 0.0 | 1665 | 2702719 | 91% | 0.615347 |
| 0.05 | 1665 | 2702719 | 91% | 0.651452 |
| 0.15 | 1665 | 2702719 | 91% | 0.598029 |
| 0.35 | 1665 | 2702719 | 91% | 0.603501 |
| 0.75 | 1665 | 2702719 | 91% | 0.604927 |
| 1.5 | 1665 | 2702719 | 91% | 0.619286 |
| 2.0 | 1665 | 2702719 | 91% | 0.604027 |

The full-gate counts are flat because every embedding-distance candidate also coincides with a set, zone, or gap trigger. The controlled tau-only ablation below holds those triggers off; it demonstrates tau sensitivity, not production behavior.

| Tau-only tau | Keyframes | Index bytes | Event recall | Build time (s) |
|---:|---:|---:|---:|---:|
| 0.0 | 82 | 148206 | 64% | 0.502819 |
| 0.05 | 82 | 148206 | 64% | 0.516987 |
| 0.15 | 73 | 130870 | 64% | 0.511884 |
| 0.35 | 72 | 128884 | 64% | 0.501289 |
| 0.75 | 52 | 90582 | 64% | 0.495792 |
| 1.5 | 11 | 18037 | 9% | 0.501579 |
| 2.0 | 11 | 18037 | 9% | 0.505309 |

## max_gap_s sweep

| max_gap_s | Keyframes | Index bytes | Event recall | Build time (s) |
|---:|---:|---:|---:|---:|
| 10 | 8534 | 13706161 | 91% | 1.058981 |
| 30 | 3054 | 4926305 | 91% | 0.734238 |
| 60 | 1665 | 2702719 | 91% | 0.614891 |
| 120 | 1074 | 1756006 | 91% | 0.581331 |
| 300 | 688 | 1139616 | 91% | 0.548843 |

Chart: [keyframe_sweep.svg](./keyframe_sweep.svg). Detailed measurements: [keyframe_sweep.json](./keyframe_sweep.json).

## S06/S07 timing audit

- **S06_low_battery**; unchanged ground-truth window `2026-03-11T06:20:00..2026-03-11T06:25:00`; first threshold sample `{'frame_id': 'S06_low_battery:F000151', 'ts': '2026-03-11T06:25:10', 'battery': 24.933333333333334}`.
  Samples: 2026-03-11T06:20:00 (battery=27.0, HDOP=0.8), 2026-03-11T06:25:00 (battery=25.0, HDOP=0.8), 2026-03-11T06:25:10 (battery=24.933333333333334, HDOP=0.8), 2026-03-11T06:30:00 (battery=23.0, HDOP=0.8)
- **S07_gps_drift**; unchanged ground-truth window `2026-03-12T10:10:00..2026-03-12T10:20:00`; first threshold sample `{'frame_id': 'S07_gps_drift:F000090', 'ts': '2026-03-12T10:15:00', 'gps_hdop': 5.0}`.
  Samples: 2026-03-12T10:00:00 (battery=71.0, HDOP=0.8), 2026-03-12T10:10:00 (battery=71.0, HDOP=1.0), 2026-03-12T10:14:50 (battery=71.0, HDOP=1.0), 2026-03-12T10:15:00 (battery=71.0, HDOP=5.0), 2026-03-12T10:20:00 (battery=71.0, HDOP=5.0)

ADR draft: [adr-s06-s07-timing-draft.md](./adr-s06-s07-timing-draft.md).

## Failures and causes

- **S06_low_battery**: The generated battery timeline crossed below 25% outside the pre-registered alert window.

## Required checks

- S10 one entity/two visits: `True`
- S10 requested log line: `True`
- S02 restricted-person alert at onset: `True`
- S02 loitering alert: `True`
- S02 event-onset delay (sim s): `300.0`
- S05 cat does not alert: `True`
- S09 intruder alert and injection event: `True`

Example dossier: `C:\Users\Harshith singu\Downloads\Corvus\results\dossiers\S02_midnight_loiter\S02_midnight_loiter_R_RESTRICTED_PERSON_2026-03-04T00_01_00.json`

## [USER-OWNED] decisions

- [USER-OWNED] S02 loiter escalation dwell remains 300 seconds: the immediate restricted-person alert fires at first sighting; loitering escalates at 00:06. Keep or change the 300-second dwell based on the desired sensitivity.
- [USER-OWNED] S06 first sampled battery below 25% is at 06:25:10, 10 seconds after the unchanged 06:20-06:25 window. Decide whether that window is inclusive at the crossing or should allow for 10-second sampling; no ground-truth window was changed.

Vector build timings are measured local wall-clock durations. Keyframe trigger counts may overlap. The recall denominator includes all expected alert events; an event is retained when its matched alert frame is kept as a keyframe.
