# Corvus Results Summary

## Final verification

| Check | Result | Evidence |
|---|---:|---|
| Full pytest suite | 157 passed; 1 dependency deprecation warning | `python -m pytest -q` |
| Ruff | All checks passed | `python -m ruff check .` |
| Demo | Indexed existing database successfully | `python -m app.cli demo` |
| Requirements | All entries are version-pinned with `==` | `requirements.txt` |
| `.env` ignore rule | Present | `.gitignore` |
| Embedded credential scan | No credential-shaped values found outside `.env` in scanned text files | Final workspace scan |

This workspace is not a Git repository, so repository history or an index of committed files could
not be audited. Do not treat the workspace scan as a Git-history audit.

## Track A synthetic evaluation

Track A is synthetic with registered ground truth. These results do not generalize to real
deployments.

Source: `results/ablation.csv`.

| Mode | Event recall | Alert precision | Keyframes |
|---|---:|---:|---:|
| A rules | 81.8% (9/11) | 100% | 1689/8652 |
| B habits | 90.9% (10/11) | 100% | 1689/8652 |
| C hypotheses | 100% (11/11) | 100% | 1689/8652 |
| D skeptic | 100% (11/11) | 100% | 1689/8652 |
| E gating off | 100% (11/11) | 100% | 8652/8652 |

Fairness source: `results/track_a_eval_v3.md`.

- Registered must-fire ground-truth events: 11.
- v2 strict: recall 10/11 (90.9%), precision 10/11 (90.9%), 1 FP and 1 FN.
- v2 tolerant: recall 11/11 (100%), precision 100%, 0 FP and 0 FN.
- Held-out strict/tolerant scores: 2 positive events, 100% recall and precision.

## Index and red-team numbers

Scale source: `results/scale_bench.csv` and `results/scale_bench.json`.

- At 200k frames: gated index 77,642,094 bytes; ungated index 92,129,905 bytes.
- Semantic p50: gated 157.144 ms; ungated 1,127.545 ms.
- Machine: Windows 11, Intel64 Family 6 Model 154, 12 logical CPUs, Python 3.12.1.

Red-team source: `results/redteam.md`. Injection, phantom person, duplicate-alert spam, GPS drift,
and cold-start cases all passed after the cold-start fix.

## Real footage and VLM

- One open-licensed Public Domain Internet Archive clip is staged:
  `open_betts_park_anerley_videos_3`, visibly a park lawn and path, not a residential scene.
- Clip file size: 4,617,686 bytes. Contact sheet and zone overlay preview are in
  `results/clip_review/`.
- One clip's metadata/file/zones pass `python -m app.cli clips check`; the user confirmed its note
  and zones. The Groq vision check passed. Strict-real resumed from frame 10 in cache-only mode,
  without restarting or making provider calls.
- The park clip ran end to end through the real detector, tracker and zones; Groq VLM captions covered 1 of 14 frames because of the free-tier daily token limit; the remaining frames are detector-only.
- Park result: 14 frames, 0 tracks, 4 keyframes, 0 cache hits in the continuation, 13 frames marked
  `vlm_skipped_quota`, 0 alerts, and 0 additional Groq calls. The existing caption matched the
  confirmed empty-scene note; no detector track or alert was found. The saved history has 7
  attempted API calls, 1 answered valid response, and 1 rate-limited invocation; JSON validity is
  1/1 (100%) over answered results. Exact retry-level 429 counts were not persisted. Successful-call
  median was 422.95 ms and accumulated prior wait was 954 s.
- Wall-clock is assumed; telemetry is simulated.
- Rendered-frame VLM (`qwen/qwen3.8-27b`): 60 selected, 23 processed; 22 answered valid responses,
  1 quota-limited invocation; corrected JSON validity 22/22 (100%). The offline rescore had 22
  cache hits and 0 API calls. Original HTTP retry-attempt counts were not retained; see `results/vlm_on_rendered.json` and
  `results/vlm_on_rendered.md`.
- Measured metrics: object recall 0, color accuracy 0, JSON validity 100% among answered responses,
  median latency
  unavailable for cached scoring; class accuracy, hallucination rate and unknown rate were
  unmeasured. Five captions are available in the VLM report.
- Park saved-state evidence: `data/real/live/state.json` and the 14-frame
  `live_detections.jsonl`; only one frame has `real_vlm` provenance, while the other 13 are
  detector-only and marked `vlm_skipped_quota`.

## Real Groq text-agent demo

Source: `results/agent_transcripts/transcripts.json`.

- 5/5 requested questions completed with live Groq tool-calling.
- 5/5 interactions have frame/alert citations validated against SQLite.
- The truck query reports an explicit sample: 8 of 432 indexed frame matches, not a complete list.
- The 00:01 question identifies the S02 restricted-person alert and its cited evidence frame.
- Agent data is from the simulated/indexed database, not the park clip.

## Required caveats

Track A is synthetic with ground truth; real footage is a single open-licensed park clip; the
wall-clock is assumed; telemetry is simulated; rendered-frame VLM evaluation is cache-only and
partial due to quota exhaustion; strict-real VLM caption coverage is partial, while the real
detector/tracker/zones pass completed. Results do not generalize to real deployments. The report
and voiceover drafts still contain `[USER-OWNED]` sections that
require personal review and rewriting.

## Hand checklist

- [x] Review the contact sheet and confirm the ground-truth note and zones together.
- [x] Resolve the Groq HTTP 403 transport issue and verify `python -m app.cli groq check`.
- [ ] Before sending any images, check Groq's limits page; then use `--resume --vlm-mode live
  --vlm-call-cap 6` to fill missing keyframe captions from the completed cache-only replay.
- [ ] Revisit any remaining rendered-frame sample only if desired; the cached-only scores use 22
  valid responses and made no API calls.
- [ ] Review open-license attribution, privacy/consent, and model/checkpoint rights.
- [ ] Rewrite all `[USER-OWNED]` report passages and record personal contributions.
