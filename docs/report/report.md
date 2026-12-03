# Corvus Project Report

[USER-OWNED: rewrite this report in your own words before submission.]

## Problem and assumptions

Corvus is a fixed-property monitoring prototype for private gate and driveway footage. Track A uses
the local synthetic scenario runner with registered ground truth for reproducible evaluation. The
only real footage staged is the open-licensed Internet Archive clip
`open_betts_park_anerley_videos_3`, visibly an empty park lawn and path rather than a residential
scene. The user confirmed the note and `yard_zone`; wall-clock mapping is assumed and telemetry is
simulated. The clip is a one-clip sanity check, not a representative residential sample.

## Design

The pipeline separates scenario generation, perception, keyframe gating, entity tracking, rule and
habit reasoning, memory/indexing, and evidence-grounded agent answers. Architecture diagrams are in
`docs/architecture.md` and `docs/diagrams/`.

## Tool choices and impact

YOLO nano and ByteTrack were implemented for local Track B detection. Groq vision and language
providers are configuration-driven, with mock providers retained for tests. SQLite and FTS5 provide
the demonstrable local index. Live Groq text tool-calling answered five demonstration questions;
all emitted frame/alert citations were checked against SQLite. The real VLM frame evaluation was
run with Groq `qwen/qwen3.8-27b`; it processed 23/60 frames before the provider's token-per-day
limit stopped it. Twenty-two responses were valid JSON. The later offline score reused exactly
those 22 cached responses (22 cache hits and zero API calls). On the top-down schematic sample,
object recall and color accuracy were 0; JSON validity was 22/22 (100%) among answered responses,
excluding the quota-limited invocation. No object predictions
were produced, so class accuracy, hallucination and unknown rates are not measurable. Captions
describe floor plans, panels and drone markers, consistent with an out-of-distribution render.
Fresh latency is unavailable for cached scoring. The run guard limits each VLM instance to 15 API
attempts and 40,000 estimated tokens and reports waits separately from successful-call latency.
Five actual captions are in `results/vlm_on_rendered.md`.

## Indexing

The synthetic 200k-frame benchmark measured 77,642,094 bytes for the gated index and 92,129,905 bytes
for the ungated index. Gated semantic p50 was 157.144 ms; ungated semantic p50 was 1,127.545 ms.
The source is `results/scale_bench.csv` and `results/scale_bench.json`.

## Alerting worked example

S02 requires a person in `main_gate` during restricted hours. The 300-second loiter dwell is accepted
as the default decision. Ground-truth windows were not edited. The retained ADR is
`docs/adr/0003-loiter-dwell-and-ground-truth.md`.

## Results

- 157 pytest tests passed.
- Ruff passed all checks.
- Demo completed and indexed `data/corvus.db`.
- Live Groq agent: 5/5 demo questions completed with valid citations; see
  `results/agent_transcripts/transcripts.json`.
- Rendered-frame Groq VLM (`qwen/qwen3.8-27b`): initial run selected 60, processed 23, with 22
  answered valid JSON responses and one quota-limited invocation. The corrected validity is 22/22
  (100%) among answered responses; the exact original HTTP retry-attempt counts were not retained.
  Offline rescoring used 22 cache entries and zero API calls; see `results/vlm_on_rendered.json`
  and `.md`.
- Real park clip: the one open-licensed clip and confirmed note/zones pass `clips check`.
- The park clip ran end to end through the real detector, tracker and zones; Groq VLM captions covered 1 of 14 frames because of the free-tier daily token limit; the remaining frames are detector-only.
- Cache-only continuation resumed at frame 10 and completed all 14 frames: 0 tracks, 4 keyframes,
  0 cache hits in the continuation, 13 frames marked `vlm_skipped_quota`, and 0 alerts. The one
  caption is the earlier successful Groq answer; the cache-only run made zero Groq requests.
  Cumulative saved counts are 7 API attempts, 1 answered valid result, and 1 rate-limited
  invocation; retry-level 429 counts were not persisted. JSON validity is 1/1 (100%) over answered
  results. Historical successful-call median latency was 422.95 ms; accumulated wait was 954 s.
  The empty-scene note matched: no tracks and no alerts. See `data/real/live/state.json`.
- A-E synthetic recall was 81.8%, 90.9%, 100%, 100%, and 100%.
- A-E precision was 100% in every mode.
- V3 Track A registered ground-truth events: 11. Strict v2 detected 10/11; tolerant v2 detected 11/11.
- All five red-team scripts passed after the cold-start fix.

Sources: `results/ablation.csv`, `results/track_a_eval_v3.md`, `results/redteam.md`, and
`results/scale_bench.csv`.

## Failures and lessons

- The cold-start habit-surprise scorer falsely emitted an alert without zone history; it now requires
  zone-specific baseline history.
- The strict v2 S06 battery alert was 10 seconds beyond the written window, while the accepted global
  10-second tolerance resolved it.
- The one real clip shows a park lawn/path, not a residential scene; its note and zones are
  user-confirmed. Groq's first urllib request returned HTTP 403 with body `error code: 1010`.
  Adding a descriptive User-Agent and a 32x32 check image fixed the transport. The latest `groq
  check` passed after a 17-second provider wait with two API attempts and 486.6 ms
  successful-call latency.
- The 60-frame VLM run stopped after 23 frames on `rate_limit_exceeded`: 200,000 TPD limit,
  199,943 used, 2,332 requested. The cache-only rescore made no further image calls.
- The park run completed the detector/tracker/zone path in cache-only resume mode. The quota
  prevented additional VLM calls; no frames were sent to Groq during the continuation.

## Limitations

Track A is synthetic with ground truth; real footage is a single open-licensed park clip; the
wall-clock is assumed; telemetry is simulated; VLM caption coverage on the park clip is 1/14 due
to the free-tier quota, and rendered-frame VLM evaluation is cache-only. These results do not
generalize to real deployments. The top-down schematic
renders were poorly recognized by the real VLM. [USER-OWNED: review these limits for your specific
submission.]

## Future work

Photorealistic renders or real drone footage, a local VLM fallback, a paid tier for larger runs,
real telemetry, calibrated zones, stronger re-identification, multi-drone support, and safety/legal
review remain future work.

## AI assistance

AI assistance was used for code generation, test drafting, evaluation scripts, and report/document
drafting. Human review remains required for all technical and legal claims.
[USER-OWNED: describe your personal role and verification.]
