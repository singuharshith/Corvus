# Corvus

Corvus is a drone security analyst agent prototype for fixed-property video.
It indexes frames, tracks entities, builds evidence-backed incident dossiers, and answers questions.
Track A is synthetic; one open-licensed park clip is a negative control, not a deployment evaluation.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m app.cli demo
python -m app.web
```

Python 3.11 or newer is required. The demo and dashboard run without Groq credentials. Keep a
real `.env` local; the quick-start copy command does not overwrite an existing one.

## Demo recording commands

The combined 7–8 minute recording script is [docs/demo_scripts/combined_7min.md](docs/demo_scripts/combined_7min.md).
These PowerShell commands prepare and show its sections without making live Groq calls:

```powershell
# Architecture, index, and dashboard
python -m app.cli demo
python -m app.web

# Simulated incident and its saved evidence dossier
Get-Content results/dossiers/S02_midnight_loiter/S02_midnight_loiter_R_RESTRICTED_PERSON_2026-03-04T00_01_00.json

# Three agent questions, replayed from the saved validated transcript
python -c "import json; d=json.load(open('results/agent_transcripts/transcripts.json', encoding='utf-8')); [print(x['question'] + '\n' + x['answer'] + '\nEvidence: ' + ', '.join(x['citations'])) for x in d['interactions'] if x['question'] in {'show all truck events', 'what objects were in the video?', 'why did you alert at 00:01'}]"

# Park-clip negative control: inspect the saved replay, without resending images
python -m app.cli clips check
python -c "import json; s=json.load(open('data/real/live/state.json', encoding='utf-8')); print({k:s.get(k) for k in ('frames_processed','keyframes','entities_tracked','vlm_captioned_frames','vlm_skipped_quota_frames','alerts_fired')})"

# Existing charts and documented failures
Start-Process results/scale_size.png
Start-Process results/scale_latency.png
Start-Process results/scale_context.png
Get-Content results/vlm_on_rendered.md
Get-Content results/redteam.md
```

`python -m app.web` starts the local dashboard at `http://127.0.0.1:8765`; leave it running while
recording. Do not rerun strict-real from frame zero for this demonstration.

## Limitations and honesty notes

- Track A uses synthetic scenarios and registered ground truth; its scores are not field results.
- The only real footage is one open-licensed park clip, used as an empty-scene negative control,
  not as residential or drone-surveillance evidence.
- The Groq VLM captioned 1 of 14 park frames because of the free-tier daily quota; the other 13 are
  detector-only. The cache-only completion made zero Groq calls.
- The VLM failed to recognize objects in schematic top-down renders; cached evaluation measured
  0 object recall. Do not tune the renderer to this result.
- The clip's wall-clock is assumed, and its telemetry is simulated.
- Results do not generalize to real deployments. Recheck model, checkpoint, footage, and license
  rights before redistribution or commercial use.

## Streamlit deployment

For Streamlit Community Cloud, deploy `streamlit/streamlit_app.py` (not `app/web.py`) and select
**Python 3.12** in Advanced settings (recommended). The deployment dependencies also support
Python 3.14 with the current Pillow pin. The Streamlit entry point uses the smaller
[streamlit/requirements.txt](streamlit/requirements.txt), avoiding the Torch/vision packages used only by the
local detector workflow. The hosted app builds a compact synthetic S02 incident index on startup;
it does not include the local park clip or `.env`. Groq is optional and uses only a key entered for
an individual question. If your existing Streamlit app points to `app/web.py`, create a new app
with the entry point above; that file is a local HTTP server, not a Streamlit script.

To run it locally after installing those app dependencies:

```powershell
python -m pip install -r streamlit/requirements.txt
python -m streamlit run streamlit/streamlit_app.py
```

## Optional Groq models

The dashboard at `http://127.0.0.1:8765` also accepts a Groq API key in the “Groq connection”
panel. A saved key is held only in server memory for that browser session and sent as an
HttpOnly/SameSite cookie, never written to `.env`, the database, chat text, or the page source.
Remove it with “Remove” or close/restart the dashboard server. If no browser key is saved, the
offline mock LLM remains the default.

Groq requests are opt-in. Set providers and credentials in local `.env`; never put a real key in
`.env.example` or commit `.env`. The vision model ID is in `config/default.yaml` and can be
overridden with `CORVUS_GROQ_VLM_MODEL`:

```dotenv
CORVUS_LLM_PROVIDER=groq
CORVUS_VLM_PROVIDER=groq
GROQ_API_KEY=
CORVUS_GROQ_VLM_MODEL=qwen/qwen3.8-27b
CORVUS_GROQ_AGENT_MODEL=qwen/qwen3.8-27b
```

The model IDs are configuration, not hard-coded defaults. The selected `qwen/qwen3.8-27b` model
supports vision, tool calling, and JSON mode in the current
[Groq vision](https://console.groq.com/docs/vision) and
[tool-use](https://console.groq.com/docs/tool-use) documentation. Groq currently allows at most
3 images and a 20 MB request containing image input; Corvus sends one image per request and caps
the base64 image payload at 10 MiB. Vision requests are limited to sampled keyframes and crops of
newly appearing tracks. Images and prompts sent to Groq leave the device; do not enable this unless
that transfer is acceptable for the footage. The API key is never printed. Provider errors are
recorded and the affected frame is explicitly marked `vlm_failed` with detector-only provenance;
the system does not silently substitute a mock. Automated tests mock the HTTP boundary and never
call Groq.

The configured Qwen model appeared in this key's model inventory and passed a 32x32 vision probe.
The other vision model listed in Groq's docs, `meta-models/muse-spark-open`, was not in this key's
inventory and was not tested. Recheck availability for any other account.

The VLM request budget is configured in `config/default.yaml`: 15 API attempts and 40,000
estimated tokens per run (2,048 tokens per image plus estimated prompt tokens). VLM commands print
a dry-run estimate, count retries against the cap, wait for Groq's retry-after on 429 responses,
and report successful-call latency separately from waiting. Cache hits do not consume the budget.
Strict-real replay sends full frames only for keyframes.

Current rendered-frame result: the original Groq run selected 60 frames, processed 23 and returned
22 valid JSON responses before the daily quota stopped it. A later offline pass rescored only those
22 valid cached responses with **zero API calls** (22 cache hits); object recall and color accuracy
were 0, JSON validity was 22/22 (100%) among answered responses, excluding the quota-limited
invocation. The original run's exact HTTP retry-attempt counts were not retained; the cached-only
rescore made 0 API calls and scored 22 cached answers. No objects were predicted, so class accuracy,
hallucination rate and unknown rate are not measurable. Captions describe floor plans, panels and
drone markers, likely because schematic top-down renders are out of distribution for this VLM.
The offline pass reports no fresh latency measurement. See `results/vlm_on_rendered.md`.

The park clip ran end to end through the real detector, tracker and zones; Groq VLM captions covered 1 of 14 frames because of the free-tier daily token limit; the remaining frames are detector-only.

The cache-only continuation resumed at frame 10 and completed all 14 frames with 0 tracks, 4
keyframes, 0 cache hits during the continuation, 13 frames marked `vlm_skipped_quota`, and 0
alerts. The one caption is the previously answered Groq caption; no Groq request was made in the
cache-only run. The state retains 7 prior API attempts, one valid answered result, and one
rate-limited invocation; exact retry-level 429 count was not persisted. JSON validity is 1/1 (100%)
over answered results. Historical successful-call median latency is 422.95 ms and accumulated
prior wait is 954 s. See `data/real/live/state.json`.

To complete the remaining keyframe VLM pass later, first check Groq's limits page and ensure
`CORVUS_VLM_PROVIDER=groq`, `CORVUS_LLM_PROVIDER=groq`, and a local key are configured. This
command caps the run at six API attempts:

```powershell
python -m app.cli live --clip open_betts_park_anerley_videos_3 --speed 4 --strict-real --resume --vlm-mode live --vlm-call-cap 6
```

The original urllib request was denied with HTTP 403 and plain body `error code: 1010`; adding the
Corvus User-Agent and using a 32x32 check image resolved that transport issue. The latest vision
check passed after a 17-second provider wait: it used two API attempts, with 486.6 ms measured on
the successful call. The park clip note and zones are confirmed and `clips check` passes. The
previous 60-frame run encountered the 200,000-token/day limit; the later offline scoring did not
send any images. See `results/groq_vision_diagnostic.md` for the earlier model inventory and exact
probe outcomes.

Run `python -m app.cli groq check` only when you want to make a tiny live vision request to verify
the key and model. It prints a budget estimate first and may wait for a provider-requested retry
delay. This command is not part of offline tests.

## Generate and run

The no-credential simulator demo builds the evaluation index if it is missing:

```powershell
python -m app.cli demo
```

An offline live-page replay can also use a registered simulator scenario. If no processed real clip
with that name exists, the CLI streams the generated scenario with `sim_mock` provenance:

```powershell
python -m app.cli live --clip S02_midnight_loiter --speed 4
python -m app.web
```

This is a UI/software-path check, not real-video validation. For later real clips, the same
`live --clip <name> --speed 4` command resolves the ingested clip and configured zones; add
`--strict-real` only after local Groq configuration and per-clip consent are ready.

The user confirmed the note and zones. The clip shows a park lawn and path, not a residential
property. Its wall-clock is assumed and telemetry is simulated; do not generalize this one-clip
sanity check to real deployments. Do not rerun the original non-resume live command against the
completed checkpoint; it starts from frame zero.

The replay supports `--resume` for an interrupted strict-real run and for the VLM-only continuation
of a completed cache-only run, plus `--vlm-mode {live,cache-only,off}`. Cache-only mode reads the
local caption cache and makes zero Groq requests; unavailable captions are marked
`vlm_skipped_quota` and keep `real_detector` provenance. Off mode does not initialize a VLM.

```powershell
python -m sim.generate_fixtures
python -m app.cli query --object truck --limit 5
python -m app.cli track-a-eval-v3 --seed 42
python -m app.cli clips check
python -m app.cli ingest-real --manifest data/real/clips.yaml --sample-rate 1
python -m app.cli detect-real --clip <clip-name> --sample-rate 1 --device cpu
python -m app.cli live --clip <clip-name> --speed 4 --strict-real
python -m app.web
python -m app.acceptance --clip <clip-name>
python -m memory.demo_s10
python -m reasoning.scenario_run
python -m memory.demo_p6
python -m agent.demo
python -m eval.run_p8
```

The local dashboard opens at `http://127.0.0.1:8765`. It labels simulated and real provenance
separately, shows the latest live preview, overlays, event log, scene graph, and runtime counters.
When `CORVUS_LLM_PROVIDER=groq`, evidence questions send retrieved text evidence to Groq only
when the selected real clip has `groq_consent: true`; otherwise the dashboard blocks the request.
The image preview remains served locally.
Dashboard Q&A is logged locally with citations and `sim_mock`/`real_llm` provenance for audit;
avoid entering sensitive personal information.

## Real video ingestion

The single selected clip is from the Internet Archive and is Public Domain. No further footage
search or download is part of the current run. The optional official-API autofetch workflow is:

```powershell
python -m app.cli clips autofetch --target 5 --max-seconds 45
```

The fetcher allows only CC0, Public Domain, CC BY and CC BY-SA metadata; it rejects NC/ND/unknown
licences, skips files over 60 MB, and stages no more than 720p/45-second clips. It writes contact
sheets, draft zone overlays and `results/clip_review/selection_report.md`. Drafts are not ready for
strict-real processing; review and confirm the manifest note and zones first. Any low-relevance
results are alternatives only and must not be treated as selected footage.

The selected clip's tracked [clip manifest](data/real/clips.yaml) records its source, creator,
license, assumed wall-clock, consent, and user-confirmed note and zones. For any future clip, each entry must include the exact filename,
`source_site` (Pexels, Pixabay, Mixkit, or Videvo), creator, source URL, license terms, an
ISO-8601 `wallclock_start` with timezone, `assumed_wallclock: true`, your one-line ground truth,
`groq_consent: true` or `false`, and the configured zone names. Corvus never downloads or invents
clip metadata or ground truth. Clip files and extracted images remain ignored by Git.

Run `python -m app.cli clips check` before ingestion. It reports file, metadata, and zone status
per clip and exits nonzero for missing files, blank/invalid metadata, or unconfigured zones. A
zone saved by the click-to-draw helper is added to that clip's manifest entry.

The loader uses OpenCV to decode the source video and samples frames at 1 frame per second by
default. Source FPS is the video's reported decode rate; sample rate is how often
Corvus keeps a frame. For example, a 30 FPS clip sampled at 1 FPS is decoded as video but only
about one frame in every 30 is saved. The recorded scene-change score is a normalized pixel
difference between consecutive sampled frames, not an object/event detector.

The manifest's `wallclock_start` maps clip-relative time onto an assumed local date and clock. This
is not verified camera time; every extracted frame is marked `assumed_wallclock: true`, and the
dashboard and live logs display “ASSUMED CLOCK”. Disclose this assumption in reports and do not
treat it as evidence of when the recording actually occurred. Results are written to
`data/real/processed/<clip-name>/frames.jsonl` with extracted images beside the sidecar.
Real-clip telemetry is synthetic, follows the configured route using clip-relative elapsed time,
and is labelled `provenance: sim_telemetry`; it is not a measurement of a real device. Ingestion
does not download public datasets, detect people/vehicles, blur faces, or establish license or
consent. Those require separate validation.

## Local real-video detection (G2)

After ingesting a clip, run the pretrained detector and tracker locally:

```powershell
python -m app.cli detect-real --clip <clip-name> --sample-rate 1 --device cpu
```

`--sample-rate` must match the ingestion rate. The default detector is Ultralytics YOLO26n
(`CORVUS_DETECTOR_MODEL`, default `yolo26n.pt`) and runs on CPU unless `--device cuda` is selected.
Weights are cached under `data/models/ultralytics/`. It maps COCO person, car, truck, motorcycle,
and animal classes into Corvus classes; COCO has no van category, so default weights cannot
reliably distinguish vans from cars. Supervision ByteTrack links detections frame-to-frame and
retains tracks for approximately 30 seconds of missed sampled frames. IDs are local to a clip and class-separated;
when passing them to `EntityTracker`, namespace them with the clip name. The output is
`data/real/processed/<clip-name>/detections.jsonl`, with pixel-space `xyxy` boxes, confidence,
track ID, and `provenance: real_detector`. Images are processed locally; detection does not call
Groq or another hosted API.

Ultralytics is licensed under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE);
commercial distribution may require a separate Ultralytics license. Supervision
[ByteTrack code](https://github.com/roboflow/supervision/blob/develop/LICENSE.md) is MIT-licensed.
These code licenses do not establish commercial rights to the pretrained checkpoint or COCO
training data; review those rights separately before distribution. The detector has not been
evaluated on Corvus clips, so real-world detection and tracking quality remain unvalidated.

## Real image-space zones (G3)

Author a zone from the first frame of an ingested clip:

```powershell
python -m app.zone_editor --clip <clip-name> --zone main_gate --sensitivity 3 --restricted-hours 22:00-05:00
```

Click at least three polygon vertices; press `S` to save, `U` to undo, or `Q` to cancel. Zones are
stored in `data/real/zones/<clip-name>.yaml` in normalized `[0,1]` image coordinates. For a
detection, Corvus tests the bounding-box bottom-centre; if polygons overlap, the first matching
zone in YAML order wins. Each record includes sensitivity and restricted-hours metadata.
`detect-real` reads this configuration and writes zone and timestamp-based dwell values. Without a
zone file it reports a warning and leaves zone information unassigned.

## Live real-video replay (G4–G6)

After ingestion, zone authoring, and model setup, replay a clip through detection, ByteTrack,
zones/dwell, keyframe selection, Groq VLM, entity history, rules, and SQLite alert persistence:

```powershell
python -m app.cli live --clip <clip-name> --speed 4 --strict-real
```

`--strict-real` requires the configured pretrained Ultralytics YOLO nano detector, ByteTrack,
`groq_consent: true`, and a configured Groq VLM; it refuses mock/detector-only captioning and
rejects frames without explicit assumed-clock and simulated-telemetry labels. A provider failure
is still visible as a failed VLM record and does not invent a successful description. When
`groq_consent: false`, non-strict replay can use the local detector only; the VLM and Groq Q&A are
disabled.

The CLI writes per-frame tracked detections to
`data/real/processed/<clip-name>/live_detections.jsonl` and the dashboard reads rolling state and
preview files under `data/real/live/`. Only selected keyframes are sent as full images in
`--strict-real`; non-keyframes point to the last keyframe in SQLite. Non-strict live replay may
also send new-track crops. Entity
re-identification uses conservative visible attributes plus track continuity and is not a verified
person or vehicle identity system. Image-zone sensitivity 0 suppresses rule alerts; sensitivity
1–3 currently retain the same explicit rule thresholds and are recorded for later calibration.
Real-camera/drone telemetry is not present. The synthetic patrol telemetry in real-video records is
for UI/pipeline alignment only and is always marked `sim_telemetry`.

Run `python -m app.acceptance --clip <clip-name>` after a strict-real run. It reports each
Track-B check as passed or blocked, including real provenance, repeat-visit association, real-frame
alert evidence, and Groq agent citations. A passing software-path report cannot establish consent,
commercial license rights, privacy compliance, or real-world accuracy.

## Tests

```powershell
python -m pytest -q
python -m ruff check .
```

Run the focused G2 checks with `python -m pytest -q tests/test_real_detection.py tests/test_p4_entities.py`.

## Architecture

```mermaid
flowchart LR
    S[Scenario/History] --> T[Telemetry Stream]
    S --> F[Rendered Frames]
    T --> P[Fusion]
    F --> V[VLM or Mock Captioner]
    V --> P
    P --> K[Keyframe Gate]
    K --> E[Entity Tracker]
    E --> I[SQLite + FTS5]
    E --> H[Habits and Surprise]
    E --> R[Rules and Hypotheses]
    R --> X[Skeptic and Dedupe]
    X --> A[Alert Dossier]
    A --> C[Working and Consolidated Memory]
    C --> G[Agent Tools and Q&A]
```

See [architecture.md](docs/architecture.md), [feature spec](docs/feature_spec.md), the
[ADR index](docs/adr/index.md), and [metrics](docs/metrics.md). Exported diagram PNGs are in
[docs/diagrams/](docs/diagrams/).

## Key demo outputs

- Blue Ford F150: `Blue Ford F150 spotted at garage, 09:10.`
- S10 entity visits: 2.
- S05 cat-at-night: no person loitering alert.
- Prompt-injection sign: rejected as untrusted visible text.

## Results

Generated under [results/](results):

- `ablation.json/csv`
- `ablation.png`
- `scale_bench.json/csv` and `scale_size.png`, `scale_latency.png`, `scale_context.png`
- `redteam.json` and `redteam.md`
- `vlm_compare.csv`

Run `python -m eval.ablation`, `python -m eval.scale_bench`, and `python -m eval.redteam` to
regenerate the corresponding measurements. `python -m eval.run_p8` also runs the legacy mock-VLM
comparison; it does not call Groq.

## AI tools and impact

Copilot-assisted development was used for targeted implementation, regression-test drafting,
evaluation scripts, and documentation. The benefit was faster iteration across the separated
simulator, real-video, and agent paths. Human review is still required for model/data licensing,
privacy and consent, alert policy, thresholds, and all report wording. Reported counts and timing
must come from saved evaluation artifacts; real-clip and hosted-Groq evidence is limited to the
results described above. **[USER-OWNED: rewrite this paragraph in your own words before release.]**

## Limitations

Track A is synthetic with ground truth. The only real clip is a single open-licensed park negative
control, with assumed wall-clock and simulated telemetry; it is not representative residential
footage. Groq caption coverage was 1/14 frames because of the free-tier quota. The VLM's object
recall on schematic top-down renders was 0. Real detector accuracy, alert quality, market readiness,
and commercial use remain unverified. Do not paste credentials into chat or source control.

## Project links and contributor

```text
VIDEO LINKS: <paste Drive links here>
```

Contributor: assignments@flytbase.com