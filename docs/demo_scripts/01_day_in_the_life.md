# 01 Park-Clip Sanity Check

Target: 3-4 minutes. Narrate in your own voice. The clip is a park lawn and path, not a
residential scene. The user confirmed its note and zones. The cache-only resume completed the
detector/tracker/zone pass over all 14 sampled frames; VLM coverage remains partial and is not
validation of a residential deployment.

## On-screen steps
1. Show the clip contact sheet and confirmed zone overlay under `results/clip_review/`.
2. Show the confirmed manifest note and zones, then run `clips check`.
3. Show the budget estimate, provider retry wait, and strict-real replay counters.
4. State the exact VLM coverage and that wall-clock is assumed and telemetry is simulated.

## Exact commands

```powershell
python -m app.cli clips check
python -m app.cli live --clip open_betts_park_anerley_videos_3 --speed 4 --strict-real --resume --vlm-mode cache-only
```

## Talking points
- The selected clip is open-licensed but only a sanity check; it does not represent a residence.
- The note and zones are confirmed.
- The Groq check passed after its provider-requested wait; latency excludes that wait.
- The park clip ran end to end through the real detector, tracker and zones; Groq VLM captions covered 1 of 14 frames because of the free-tier daily token limit; the remaining frames are detector-only.
- The resumed cache-only run completed 14 frames: 0 tracks, 4 keyframes, 0 cache hits in the
  continuation, 13 `vlm_skipped_quota` frames, and 0 alerts. It made zero Groq calls.
- The one caption described a grassy field and trees, matching the confirmed empty-scene note.
- The saved history has 7 attempted calls, 1 answered valid result, and 1 rate-limited invocation;
  JSON validity is 1/1 (100%) over answered results. Exact retry-level 429 counts were not persisted.
- An empty scene should produce zero tracks and zero alerts; any caption-only hallucination must
  still be reported.

## Numbers to call out
- 1 real clip, 14 sampled frames.
- Rendered-frame VLM cache-only rescore: 22/22 answered responses JSON-valid (100%); 0 API calls;
  object recall 0. The original 23rd invocation was quota-limited and excluded.
- The clip ran end to end through the local pipeline, but one VLM caption is not a representative
  evaluation and does not justify claims about residential deployments.
