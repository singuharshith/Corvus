# 02 Rendered-Frame VLM Limitation

Target: 3 minutes. This is a cache-only evaluation; it makes no provider calls.

## On-screen steps
1. Show `results/vlm_on_rendered.md` and the selected scenario list.
2. Show the five actual captions and the top-down layout/drone-marker descriptions.
3. Report the measured metrics and explain which metrics have zero denominators.
4. Show the quota guard configuration and clearly separate synthetic Track A results.

## Exact commands

```powershell
python -m eval.vlm_on_rendered --cached-only
python -m pytest -q tests/test_vlm_on_rendered.py
```

## Talking points
- The original Groq run processed 23 of 60 selected frames before the token quota stopped it.
- The offline pass rescored 22 valid cached responses with zero API calls.
- The model described floor plans and drone markers rather than the synthetic actors; observed
  object recall and color accuracy were both 0.
- Class accuracy, hallucination rate and unknown rate are unmeasured because there were no object
  predictions; do not present them as 0%.
- Schematic top-down renders are out of distribution for this VLM; this is a documented limitation,
  not a renderer-tuning target.

## Numbers
- Selected: 60; processed: 23; answered valid JSON: 22/22 (100%); one quota-limited invocation
  excluded; offline cache hits: 22.
- Object recall: 0; color accuracy: 0; API calls in offline scoring: 0.
- Class accuracy, hallucination rate and unknown rate: not measured.
- Fresh latency: unavailable in cache-only scoring.
- The park clip ran end to end through the real detector, tracker and zones; Groq VLM captions covered 1 of 14 frames because of the free-tier daily token limit; the remaining frames are detector-only.
- Park cache-only continuation: 14/14 frames, 0 tracks, 4 keyframes, 0 cache hits during resume,
  13 frames marked `vlm_skipped_quota`, 0 alerts, and 0 Groq calls.
- Park history: 7 attempted API calls, 1 answered valid result, 1 rate-limited invocation, JSON
  validity 1/1 over answered responses; 422.95 ms historical successful-call median and 954 s
  accumulated prior wait.
