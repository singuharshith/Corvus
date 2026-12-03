# Groq VLM on rendered frames

Status: **completed_cached_only**. Model: `qwen/qwen3.8-27b`.

Scored exactly 22 valid cached responses offline; no rendered frame was sent to the provider. Fresh successful-call latency is unavailable.

Frames selected: 60; processed: 23; answered invocations: 22; one quota-limited invocation;
valid JSON responses: 22; cache hits: 22.

The original API retry-attempt counts were not retained. The cache-only scoring pass made 0 API
calls, observed 0 rate limits, and scored 22 cached answered responses.

## Metrics

| Metric | Result |
|---|---:|
| Object Recall | 0.00% |
| Class Accuracy | Not measured |
| Color Attribute Accuracy | 0.00% |
| Hallucination Rate | Not measured |
| Unknown Rate | Not measured |
| Json Validity (answered only; 22/22) | 100% |
| Median Latency Ms | Not measured |

## Five frame/caption examples

- `S02_midnight_loiter:F000000` (S02_midnight_loiter): truth=[]; caption=A dark scene showing a grid of rectangular panels with a 'DRONE' label in the lower-left corner.
- `S02_midnight_loiter:F000018` (S02_midnight_loiter): truth=['person']; caption=A dark scene showing a floor plan layout with a drone marker.
- `S02_midnight_loiter:F000028` (S02_midnight_loiter): truth=['person']; caption=A dark, low-light view of a building layout with a drone marker visible.
- `S02_midnight_loiter:F000038` (S02_midnight_loiter): truth=['person']; caption=A dark, low-light view of a building layout with a drone marker and a light source.
- `S02_midnight_loiter:F000048` (S02_midnight_loiter): truth=['person']; caption=A dark indoor floor plan view showing a drone marker and a location pin.

The render is intentionally unannotated. The offline scorer reads scenario truth only after captioning. Since VLM objects are constrained to YOLO-supplied tracks, class and absent-object measures are end-to-end detector-plus-captioner metrics, not independent VLM detection metrics. The prior 22/23 figure incorrectly counted a quota-limited response as invalid JSON; corrected validity excludes that response.
