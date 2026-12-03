# Testing Documentation

This file records actual executions. Synthetic and mock results are not real-footage accuracy claims.

## Command

```powershell
python -m pytest -q
python -m ruff check .
python -m app.cli demo
python -m app.cli clips check
python -m eval.vlm_on_rendered --limit 60
```

## Observed test run

- Full pytest run: **149 passed**, 1 LangChain deprecation warning.
- Ruff run: **all checks passed**.
- Demo command: `python -m app.cli demo` indexed the database successfully.
- Real Groq agent: all 5 demo questions completed; every citation in
  `results/agent_transcripts/transcripts.json` matched a frame or alert row in SQLite.
- Clip validation: the user-confirmed clip has valid file, metadata and zones; `clips check` passes.
- Groq vision check: passed with Qwen; one 32x32 request and one API call.
- Rendered-frame VLM: 60 selected, 23 processed, 22 valid JSON, and 3 cache hits before a
  `rate_limit_exceeded` response. Strict-real and Live replay were not run after the quota block.
- Rendered-frame VLM: object recall 0, color accuracy 0, JSON validity 22/23 (95.65%), median
  latency 20,038.61 ms. Class accuracy, hallucination and unknown rates were unmeasured because
  there were no object predictions. See `results/vlm_on_rendered.json` and
  `results/vlm_on_rendered.md`.

## Ablation

Source: `results/ablation.json` and `results/ablation.csv`.

| Mode | Event recall | Alert precision | Redundancy | Keyframes |
|---|---:|---:|---:|---:|
| A rules only | 81.8% (9/11) | 100% | 0 | 1689/8652 |
| B habits | 90.9% (10/11) | 100% | 0 | 1689/8652 |
| C hypotheses | 100% (11/11) | 100% | 0 | 1689/8652 |
| D skeptic | 100% (11/11) | 100% | 0 | 1689/8652 |
| E gating off | 100% (11/11) | 100% | 0 | 8652/8652 |

These are Track A synthetic values.

## Scalability

Source: `results/scale_bench.csv` and `results/scale_bench.json`.

Benchmarks were measured on Windows 11, Intel64 Family 6 Model 154, 12 logical CPUs, Python 3.12.1.
At 200k frames, gated total index size was 77,642,094 bytes versus 92,129,905 bytes ungated.
Semantic p50 was 157.144 ms gated and 1,127.545 ms ungated.

## Red-team smoke

- Prompt-injection sign: passed and rejected as untrusted text.
- GPS drift: passed expected-health behavior.
- Cat at night: passed with no person loitering alert.
- Cold start: fixed to require zone-specific history for surprise; red-team now emits no alerts.

## Mock VLM comparison

The current 50-frame run produced object recall 0.7627, hallucinations 0, and JSON validity 1.0.
This result is for the deterministic mock captioner and synthetic text only.

## Real-media scope

The only staged real clip is the open-licensed Internet Archive park lawn/path clip
`open_betts_park_anerley_videos_3`. Its wall-clock is assumed, telemetry is simulated, and its
note/zones are user-confirmed. Strict-real and Live replay remain pending Groq token quota
availability. Synthetic Track A results do not generalize to real deployments.
