# 04 Scalability

Target: 2-3 minutes.

## On-screen steps
1. Run `python -m eval.run_p8`.
2. Open `results/scale_bench.csv`.
3. Open `results/ablation.csv`.

## Exact commands

```powershell
python -m eval.ablation
python -m eval.scale_bench
```

## Talking points
- Keyframe gating reduces full reasoning storage in the intended design.
- The current synthetic tau pattern does not distinguish thresholds.
- Do not call mock timing production hardware evidence.

## Numbers
- D: 11/11 recall and 100% precision.
- 200k: gated 77,642,094 bytes; ungated 92,129,905 bytes.
