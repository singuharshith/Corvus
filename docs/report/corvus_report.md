# Corvus: Drone Security Analyst Prototype

**DRAFT REPORT - rewrite and verify every claim before submission.**

## 1. Problem and Assumptions

Corvus monitors a fixed property from a docked simulated drone. The implementation processes
frame text, optional rendered images, and telemetry to retrieve objects and raise explainable alerts.
The simulator is reproducible and labelled, but it is not real sensor or real-world footage.

## 2. Architecture

Describe the scenario engine, perception, fusion, index, entity tracking, habit model, alert reasoning,
memory tiers, and agent. Reuse [architecture.md](../architecture.md).

## 3. Tool and Model Choices

Justify the mock-first, Pydantic, SQLite/FTS5, hash embedding, and agent choices. The real Groq VLM
produced 22 valid answers from 23 processed schematic frames before quota exhaustion; the cached
evaluation measured zero object recall. The park-clip VLM captioned 1 of 14 frames.

## 4. Indexing

Explain exact SQL/FTS5 retrieval, flat cosine search, keyframes, and why hybrid retrieval fits
time/object queries. Use [what_i_learned_indexing.md](../what_i_learned_indexing.md).

## 5. Alerting Worked Example

Walk through S02 and S03. Explain dwell, zone, restricted hours, repeated gate visits,
approach-retreat evidence, skeptic, cooldown, and dossier.

## 6. Real Results

Measured runs reported:

- 157 pytest tests passed.
- D skepticism: 11/11 registered synthetic events recalled and 100% alert precision.
- 200k-frame benchmark: gated index 77,642,094 bytes; ungated 92,129,905 bytes.
- Cold start red-team: zero surprise alerts after requiring a zone baseline.
- The open-licensed park clip completed its real detector, tracker and zone pass: 14 frames,
  0 tracks, 4 keyframes, 1 Groq caption, and 0 alerts. VLM coverage was limited by the free-tier
  daily token quota; the other 13 frames were detector-only.

Link the raw CSV/JSON files and state these limits in your own words.

## 7. Failures and Lessons

Document real findings only: FTS5 query punctuation, dwell-period correction, P3 duplicate CLI
frame IDs, and P5 scenario duplication if useful.

## 8. Limitations

Synthetic data, simple re-ID, additive hypotheses, mock LLM, no real drone SDK, no live safety
control, no real model-performance claim.

## 9. More Time

Describe real video, stronger VLM, calibrated habits, fine-tuned re-ID, real LangGraph, dashboard,
human feedback, and multi-drone support.

## 10. AI Assistance

Use [AI usage log](../ai_usage_log.md). Rewrite each concrete statement; state what was new and
what you personally changed or verified.

## Appendix

Hardware, OS, Python version, seeds, reproduction commands, and result file paths.
