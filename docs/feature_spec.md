# Feature Spec (DRAFT - rewrite in my own words)

## Value

Corvus gives property owners a searchable, explainable record of automated drone monitoring. It helps
owners verify unusual activity quickly instead of relying on isolated camera frames or noisy rule alerts.

## Requirements

- **R1 Perceive:** turn frame text or images plus telemetry into structured scene records and health flags.
- **R2 Remember:** index each frame and expose retrieval by object, zone, time range, and later semantics.
- **R3 Alert:** rank rule and routine deviations, suppress duplicates, and cite evidence frames.
- **R4 Converse:** answer follow-up questions and summarize a period from retrieved evidence.

## Non-goals

No real drone control, face recognition, legal/compliance certification, or field deployment claims.