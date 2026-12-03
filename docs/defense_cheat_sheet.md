# Module Defense Cheat Sheet

## Scenario runner

- Purpose: generate deterministic frames and telemetry.
- Key function: `run_scenario`.
- Trade-off: controlled synthetic truth versus limited visual realism.

## Perception

- Purpose: convert text or images to a scene graph.
- Key function: `MockCaptioner.describe`.
- Trade-off: deterministic mock coverage versus real VLM uncertainty.

## Frame index

- Purpose: retrieve frames by exact metadata or text.
- Key function: `FrameQueryService.query`.
- Trade-off: SQLite/FTS5 simplicity versus ANN scale.

## Entity tracker

- Purpose: associate repeated object detections and count visits.
- Key function: `EntityTracker.observe`.
- Trade-off: simple attribute matching versus strong visual re-ID.

## Reasoning

- Purpose: turn evidence into audited alert candidates.
- Key function: `RulesEngine.evaluate`.
- Trade-off: explicit rules are explainable but hand-tuned.

## Memory

- Purpose: retain recent and compact historical context.
- Key function: `Consolidator.consolidate`.
- Trade-off: bounded prompts versus lost raw detail.

## Agent

- Purpose: answer with tool evidence and guardrails.
- Key function: `CorvusAgent.ask`.
- Trade-off: mock routing is reliable but not an open-ended real LLM.
