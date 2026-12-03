# ADR 0001: Evaluation-First Modular Architecture

## Status

Accepted for P0; [USER-OWNED] implementation and report wording must be revised by me.

## Context

The prototype needs reproducible security scenarios, controlled robustness experiments, frame-level
retrieval, alert reasoning, and offline tests.

## Decision

Use a Python pipeline with Pydantic data contracts, YAML configuration/scenarios, SQLite with FTS5,
a local/hosted/mock VLM boundary, and a LangGraph agent at the final interaction layer.

## Rejected alternatives

- One monolithic script: faster initially, but poor testability and difficult module-level defense.
- Direct hardware integration: out of scope and would prevent reproducible evaluation.
- Vector database only: weaker for exact time/object filtering and adds deployment complexity.