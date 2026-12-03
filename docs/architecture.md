# Corvus Architecture

The simulator and real-video path are separate inputs to shared evidence storage. Provenance is
preserved through indexing and agent answers; simulated telemetry remains `sim_telemetry`.

## Architecture

```mermaid
flowchart LR
    S[Scenario YAML] --> SIM[Simulator and renderer]
    V[Licensed clip supplied by user] --> INGEST[Video sampler]
    SIM --> FRAMES[Frames + simulated telemetry]
    INGEST --> FRAMES
    FRAMES --> DET[Mock parser or local YOLO + ByteTrack]
    DET --> ZONES[Image-space zones and dwell]
    ZONES --> VLM[Mock or consent-gated Groq VLM]
    VLM --> GRAPH[Validated scene graph + provenance]
    GRAPH --> GATE[Keyframe gate]
    GATE --> DB[SQLite + FTS5]
    GATE --> VECTORS[Flat vector index]
    GRAPH --> ENT[Entity tracker]
    ENT --> RULES[Rules + habits + hypotheses]
    RULES --> SKEPTIC[Skeptic + dedupe]
    SKEPTIC --> DOSSIER[Alert and evidence dossier]
    DB --> TOOLS[Bounded local evidence tools]
    DOSSIER --> TOOLS
    TOOLS --> AGENT[Mock or Groq LangGraph agent]
    AGENT --> VALIDATE[Citation validator]
    VALIDATE --> ANSWER[Cited answer]
```

## Alert decision flow

```mermaid
flowchart TD
    A[Frame and telemetry] --> B[Rules]
    B --> C{Rule candidate?}
    C -->|Yes| D[Candidate]
    C -->|No| E[Habit and hypothesis]
    E --> F{Surprise or pattern?}
    F -->|Yes| D
    F -->|No| Z[No alert]
    D --> G[Skeptic review]
    G -->|Supported| H[Dedupe/cooldown]
    G -->|Refuted| Z
    H -->|Accepted| I[Alert plus dossier]
    H -->|Duplicate| Z
```

## Memory tiers

```mermaid
flowchart LR
    A[All Frames] --> B[SQLite metadata]
    A --> C[Keyframe vectors]
    D[Recent events] --> E[Working memory]
    E --> F[Hourly summary]
    F --> G[Daily summary]
    G --> H[Habit model]
    B --> I[Agent retrieval]
    F --> I
    G --> I
```

## Agent graph

```mermaid
flowchart LR
    Q[User question] --> G[Input guardrails]
    G -->|Rejected| R[Safe refusal]
    G -->|Allowed| L[LangGraph tool loop]
    L --> T[Local frame / alert / summary tools]
    T -->|ToolMessage evidence| L
    L -->|Final answer + IDs| C[Citation validator]
    C -->|Valid references| A[Cited answer]
    C -->|Unknown reference| X[Reject unsupported citation]
```

PNG exports are generated locally with `python -m docs.render_diagrams` and stored in
[`docs/diagrams/`](diagrams/).
