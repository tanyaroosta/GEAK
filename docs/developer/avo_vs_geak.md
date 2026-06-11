# AVO vs GEAK — Slide Diagrams

Slide-ready, colored Mermaid diagrams contrasting **AVO** (`geak-avo`) with the
**standard GEAK** round-loop. Open this file in a Markdown preview
(`Ctrl/Cmd+Shift+V`) to render in color, then screenshot into your slides.

> **One-liner:** AVO is an *additive evolution layer* on top of GEAK — it
> **reuses** GEAK's preprocess, optimization agent, verified scoring, and
> finalize, and **swaps** the multi-worker round loop for a commit-gated
> **single-lineage** loop with an anti-stall **LLM supervisor**, for
> long-horizon (hours/days) optimization.

**Dark-slide tip:** these use Mermaid's `dark` theme with vivid node fills + white
text. On a pure-black slide, export with a transparent background
(`mmdc -b transparent`) or set that slide region's fill to dark gray `#1A1A1A`
so the dark sub-graph frames blend in.

Color key (shared across all diagrams):

- ⬛ gray-blue = **Shared** (preprocess / finalize)
- 🟦 blue = **GEAK / reused platform**
- 🟩 teal = AVO variation step · 🟢 green = commit · 🟧 amber = gate/stagnation ·
  🟪 purple = supervisor · 🟥 orange = ESCALATE

---

## 1. Reused vs Added

```mermaid
%%{init: {'theme':'dark', 'themeVariables': {'fontSize':'16px','fontFamily':'Segoe UI, Arial'}}}%%
flowchart LR
    subgraph REUSE["♻️ Reused from GEAK — unchanged"]
      direction TB
      R1["Preprocess &amp; COMMANDMENT.md"]:::reuse
      R2["OptimizationAgent &amp; tools<br/>(save_and_test · strategy_manager)"]:::reuse
      R3["Budget &amp; watchdogs"]:::reuse
      R4["Verified scoring &amp; finalize"]:::reuse
    end

    subgraph ADD["★ Added by AVO"]
      direction TB
      N1["Single-lineage &amp; commit gate<br/>(avo-v N tags)"]:::commit
      N2["Per-step ephemeral worktree"]:::step
      N3["Stagnation detector"]:::gate
      N4["LLM supervisor<br/>(anti-stall re-planner)"]:::sup
      N5["ESCALATE rescue round"]:::esc
    end

    REUSE ==>|"builds on"| ADD

    classDef reuse  fill:#1565C0,stroke:#90CAF9,stroke-width:2px,color:#FFFFFF;
    classDef commit fill:#2E7D32,stroke:#A5D6A7,stroke-width:2px,color:#FFFFFF;
    classDef step   fill:#00897B,stroke:#80CBC4,stroke-width:2px,color:#FFFFFF;
    classDef gate   fill:#F9A825,stroke:#FFE082,stroke-width:2px,color:#1A1A1A;
    classDef sup    fill:#7B1FA2,stroke:#CE93D8,stroke-width:2px,color:#FFFFFF;
    classDef esc    fill:#D84315,stroke:#FFAB91,stroke-width:2px,color:#FFFFFF;
    style REUSE fill:#0E2A47,stroke:#1E88E5,stroke-width:2px,color:#E3F2FD;
    style ADD   fill:#10331C,stroke:#43A047,stroke-width:2px,color:#E8F5E9;
    linkStyle default stroke:#B0BEC5;
```

---

## 2. Side-by-side loop comparison

```mermaid
%%{init: {'theme':'dark', 'themeVariables': {'fontSize':'16px','fontFamily':'Segoe UI, Arial'}}}%%
flowchart TB
    PP(["Preprocess — shared"]):::shared
    PP --> GEAK
    PP --> AVO

    subgraph GEAK["GEAK standard — geak  (round loop)"]
      direction TB
      G1["Plan strategies"]:::geak --> G2["N parallel workers<br/>(isolated worktrees)"]:::geak
      G2 --> G3["Eval round best<br/>→ carry best forward"]:::geak
      G3 -.->|"next round (≤ max_rounds)"| G1
    end

    subgraph AVO["AVO — geak-avo  (continuous single-lineage)"]
      direction TB
      A1["Variation step<br/>(ephemeral worktree)"]:::step --> A2{"correct AND faster?"}:::gate
      A2 -->|yes| A3["commit avo-v N"]:::commit
      A2 -->|no| A4["stagnation + supervisor"]:::sup
      A3 -.-> A1
      A4 -.->|"nudge / redirect / escalate"| A1
    end

    GEAK --> FIN(["Finalize — shared"]):::shared
    AVO --> FIN

    classDef shared fill:#455A64,stroke:#CFD8DC,stroke-width:2px,color:#FFFFFF;
    classDef geak   fill:#1565C0,stroke:#90CAF9,stroke-width:2px,color:#FFFFFF;
    classDef step   fill:#00897B,stroke:#80CBC4,stroke-width:2px,color:#FFFFFF;
    classDef gate   fill:#F9A825,stroke:#FFE082,stroke-width:2px,color:#1A1A1A;
    classDef commit fill:#2E7D32,stroke:#A5D6A7,stroke-width:2px,color:#FFFFFF;
    classDef sup    fill:#7B1FA2,stroke:#CE93D8,stroke-width:2px,color:#FFFFFF;
    style GEAK fill:#0E2A47,stroke:#1E88E5,stroke-width:2px,color:#E3F2FD;
    style AVO  fill:#10331C,stroke:#43A047,stroke-width:2px,color:#E8F5E9;
    linkStyle default stroke:#B0BEC5;
```

---

## 3. Compact loop comparison (tight, for a single slide)

```mermaid
%%{init: {'theme':'dark', 'themeVariables': {'fontSize':'16px','fontFamily':'Segoe UI, Arial'}}}%%
flowchart TB
    PP(["Preprocess — shared"]):::shared
    PP --> GEAK
    PP --> AVO

    subgraph GEAK["GEAK · round loop"]
      direction TB
      G1["Plan → N parallel workers"]:::geak --> G2["Eval round best"]:::geak
      G2 -.->|"≤ max_rounds"| G1
    end

    subgraph AVO["AVO · single-lineage"]
      direction TB
      A1["Variation step"]:::step --> A2{"correct &amp; faster?"}:::gate
      A2 -->|yes| A3["commit avo-v N"]:::commit
      A2 -->|no| A4["supervisor re-plan"]:::sup
      A3 -.-> A1
      A4 -.-> A1
    end

    GEAK --> FIN(["Finalize — shared"]):::shared
    AVO --> FIN

    classDef shared fill:#455A64,stroke:#CFD8DC,stroke-width:2px,color:#FFFFFF;
    classDef geak   fill:#1565C0,stroke:#90CAF9,stroke-width:2px,color:#FFFFFF;
    classDef step   fill:#00897B,stroke:#80CBC4,stroke-width:2px,color:#FFFFFF;
    classDef gate   fill:#F9A825,stroke:#FFE082,stroke-width:2px,color:#1A1A1A;
    classDef commit fill:#2E7D32,stroke:#A5D6A7,stroke-width:2px,color:#FFFFFF;
    classDef sup    fill:#7B1FA2,stroke:#CE93D8,stroke-width:2px,color:#FFFFFF;
    style GEAK fill:#0E2A47,stroke:#1E88E5,stroke-width:2px,color:#E3F2FD;
    style AVO  fill:#10331C,stroke:#43A047,stroke-width:2px,color:#E8F5E9;
    linkStyle default stroke:#B0BEC5;
```

---

## Key differences (one-glance table)

| Dimension | GEAK standard | AVO |
|-----------|---------------|-----|
| Exploration | N parallel workers, per round | single lineage, one step at a time |
| Stop condition | `max_rounds` | wall-clock budget (hours/days) |
| Retention | best of each round carried forward | commit gate → `avo-v N` lineage |
| Anti-stall | — | stagnation detector + LLM supervisor |
| Entry point | `geak` (`run/mini.py`) | `geak-avo` (`run/avo/controller.py`) |

See also: [AVO design](avo_design.md) · [Architecture for newcomers](geak_architecture_for_newcomers.md).
