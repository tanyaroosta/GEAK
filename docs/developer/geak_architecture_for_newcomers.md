# GEAK Architecture & Code Map (Newcomer's Guide)

A single-page onboarding guide to **what GEAK is, how a run flows end-to-end, and
which module does what**. Read this first, then dive into the deep-dive docs
linked at the bottom.

> GEAK is an **agent-driven framework for GPU kernel optimization**. You point it
> at a repo + a kernel + a goal metric; it discovers/creates a test harness,
> measures a baseline, then runs an LLM-guided closed loop
> (**profile → optimize → validate**) that produces reproducible patches backed
> by real correctness + benchmark results. Supports **HIP**, **Triton**, **FlyDSL**.

---

## 1. The 10,000-foot view

Every run has three phases. The same **preprocess** and **finalize** wrap two
different **optimize** strategies (standard round-loop vs. AVO evolution).

```mermaid
flowchart LR
    U[User: repo + task + metric] --> PP

    subgraph PP[1 - Preprocess  - run once]
        direction TB
        PP1[Resolve kernel + repo] --> PP2[Discover / synthesize HARNESS]
        PP2 --> PP3[Measure BASELINE]
        PP3 --> PP4[PROFILE baseline]
        PP4 --> PP5[Write COMMANDMENT.md]
    end

    PP --> OPT

    subgraph OPT[2 - Optimize  - the closed loop]
        direction TB
        O1[Agent edits kernel] --> O2[save_and_test: correctness + benchmark]
        O2 --> O3[Select best patch + verify speedup]
        O3 --> O4{Better and correct?}
        O4 -- yes --> O5[Keep / commit]
        O4 -- no --> O1
    end

    OPT --> FIN

    subgraph FIN[3 - Finalize]
        direction TB
        F1[Pick best verified patch] --> F2[Apply to repo + write final_report.json]
    end
```

**Two run modes, same scaffolding:**

| Mode | CLI | Optimize strategy | Best for |
|------|-----|-------------------|----------|
| **Standard** | `geak` | **Round loop**: plan → dispatch N parallel workers → evaluate best → next round (`max_rounds`) | Most kernels; parallel exploration |
| **AVO** | `geak-avo` | **Continuous single-lineage evolution**: one variation step at a time, commit-gated, anti-stall supervisor, runs for hours/days | Long-horizon, incremental hill-climbing |

---

## 2. The core artifacts (the "nouns")

These files live in the run directory `optimization_logs/<kernel>_<ts>/` and are
the shared state every component reads/writes. Understanding them explains most
of the code.

| Artifact | Written by | Meaning |
|----------|-----------|---------|
| **`COMMANDMENT.md`** | preprocess | **Single source of truth** for how to SETUP / check CORRECTNESS / BENCHMARK / PROFILE the kernel. Every later step executes its sections verbatim. |
| **harness** (`*_harness.py`) | preprocess (discovered, generated, or synthesized) | The runnable contract exposing `--correctness` / `--benchmark` / `--profile` / `--full-benchmark`. |
| **`baseline_metrics.json`** + **`benchmark_baseline.txt`** | preprocess (`collect_baseline`) | The unmodified kernel's latency (`median_ms`) — the denominator for every speedup. |
| **`profile.json`** | preprocess (`collect_profile`) | Hardware bottleneck analysis (bandwidth, occupancy, bank conflicts, …). |
| **`patch_*.patch`** + **`patch_*_test.txt`** | optimize (`save_and_test`) | A candidate diff + its test output. |
| **`best_results.json`** | select step | The chosen best patch + verified speedup for a round/worker. |
| **`round_N_evaluation.json`** | postprocess | Verified per-shape geomean speedup for a round. |
| **`.optimization_strategies.md`** | `strategy_manager` tool | The agent's running plan: tried / failed / successful strategies. |
| **`final_report.json`** | finalize | The winning result for the whole run. |
| **(AVO) `avo_repo/` + `avo-v{N}` tags** | AVO lineage | Isolated clone holding the committed evolution lineage. |

### Data flow — who reads/writes each artifact

```mermaid
flowchart TB
    subgraph PRE[Preprocess]
        PPV3[preprocess_v3 orchestrator]
        CB[collect_baseline]
        CP[collect_profile]
    end
    PPV3 -->|write| CMD[(COMMANDMENT.md)]
    PPV3 -->|write| HARN[(harness .py)]
    CB -->|write| BM[(baseline_metrics.json + benchmark_baseline.txt)]
    CP -->|write| PROF[(profile.json)]

    subgraph OPT[Optimize]
        AG[OptimizationAgent]
        SAT[save_and_test tool]
        SEL[select + rewrite_best_results]
        EVAL[postprocess evaluation]
    end
    CMD -->|read| SAT
    BM -->|read| SAT
    AG --> SAT
    SAT -->|write| PATCH[(patch_N.patch + patch_N_test.txt)]
    PATCH --> SEL
    BM -->|read| SEL
    SEL -->|write| BR[(best_results.json)]
    BR --> EVAL
    CMD -->|read| EVAL
    EVAL -->|write| RND[(round_N_evaluation.json)]
    AG <-->|read/write| STRAT[(.optimization_strategies.md)]

    subgraph FINF[Finalize]
        FIN[finalize]
    end
    BR --> FIN
    RND --> FIN
    FIN -->|write| REP[(final_report.json)]

    subgraph AVOX[AVO only]
        LIN[lineage_store + commit gate]
    end
    BR -->|read verified| LIN
    BM -->|read| LIN
    LIN -->|tag| TAGS[(avo-v N commits/tags in avo_repo)]
```

> Reading tip: a huge fraction of GEAK bugs are "the wrong module read the wrong
> field of the wrong artifact". When debugging, first ask **which artifact is
> empty/wrong, and which module wrote it** — this diagram maps the answer to code.

---

## 3. Repository map (`src/minisweagent/`)

GEAK is built on top of **mini-SWE-agent** (the base agent loop + environments).
Top-level packages:

| Package | What lives here | Start file |
|---------|-----------------|------------|
| `run/` | **Entry points & orchestration** for a whole run | `run/mini.py` (`geak`) |
| `run/avo/` | **AVO** continuous-evolution engine (`geak-avo`) | `run/avo/controller.py` |
| `run/preprocess_v3/` | **v3 preprocess** — LLM-orchestrated harness/baseline/profile/COMMANDMENT | `run/preprocess_v3/orchestrator.py` |
| `run/preprocess/` | preprocess building blocks (baseline, commandment, harness utils, parsing) | `run/preprocess/baseline.py` |
| `run/postprocess/` | evaluation + finalize (preflight, run correctness/benchmark/profile, select best) | `run/postprocess/evaluation.py` |
| `run/planner/`, `run/dispatcher/`, `run/dispatch.py` | task planning + parallel worker dispatch (round loop) | `run/dispatch.py` |
| `agents/` | **agent classes** (the LLM loop wrappers) | `agents/default.py`, `agents/optimization_agent.py` |
| `tools/` | **native agent tools** the LLM can call | `tools/save_and_test.py`, `tools/strategy_manager.py` |
| `models/` | **LLM backends** + model selection | `models/__init__.py` (`get_model`) |
| `kernel_languages/` | per-language packs (Triton/HIP/FlyDSL): prompts, COMMANDMENT templates, contract | `kernel_languages/contract.py` |
| `subagents/` (repo root) | specialist sub-agent definitions (`SUBAGENT.yaml` / `SYSTEM_PROMPT.md`) | `subagents/<name>/` |
| `skills/` (repo root) | domain knowledge packs injected into prompts (`SKILL.md`) | `skills/<name>/` |
| `memory/` | within-session notebook + cross-session knowledge base | `memory/working_notebook.py` |
| `environments/` | execution environments (local, docker, bubblewrap) | `environments/__init__.py` |
| `config/` | YAML configs (`geak.yaml`, `geak_avo.yaml`, strategy template) | `config/geak.yaml` |
| `pipeline_workers/` | reusable preprocess/translation/memory workers | `pipeline_workers/` |

**Cross-cutting infrastructure** (used by every phase):

| Module | Role |
|--------|------|
| `run/budget.py` | `RunBudget` / `BudgetSpec` — the **wall-clock cap** + soft/hard-stop watchdogs (`--mode quick/full`). |
| `run/state.py` | `PreprocessState`, `ProcessRegistry` (kills subprocess groups), soft/hard stop handlers. |
| `tools/tools_runtime.py` | `ToolRuntime` — assembles the tool table an agent can call. |
| `run/utils/`, `run/compose.py` | helpers (worktrees, gitignore bootstrap, prompt composition). |

---

## 4. Flow A — standard `geak` (round loop)

```mermaid
sequenceDiagram
    participant CLI as geak (run/mini.py)
    participant PP as preprocess_v3
    participant UP as run/unified.py
    participant PL as planner + dispatcher
    participant W as N parallel workers (OptimizationAgent)
    participant EV as postprocess/evaluation

    CLI->>PP: preprocess (once)
    PP-->>CLI: COMMANDMENT.md, baseline, profile
    CLI->>UP: run_pipeline(mode=mixed)
    UP->>EV: preflight COMMANDMENT (smoke test)
    loop each round (max_rounds)
        UP->>PL: plan strategies -> task files
        PL->>W: dispatch tasks (isolated git worktrees)
        W->>W: edit kernel -> save_and_test -> select best
        W-->>UP: patches + best_results.json
        UP->>EV: verify round best (per-shape geomean)
        EV-->>UP: round_N_evaluation.json (carry best forward)
    end
    UP-->>CLI: final_report.json
    CLI->>CLI: apply best patch + cleanup
```

Key idea: **preprocess once, then explore in parallel**; each worker is isolated
in its own git worktree; only **verified** speedups are carried forward.

---

## 5. Flow B — `geak-avo` (continuous evolution)

```mermaid
flowchart TB
    S[seed v0 = baseline] --> L{budget left?}
    L -- no --> FIN[finalize -> final_report.json]
    L -- yes --> STEP

    subgraph STEP[one variation step]
        direction TB
        A[reset worktree to current best] --> B[run OptimizationAgent in ephemeral worktree]
        B --> C[save_and_test: correctness + benchmark]
        C --> D[select best patch -> best_results.json]
        D --> E[verify speedup vs baseline]
    end

    STEP --> G{commit gate:<br/>correct AND faster than best?}
    G -- yes --> CMT[commit avo-v N+1, advance best]
    G -- no --> SUP
    CMT --> SUP[stagnation detector + supervisor]
    SUP -->|NUDGE / REDIRECT / ESCALATE| L
```

AVO-specific pieces (`run/avo/`):

| File | Role |
|------|------|
| `controller.py` | The outer loop + `geak-avo` CLI. Never stops because an agent stopped; only the wall-clock budget stops it. |
| `variation_step.py` | Runs ONE step: ephemeral worktree, agent env (`GEAK_WORK_DIR`/`GEAK_REPO_ROOT`/GPU), patch capture. |
| `lineage_store.py` | The `avo-v{N}` lineage + **commit gate** (correct AND ≥ best×(1−ε)). Seeds v0 from baseline. |
| `stagnation.py` | Deterministic **anti-stall detector** → NUDGE / REDIRECT / ESCALATE signals. |
| `supervisor.py` | LLM **re-planner** (reads lineage/strategy state → JSON directive); deterministic taxonomy fallback. |

---

## 6. Glossary (the "verbs" and key concepts)

- **COMMANDMENT** — the run's contract (SETUP / CORRECTNESS / BENCHMARK / PROFILE). Built in preprocess; executed verbatim everywhere else.
- **Harness** — the runnable test file exposing the 4 modes. Either user-supplied (`--test-command`), discovered, generated (`harness-generator` subagent), or **synthesized** from a flagless compound command (`correctness.sh && perf.sh`).
- **Baseline** — the unmodified kernel's measured latency (`median_ms`); the speedup denominator.
- **Commit gate** (AVO) — only a candidate that is **correct** AND beats the current best (within epsilon) enters the lineage.
- **Budget** — the absolute wall-clock cap (`--mode quick/full`, `--total-budget-s`); a hard-kill watchdog enforces it.
- **Subagents** — delegated specialists with their own system prompts (e.g. `harness-generator`, `avo-supervisor`). Defined in `subagents/`.
- **Skills** — domain knowledge packs (`skills/<name>/SKILL.md`) injected into prompts per kernel language / task.
- **`strategy_manager`** — a tool the agent calls to track its plan (tried/failed/successful) in `.optimization_strategies.md`.
- **RAG / Memory** — optional GPU knowledge retrieval + cross-session insight reuse (toggle via `GEAK_*` env vars).

---

## 7. Where to start reading (suggested path)

1. **Run one example** (README → *Runnable examples*, e.g. `examples/knn`) and inspect the produced `optimization_logs/<run>/` directory — map each artifact to §2.
2. **`run/mini.py`** — the `geak` entry: config layering, budget setup, preprocess call, `run_pipeline`, finalize.
3. **`run/preprocess_v3/orchestrator.py`** + **`run/preprocess_v3/tools.py`** — how the COMMANDMENT / baseline / profile are produced.
4. **`tools/save_and_test.py`** — how a candidate is tested and a patch captured (the heart of the inner loop).
5. **`run/postprocess/evaluation.py`** — preflight + verified scoring + best-patch selection.
6. For long-horizon evolution: **`run/avo/controller.py`** → `variation_step.py` → `lineage_store.py`.

---

## 8. How to extend GEAK

| Goal | Touch points |
|------|--------------|
| Add a kernel language | `kernel_languages/<lang>/` (prompts, `commandment.j2`, contract) + a `skills/<lang>/` pack |
| Add a specialist subagent | `subagents/<name>/SUBAGENT.yaml` (+ `SYSTEM_PROMPT.md`); discovered via the registry |
| Add an LLM backend | `models/<backend>.py` + register in `models/__init__._MODEL_CLASS_MAPPING` |
| Add an agent tool | `tools/<tool>.py` + wire into `tools/tools_runtime.ToolRuntime` |
| Tune budgets / presets | `config/geak.yaml` (`run.budgets`) and `config/geak_avo.yaml` |

---

## 9. Deep-dive docs

- [AVO design](avo_design.md) — the minimally-invasive evolution layer
- [AVO control flow](avo_control_flow_design.md) — two-level loop, per-step lifecycle, commit gate
- [AVO supervisor](avo_supervisor_design.md) — the two-layer anti-stall model
- [AVO memory](avo_memory_design.md) — three-layer bounded cross-step memory
- [AVO evaluation](avo_evaluation_design.md) — verified scoring, profiling, cost guards
- [AVO usage README](../../src/minisweagent/run/avo/README.md) — running `geak-avo`
- [System & instance prompts](prompts.md) · [MCP tools](mcp-tools.md) · [Subagent guide](../subagent_guide.md)
- [Quick start](../quick_start.md) · [Configuration](../configuration.md) · [Model config](../model_config.md)
```
