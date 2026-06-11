# AVO — Strategy Generation Data Flow

How AVO's strategy generation actually works: which artifacts (`commit log`,
`lineage.json`, `attempts.jsonl`, the strategy file, and the other state files)
are **read** and **written**, by **whom**, and **when**. Every claim is backed
by a code reference (file + function).

> Companion docs: [`avo_design.md`](avo_design.md) (top-level),
> [`avo_memory_design.md`](avo_memory_design.md) (cross-step memory internals),
> [`avo_supervisor_design.md`](avo_supervisor_design.md) (supervisor),
> [`run/avo/README.md`](../../src/minisweagent/run/avo/README.md) (usage +
> "Inspecting the lineage").

---

## 1. Two strategy generators

AVO has **two** sources of strategies, and they consume different artifacts:

1. **Variation agent (every step)** — the workhorse. Each step spawns a fresh
   `OptimizationAgent`; history is injected through its prompt, and the agent
   itself edits strategies via the `strategy_manager` tool.
2. **LLM supervisor (on stall)** — woken on `REDIRECT`. It reads a read-only
   "diagnosis bundle" and emits a directive (mark-failed / add strategies /
   backtrack) that is written back to the strategy file.

The **strategy state itself** lives in **one** file,
`.optimization_strategies.md` (shared run-wide). Every other artifact is an
*input signal* feeding these two generators.

---

## 2. Artifact → role map

| Artifact | Written by | Read by (for strategy generation) | Role |
|----------|-----------|-----------------------------------|------|
| `.optimization_strategies.md` | agent tool + supervisor | agent (itself), supervisor (`_read_strategy_state`), commit message | **Strategy state of record**: tried/failed/pending |
| `lineage.json` | `LineageStore._save()` | `summary()` / `top_k()` / `best_node` → step prompt + supervisor bundle | Scorecard of committed versions |
| `patches/v{N}.patch` | `_store_patch` | `build_best_exemplar` / `build_lineage_context` | Injects historical **diffs** into the prompt |
| git commit log / tags | `_materialize_and_tag` | agent on-demand `git show avo-v{id}` | Full source of any version (prompt only carries truncated diffs) |
| `attempts.jsonl` | `record_attempts` | supervisor `_recent_attempts` | Every attempt (incl. failures) for diagnosis |
| `evolution_log/step_*.json` | `write_evolution_entry` | `build_evolution_log` → step prompt | **Causal memory**: what changed, why, effect |
| `notebook/` | `_record_to_notebook` | `_read_memory_summary` → step prompt | Bounded "experience" summary |
| `direction.json` | `set_direction` | step prompt active-direction + bundle | Currently assigned direction |
| `profile.json` | preprocess/profile | supervisor `_read_profile_bottleneck` + agent stage note | Bottleneck signal |
| `best_results.json` | `rewrite_best_results` | `_peek_infra_failure` + verified scoring | Infra-failure detection, verified speedup |
| `supervisor_log.jsonl` | `_log_supervisor` | (audit only, not fed back) | Record of supervisor interventions |
| `trajectory.json` | finalize | (report only, not fed back) | Run health |

---

## 3. Per-step flow (variation agent)

```text
   ┌─────────────────────────── one variation step ───────────────────────────┐
   │                                                                           │
 READ at start (into prompt)                          WRITE at end             │
   │                                                                           │
 lineage.json ──► summary()/top_k()/best_node ─┐                               │
 patches/v{N} ──► exemplar + lineage_context ──┤                               │
 evolution_log ─► build_evolution_log ─────────┼─► task_body ─► AGENT RUN ─┐   │
 notebook/ ─────► _read_memory_summary ────────┤      │ (edits kernel,     │   │
 direction.json ► active direction ────────────┘      │  calls save_and_   │   │
 .optimization_strategies.md ◄── agent reads/writes ──┘  test +            │   │
                                  via strategy_manager tool                │   │
                                                                           ▼   │
                                       result ──► record_attempts  → attempts.jsonl
                                              ──► maybe_commit      → lineage.json + git + patches/
                                              ──► _record_to_notebook → notebook/
                                              ──► write_evolution_entry → evolution_log/
   └───────────────────────────────────────────────────────────────────────────┘
                 next step reads what this step wrote  ⇒  cross-step loop
```

### 3.1 Start — assemble the prompt

`run_variation_step` reads one copy of each artifact and composes `task_body`
before running the agent:

```python
# variation_step.py :: run_variation_step
memory_summary = _read_memory_summary(notebook_root)                 # notebook/
exemplar = build_best_exemplar(lineage) if ... else None            # patches/ (best)
lineage_context = build_lineage_context(lineage, ...lineage_context_k)  # patches/ (top-k)
evolution_log = build_evolution_log(output_dir, ...) if ... else None   # evolution_log/
...
task_body = compose_task(
    base_task, lineage, direction,
    memory_summary=memory_summary, exemplar=exemplar,
    lineage_context=lineage_context, evolution_log=evolution_log, ...,
)
```

Source → injected block:

- **`lineage.json` → "best so far"**: `compose_task` calls `lineage.summary()`,
  which reads the in-memory `committed` list (deserialized from `lineage.json`).

```python
# lineage_store.py :: LineageStore.summary
chain = " -> ".join(f"{n.id} {n.strategy or '?'} {n.speedup:.3f}x" for n in tail)
return f"best={self.best_id} ({self.best_speedup:.3f}x); recent: {chain}"
```

- **`patches/v{N}.patch` → exemplar + other implementations**:
  `build_lineage_context` selects versions with `top_k()` and reads their patch
  files as diffs (full source left to `git show`).

```python
# variation_step.py :: build_lineage_context
for n in nodes:
    diff = ""
    if n.patch and Path(n.patch).exists():
        diff = Path(n.patch).read_text(encoding="utf-8", errors="ignore")
    ...
    header = f"### {n.id} — {n.speedup:.4f}x" + (f" via {n.strategy}" if n.strategy else "")
    header += _fmt_per_shape(n.per_shape)
    body = f"```diff\n{diff}\n```" if diff else "(... use `git show avo-{n.id}`)"
```

- **`evolution_log/step_*.json` → causal history**: `build_evolution_log` reads
  all step files; recent steps verbatim, older ones collapsed to one line
  (strategy → speedup → bottleneck delta).

```python
# variation_step.py :: build_evolution_log
line = f"- step {e.get('step_index')}: {e.get('strategy') or '?'} → {sp_s} [{flag}]"
if delta:   # profiling delta vs the prior entry
    line += f" | {delta}"
if note:    # rationale / failure
    line += f" | {note}"
```

- **`notebook/` → bounded experience summary**: `_read_memory_summary` reuses
  GEAK's `WorkingNotebook.summarize_dir` (WHAT WORKED / Dead ends / per-shape).

```python
# variation_step.py :: _read_memory_summary
summary = WorkingNotebook.summarize_dir(notebook_root)
return summary or None     # None on step 1 ⇒ prompt unchanged
```

- **`direction.json` → active direction**: filled straight into the contract.

```python
# variation_step.py :: compose_task
contract = _AVO_CONTRACT.format(
    best_summary=lineage.summary(last_n=5),
    direction=direction.get("strategy") or "(none assigned — pick highest-priority pending)",
)
```

- **`.optimization_strategies.md`**: the agent reads/writes it **during the run**
  via the `strategy_manager` tool (create/add/mark) — not pre-read into the
  prompt. This is where the agent "generates strategies".

### 3.2 End — write results back

```python
# controller.py :: run (outer loop), after the agent returns
lineage.record_attempts(result)                              # → attempts.jsonl
...
committed = lineage.maybe_commit(result, repo=work_repo)     # → lineage.json + git commit/tag + patches/
_record_to_notebook(notebook_root, step_idx, result, committed)  # → notebook/
write_evolution_entry(output_dir, result, committed)             # → evolution_log/
```

`attempts.jsonl` records **every** attempt (incl. failures):

```python
# lineage_store.py :: LineageStore.record_attempts
with open(self.attempts_path, "a", encoding="utf-8") as fh:
    for attempt in result.attempts:
        row = attempt.to_dict()
        row["step_index"] = result.step_index
        fh.write(json.dumps(row, default=str) + "\n")
```

`lineage.json` / git / `patches/` are written **only if the commit gate passes**
(`maybe_commit`). `evolution_log/step_*.json` is written **regardless** of
commit (failures record a `failure` field).

---

## 4. Supervisor flow (on stall / REDIRECT)

### 4.1 Build a read-only diagnosis bundle

```python
# supervisor.py :: build_bundle
bundle = {
    "stagnation": {"reason": signal.reason, "counters": signal.counters},
    "lineage_summary": lineage.summary(last_n=8),          # lineage.json
    "current_direction": lineage.current_direction(),      # direction.json
    "best_speedup": lineage.best_speedup,                  # lineage.json
    "recent_attempts": _recent_attempts(lineage, limit=10), # attempts.jsonl
    "strategy_state": _read_strategy_state(output_dir),     # .optimization_strategies.md
    "profile_bottleneck": _read_profile_bottleneck(output_dir),  # profile.json
}
```

Key sources:

- `recent_attempts` ← last 10 lines of **`attempts.jsonl`**:

```python
# supervisor.py :: _recent_attempts
for line in lines[-limit:]:
    if line.strip():
        rows.append(json.loads(line))
```

- `strategy_state` ← **`.optimization_strategies.md`** bucketed by status (so the
  supervisor avoids re-proposing failed/successful directions):

```python
# supervisor.py :: _read_strategy_state
buckets = {"successful": [], "failed": [], "pending": [], "exploring": []}
for _idx, strat in manager.list_strategies():
    buckets.setdefault(strat.status.value, []).append(strat.name)
return buckets
```

### 4.2 Write the directive back to the strategy state

```python
# supervisor.py :: apply_directive
if manager is not None:
    _mark_failed_by_name(manager, mark_failed, diagnosis)   # → mark [failed]
    for strat in new_strategies:
        manager.add_strategy(name=..., description=..., expected=..., target=...)
    manager.add_note(f"[avo-supervisor] {diagnosis}")
...
lineage.set_direction(next_strategy, assigned_by="supervisor", supervisor_cycle=...)  # → direction.json
```

Before writing, the directive is **self-validated** against the strategy state —
already-tried directions are dropped; if nothing novel remains, a fallback is
spliced in, so every cycle yields a fresh move:

```python
# supervisor.py :: _validate_directive
tried = _tried_set(bundle)            # from strategy_state + current_direction
novel = [s for s in proposed if s.name and s.name.lower() not in tried and not dup]
if not novel:                         # all proposed already tried
    novel = _fallback_directive(bundle)["new_strategies"][:1]
directive["new_strategies"] = novel
```

The directive is also appended to `supervisor_log.jsonl` (`_log_supervisor`), but
that file is **audit-only** — it is never fed back into planning.

---

## 5. Easily-confused points

1. **`attempts.jsonl` vs `lineage.json`.** The former records **all attempts**
   (incl. failures, for supervisor diagnosis); the latter records **only commits
   that passed the gate** (for prompt injection of "success history" + start
   selection). This is the paper's "500+ attempts → ~40 commits".

2. **Role of the commit log.** The prompt carries **truncated diffs**; full
   versions are pulled by the agent itself via `git show avo-v{id}` inside the
   worktree (`build_lineage_context` prints this hint). Git history is the
   agent's **on-demand deep-dive** channel, not a pre-read. (Commit messages are
   also enriched with speedup/latency/strategy/rationale — see the README's
   "Inspecting the lineage".)

3. **`.optimization_strategies.md` is the single strategy state machine.** Both
   the agent tool and the supervisor read/write it, and it is shared run-wide
   (P-mem-1). `StrategyManager.create()` preserves experience statuses
   (failed/skipped/etc.) across re-creates, so "known dead ends" survive between
   steps.

4. **`infra_failure` is NOT part of strategy generation** — it only drives
   "harness broken → abort", unrelated to planning:

```python
# controller.py :: _peek_infra_failure
for br in results_dir.glob("*/best_results.json"):
    data = json.loads(br.read_text(encoding="utf-8"))
    if data.get("infra_failure"):
        return str(data.get("infra_failure_reason") or "unknown")
return None
```

---

## 6. One-sentence summary

`.optimization_strategies.md` is the **strategy state of record**;
`lineage.json` + `patches/` + git provide **success history + code**;
`attempts.jsonl` + `evolution_log/` + `notebook/` + `profile.json` provide the
**attempt / causal / experience / bottleneck** signals. Each step reads these
into the prompt for the agent to plan; on stall they are aggregated into a bundle
for the supervisor to re-plan; both write their results back into the strategy
state — forming a cross-step closed loop.
