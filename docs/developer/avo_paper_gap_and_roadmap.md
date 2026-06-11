# AVO — Paper Cross-Check & Improvement Roadmap

This document (1) cross-checks GEAK's AVO implementation against the **actual NVIDIA
AVO paper** (*Agentic Variation Operators for Autonomous Evolutionary Search*,
arXiv:2603.24517, Chen et al., NVIDIA), and (2) lays out a **prioritized
improvement roadmap**. Items grounded in the paper are tagged **[paper]**; items
that are independent engineering judgment are tagged **[eng]**.

> Companion docs: [`avo_design.md`](avo_design.md) (top-level + feature/paper
> table), [`avo_strategy_dataflow.md`](avo_strategy_dataflow.md),
> [`avo_parallel_start_points_design.md`](avo_parallel_start_points_design.md),
> [`avo_memory_design.md`](avo_memory_design.md).

---

## 1. What the paper actually does (verified against arXiv:2603.24517)

- **Operator** (§3.1): `Vary(P_t) = Agent(P_t, K, f)` — one self-directed coding
  agent subsumes Sample + Generate + evaluation. `P_t` = full lineage of
  (solution, score) pairs; `K` = knowledge base (CUDA/PTX/Blackwell docs + FA4
  source); `f` = per-config score vector, correctness-fail → 0.
- **Single lineage by choice** (§2.1, §3.3): population/island/MAP-Elites is
  declared *orthogonal* and left to future work; the paper uses single-lineage
  "to isolate the effect of the operator itself".
- **Persistent memory** (§4.1): **one long-running agent** whose *conversation
  history* accumulates the full context of prior edits, compiler outputs,
  profiling, and reasoning across the whole run.
- **Commit gate** (§3.2): commit when correctness passes **and** the benchmark
  score *matches or improves* the best committed version; failed intermediates
  stay in the agent's internal trajectory, not the committed lineage.
- **Scoring** (Fig. 5): running-best **geometric mean** throughput across configs.
- **Self-supervision** (§3.3): detects stall / unproductive cycles and
  intervenes by steering toward several candidate directions.
- **Agent self-revisits** (§3.3): the agent itself decides when to revisit
  earlier versions in `P_t` (it has all of `P_t` in context).
- **Measurement** (§4.1): FA4 warm-up/repeat **plus 10 runs for mean + stddev**.
- **Domain**: MHA/GQA attention, CUDA + inline PTX, NVIDIA B200; 7-day run,
  500+ directions → 40 committed versions; beats cuDNN +3.5%, FA4 +10.5%.

## 2. Deviation map (paper vs GEAK-AVO)

| Aspect | Paper | GEAK-AVO | Type |
|--------|-------|----------|------|
| Operator = single agent (§3.1) | yes | `OptimizationAgent` per step | ✅ match |
| Lineage `P_t` + git commits (§3.3) | yes | `LineageStore` + `avo-v{N}` tags | ✅ match |
| Commit gate correct ∧ ≥best (§3.2) | yes | `maybe_commit` (+ extra guards) | ✅ match (＋hardening) |
| Per-config geomean scoring (Fig.5) | yes | per-shape geomean `_apply_verified_score` | ✅ match |
| Examine multiple prior impls (§3.2) | yes | `build_lineage_context` | ✅ match |
| Self-supervision on stall (§3.3) | yes | 2-layer detector + LLM supervisor | ✅ match (＋elaborated) |
| MHA→GQA transfer (§4.3) | yes | `kernel_adaptation.md` (doc) | ✅ match (doc) |
| Single lineage by choice (§2.1) | yes (deliberate) | yes | ✅ match (faithful) |
| **Persistent memory = one agent's conversation history (§4.1)** | continuous raw context | **fresh agent/step + reconstructed 3-layer memory** | ⚠️ **deviation** |
| **Revisit earlier versions (§3.3)** | agent self-decides (has full `P_t`) | external `active_best_id` + supervisor `backtrack_to_id`; reset-to-best each step | ⚠️ deviation (consequence of above) |
| **Measurement rigor (§4.1)** | warm-up + 10× mean/stddev | default `verify_repeats=1`, `significance_margin=0` | ⚠️ deviation |
| ESCALATE parallel rescue | not in paper | added (diversified workers + `evaluate_round_best`) | ➕ AVO addition |
| Anti-lazy floor / per-shape guard / infra-abort / test-protect | not in paper | added | ➕ AVO addition (net positive) |
| Domain / hardware | CUDA+PTX, B200, attention | multi-backend (Triton/HIP), kernel-agnostic | ↔ generalization |
| Paper attention experiments reproduced | n/a | **not yet** | ⬜ open |

**Bottom line:** mechanism coverage is high and faithful. The substantive
deviations are: (a) *reconstructed* vs *continuous* memory, (b) *external* vs
*agent-internal* revisit/backtrack, (c) *weaker default measurement rigor*. The
single-lineage "limitation" is **faithful to the paper's deliberate choice**, not
a gap.

---

## 3. Improvement roadmap (prioritized)

Priority = impact × (1 / risk). Each item notes rationale, change-surface, and
risk. **Discussion artifact — nothing here is implemented yet.**

### Tier 1 — high impact, low risk

#### 1.1 Measurement stability by default **[paper]**
- **Why:** the paper runs warm-up + **10× mean/stddev**; GEAK-AVO defaults to a
  single measurement (`verify_repeats=1`, `significance_margin=0.0`). In an
  evolutionary loop, benchmark noise **compounds**: one noisy "win" commits and
  every later step branches from a false best.
- **Proposal:** default `verify_repeats>=3` (median) + a non-zero
  `commit_significance_margin`; optionally **auto-calibrate** the noise floor
  from baseline variance (coefficient of variation) measured once at seed time.
- **Change-surface:** config defaults in `geak_avo.yaml`; `_apply_verified_score`
  already supports repeats — mostly a defaults/calibration change.
- **Risk:** low (more verify time per step; mitigated by Tier-1.2).

#### 1.2 Two-stage evaluation: cheap pre-screen → full verify **[eng]**
- **Why:** every commit gate runs full `FULL_BENCHMARK + PROFILE` (profiling
  dominates; observed verify times of hundreds of seconds). `verify_cache` (C2)
  and skip-on-no-gain (C3) help but the floor is still expensive.
- **Proposal:** add a cheap quick-bench (few iters / single shape) that discards
  obvious losers before the expensive full verify; only survivors get the full,
  noise-robust measurement (pairs naturally with 1.1).
- **Change-surface:** new pre-screen step in the controller's verify path.
- **Risk:** low–medium (must ensure the pre-screen never discards a true win →
  keep its threshold loose).

#### 1.3 Reproduce the paper's A/B claim (validation) **[paper]**
- **Why:** Phase 4 (single-lineage AVO vs GEAK round-loop; commits/hour,
  speedup/hour) is still unimplemented. "AVO beats the round loop" is currently a
  design argument, not a measurement.
- **Proposal:** a controlled A/B harness on a fixed kernel + fixed budget,
  reporting commits/hour and speedup/hour. Optionally an attention target to
  approach the paper's regime (on available HW).
- **Change-surface:** a benchmarking script + a small results doc; no core change.
- **Risk:** low (pure measurement) — but GPU-time cost.

### Tier 2 — high impact, medium risk

#### 2.1 Closer-to-paper continuous memory (P-mem-3 option B) **[paper]**
- **Why:** the single biggest deviation (§4.1). Today's reconstruction is a
  bounded *summary*; the paper keeps *raw* compiler/profiler transcripts and the
  agent's cross-version reasoning chain.
- **Proposal:** carry a **rolling, compressed agent context** across steps (e.g.
  a periodically-summarized transcript window appended to the next step), staying
  within the bounded-context guarantees of §15.1. Not a literal persistent agent
  (which conflicts with per-step worktree reset), but a stronger approximation.
- **Change-surface:** new memory layer in `variation_step` + bounded compaction.
- **Risk:** medium (context-budget management; summary quality).

#### 2.2 Multi-start-point / Diverse Fan-out **[eng]**
- **Why:** escape local optima; better use of 2–4 GPUs. See the dedicated draft
  [`avo_parallel_start_points_design.md`](avo_parallel_start_points_design.md).
- **Note:** this *extends beyond* the paper's deliberate single-lineage setting —
  do it as an **opt-in** mode so the default stays paper-faithful.
- **Change-surface:** `select_start_points` policy + generalize ESCALATE workers
  to per-worker start refs + GPU round-robin.
- **Risk:** medium (parallel correctness/noise; mitigated by 1-GPU-per-worker).

#### 2.3 Pareto / per-shape champions in the lineage **[eng]**
- **Why:** geomean can bury shape-specialists (a version strong on shape A but
  not top-geomean never enters the lineage or becomes a start point). The paper
  reports per-config curves (Fig. 5) — keeping per-config winners is consistent.
- **Proposal:** additionally retain per-shape champion versions (MAP-Elites
  flavor) for use as diverse start points and for multi-shape deployment.
- **Change-surface:** lineage retention policy + selection.
- **Risk:** medium (lineage semantics; interacts with 2.2).

### Tier 3 — refinement / longer-term

#### 3.1 Adaptive stagnation thresholds **[eng]**
- Static global thresholds treat "slow-but-real" like "dead" (`trend_window`
  only partially mitigates). Use EWMA of per-step delta, or "no commit AND
  negative trend". Low risk, moderate payoff.

#### 3.2 Cross-session knowledge base **[eng]**
- `GEAK_SAVE_TO_KNOWLEDGE_BASE` is not wired into AVO → every run cold-starts.
  Persist committed patches keyed by kernel metadata `(kernel, dtype, arch)` for
  cross-run seeding (FACT-style reuse). Larger effort; compounding payoff.

#### 3.3 Agent-internal revisit (toward §3.3) **[paper]**
- The paper's agent self-decides when to revisit earlier `P_t`. Today AVO resets
  to best and relies on the supervisor's single-pointer backtrack. Could expose
  more of `P_t` (already partly via `build_lineage_context`) and let the step
  choose its own base — overlaps with 2.2/2.3.

#### 3.4 Early-abandon signal (opt-in) **[eng]**
- AVO uses the full budget by design (§15.2). For multi-day runs, a conservative
  "long-term zero progress + repeated ineffective ESCALATE → finalize early"
  option would save budget. Default off.

#### 3.5 Knowledge-base depth for the target domain **[paper]**
- The paper's `K` includes PTX ISA + FA4 source + arch specs. For AVO on a given
  backend, curating an equivalently deep `K` (e.g. ISA docs, exemplar kernels)
  via RAG/skills would raise the ceiling of what the agent can reason about.

---

## 4. Suggested sequencing

1. **Tier 1 first** (1.1 → 1.2 → 1.3): cheap, de-risks every later experiment by
   making measurements trustworthy and runs comparable.
2. **Then 2.1** (closer-to-paper memory) — the highest-value *fidelity* item.
3. **Then 2.2/2.3** (diversity) as **opt-in** modes once measurement is solid
   (parallel results are only meaningful with trustworthy benchmarking).
4. **Tier 3** opportunistically.

> Guardrail: keep the **default** behavior single-lineage + paper-faithful;
> diversity/parallel features land behind config flags so the baseline remains a
> clean reproduction of the AVO operator.
