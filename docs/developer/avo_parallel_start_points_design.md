# AVO — Multi-Start-Point & Parallel Exploration (Design Draft)

> **Status: DESIGN DRAFT (not implemented).** This captures a design discussion
> for evolving AVO from a strictly greedy, single-lineage loop into one that can
> start variation steps from *multiple* points in the commit history and explore
> them *concurrently*. It is written so the details can be refined later before
> any code is written.
>
> Companion docs: [`avo_design.md`](avo_design.md) (top-level),
> [`avo_control_flow_design.md`](avo_control_flow_design.md) (execution model),
> [`run/avo/README.md`](../../src/minisweagent/run/avo/README.md) (usage).

---

## 1. Motivation

Today every variation step starts from the **single best commit** in the
lineage. This is pure hill-climbing and is prone to getting **stuck in a local
optimum**: the global best may require a *different technical route* whose early
versions are slower (and therefore never chosen as a start point).

**Primary goal (agreed):** escape local optima / explore different technical
routes. **Secondary:** make better use of available GPUs (target environment:
**2–4 dedicated GPUs**).

---

## 2. Current behavior (as of this draft)

### 2.1 Start point = global best

The main loop resets the worktree to the best commit before each step:

```text
controller.py (outer loop):
    lineage.reset_worktree_to_best(work_repo)   # → best_git_ref → best_node
```

`best_node` selection (`lineage_store.py`):

- if `active_best_id` is set → that node;
- else → `max(committed, key=speedup)` (global best by verified geomean speedup).

`active_best_id` is a **single, sticky, global pointer**. Today it is moved
**only** by the LLM supervisor's *backtrack* directive on `REDIRECT` (P2).

### 2.2 Concurrency today

The main loop is **strictly serial** (single lineage, one step at a time). The
only parallelism is the **ESCALATE rescue round**: it launches N workers
(`rescue_workers`, default 4), but **all workers start from the same best** and
diverge only by *assigned strategy/direction*. Results are scored together by
`evaluate_round_best` and folded back through the **commit gate**.

> So today we parallelize *directions*, not *start points*.

### 2.3 What the infrastructure already supports

Crucially, the storage layer is **already a tree**, not a chain:

- each `LineageNode` has a `parent_id` → the lineage is a DAG/tree;
- each committed version has its own git tag `avo-v{N}` → **any** historical
  point can be `checkout`ed and used as a fresh start;
- `top_k()` already ranks committed versions by speedup (currently used only for
  prompt injection);
- `active_best_id` already proves a step can start from an arbitrary node;
- ESCALATE already implements "**parallel workers → unified evaluation → commit
  gate fold-back**" orchestration;
- `--gpu-ids` already isolates work per device end-to-end.

**The tree is just being used as a chain** because the *policy layer* always
picks the global best. The missing piece is policy, not plumbing.

---

## 3. Design space (for the record)

### 3.1 Start-point selection policies

| Policy | Start point(s) | Best for |
|--------|----------------|----------|
| `best` (current) | global max speedup | fast convergence, tight budget |
| `top_k` | top-k by speedup (`top_k()` exists) | breadth |
| `diverse` (by strategy bucket) | best node per *strategy family*, then pick the most dissimilar | **cross-route exploration / anti-local-optimum** |
| per-shape champion (MAP-Elites flavor) | best individual per shape / behavior niche | severe multi-shape conflict |
| stagnation-triggered backtrack | an earlier ancestor when stalled (exists via supervisor, single-point) | reviving dead routes |
| bandit / UCB | treat each candidate start as an arm; score by historical gain-from-it / selection count | long, self-tuning runs |
| novelty / distance | nodes far (in patch space) from recently explored region | structural creativity |

### 3.2 Concurrency architectures

1. **Fan-out from multiple starts** — generalize ESCALATE into a normal step
   mode: pick N `(start × direction)` combos, run in parallel, score with
   `evaluate_round_best`, fold the winner back through the single commit gate.
   *Smallest change; reuses ESCALATE wholesale.*
2. **Island model (population-based)** — K parallel lineages evolving
   independently with periodic **migration**; strongest exploration, but state
   and budget management get complex.
3. **Beam search** — keep a beam of width w each "generation", expand and prune
   back to w. Between (1) and (2).

---

## 4. Recommended approach for 2–4 GPUs: **Diverse Fan-out**

Given **2–4 dedicated GPUs** and the **anti-local-optima** goal, the recommended
design is **Diverse Fan-out**: parallelize *both* start point *and* direction,
deliberately spreading starts across different technical routes, while keeping a
**single main lineage**.

### 4.1 Architecture

```text
                    ┌── worker0: start=best,        route=tiling      [GPU0]
 select_starts() ──→├── worker1: start=v7 (2nd-best, route=persistent [GPU1]
 (diverse policy)   │            different route branch)
                    └── worker2: start=v3 (older     route=vectorize   [GPU2]
                                 ancestor; revive a dead line)
                              │
                run in parallel (each pinned to its own GPU →
                benchmarks do not interfere → speedups stay trustworthy)
                              │
              evaluate_round_best → commit gate → fold winner into ONE lineage
```

### 4.2 Why this over an island model (at this GPU count)

- With only 2–4 GPUs, a true island model (K independent long lineages +
  migration) **slices the budget too thin** — each island lacks depth.
- Fan-out keeps a **single main lineage** (simple state; commit gate unchanged)
  and only parallelizes briefly *per generation* → **lowest risk**, and it
  **reuses all existing ESCALATE orchestration** (worker creation, worktree
  isolation, `evaluate_round_best`, `commit_from_round`).
- The anti-local-optima benefit comes from **start diversity**, not the number
  of islands — strategy-bucketed start selection captures ~80% of the upside.

### 4.3 Key design points

1. **Start selection = best-per-strategy-family, then pick the most diverse.**
   Bucket `committed` by `strategy` (commit messages now carry the full strategy
   entry, so this signal is rich), take each bucket's top-speedup node into a
   candidate pool, then choose N that are mutually most dissimilar.
   **Always keep ≥1 worker starting from the global best** (continued
   exploitation); the rest branch (exploration). This explore/exploit split is a
   single tunable.

2. **One worker per GPU → benchmark isolation for free.** 2–4 GPUs map to 2–4
   workers; `--gpu-ids` already isolates per device, so **no GPU lock and no
   serialized benchmarking is needed** — the noise problem is sidestepped. This
   is the main dividend of the "few dedicated GPUs" setup.

3. **Serial merge point.** Only the *agent run + verify* phase is parallel;
   `evaluate_round_best` → commit gate → updating `best`/tags stays **serial**
   (identical to ESCALATE today), so lineage consistency is preserved.

4. **De-duplication.** De-dupe `(start, direction)` combos before dispatch; also
   compare cross-worker `patch_hash` to avoid different branches converging on
   the same edit (reuse existing cycle-detection signal).

5. **Graceful degradation.** `N=1` collapses to today's serial behavior →
   **fully backward compatible**, enabling gradual rollout.

### 4.4 Risks / trade-offs

- **Cost ×N**: N agents + N verifies run together. But with dedicated GPUs,
  wall-clock may *drop* (more exploration per unit time).
- **Per-generation sync / stragglers**: the slowest worker gates the generation.
  Mitigate with per-worker timeouts, or an async work queue (advanced).
- **Explore/exploit tuning**: all-explore may delay commits. Default to "1
  exploit-best + rest explore", keep pure serial exploitation as a fallback.

---

## 5. Change-surface estimate (not yet implemented)

**Reused unchanged:** lineage tree + `parent_id`, git tags, `top_k()`, ESCALATE
worker orchestration, `evaluate_round_best`, commit gate, `--gpu-ids` isolation.

**New / modified:**

- `select_start_points(policy, n) -> list[LineageNode]` replacing the hard-wired
  "always best".
- parameterize the ESCALATE worker loop so **each worker can check out its own
  `base_ref`** (today all workers share one `reset_worktree_to_best`).
- a worker→GPU round-robin assignment.
- config schema, e.g.:

  ```yaml
  avo:
    parallel:
      workers: 3            # default 1 = current serial behavior
      start_policy: diverse # best | top_k | diverse
      exploit_best: 1       # how many workers start from the global best
  ```

---

## 6. Phased rollout

1. **Phase 1 (low risk):** keep the serial loop, but make the **start point a
   configurable policy** (best / top-k rotation / strategy-bucketed diverse).
   Validates whether start diversity alone helps, with ~zero concurrency risk.
2. **Phase 2:** generalize ESCALATE into a **standing Diverse Fan-out step** —
   multi-start × multi-direction in parallel, one GPU per worker, serial
   fold-back. Minimal viable "parallel + multi-start".
3. **Phase 3 (optional, if Phase 2 pays off and more GPUs appear):** island
   model — K parallel lineages + periodic migration.

---

## 7. Open questions (to refine later)

- **Diversity metric** for "most dissimilar starts": strategy-family only, or
  also patch-distance / AST-distance?
- **Explore/exploit ratio**: static config vs adaptive (bandit-driven)?
- **Budget split** across parallel workers: equal vs skewed toward productive
  branches?
- **Straggler handling**: per-generation barrier vs async queue?
- **Selection scoring**: should a start's "historical yield" (how much gain came
  from branching off it before) feed a UCB-style score?
- **Interaction with the supervisor**: does the supervisor pick the start
  policy / directions per generation, or is selection purely deterministic?
