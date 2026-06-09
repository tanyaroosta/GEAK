"""Supervisor — the LLM re-planning half of the two-layer AVO supervisor.

Responsibilities (see ``docs/developer/avo_design.md`` §8):

- :func:`build_bundle`     — assemble a read-only context bundle (lineage,
                             failures, strategy state, profile bottleneck) for
                             the supervisor to reason over.
- :func:`run_supervisor`   — obtain a JSON *directive*. Prefers the
                             ``avo-supervisor`` subagent prompt via a single LLM
                             query; falls back to a deterministic strategy
                             taxonomy when no model is available or the LLM
                             output cannot be parsed. This fallback is what
                             keeps a multi-day run progressing even if the
                             supervisor LLM misbehaves.
- :func:`apply_directive`  — execute the directive on GEAK's existing
                             ``strategy_manager`` state machine (mark failed,
                             add new strategies) and update ``direction.json``.

The supervisor never edits kernels or runs the GPU; it only proposes
directions. The controller executes its decisions.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from minisweagent import get_repo_root
from minisweagent.run.avo.lineage_store import LineageStore
from minisweagent.run.avo.stagnation import StagnationSignal

logger = logging.getLogger(__name__)

#: Warn at most once per process when the supervisor system prompt is missing
#: (the check runs every supervisor cycle; repeating the full path list is noise).
_PROMPT_MISSING_WARNED = False

# Deterministic fallback rotation — generic, language-agnostic optimization
# directions used when the LLM supervisor is unavailable or unparseable.
_FALLBACK_TAXONOMY: list[dict[str, str]] = [
    {"name": "memory_coalescing", "expected": "improve global memory access pattern"},
    {"name": "vectorized_load_store", "expected": "reduce memory transactions"},
    {"name": "shared_memory_tiling", "expected": "reduce redundant global loads"},
    {"name": "loop_unrolling", "expected": "expose more ILP"},
    {"name": "occupancy_tuning", "expected": "rebalance registers / block size"},
    {"name": "pipeline_overlap", "expected": "hide latency by overlapping stages"},
    {"name": "warp_specialization", "expected": "split warp roles to overlap work"},
    {"name": "reduce_synchronization", "expected": "remove unnecessary barriers/fences"},
]


def build_bundle(signal: StagnationSignal, lineage: LineageStore, step_dir: Path, output_dir: Path) -> str:
    """Build the read-only stagnation bundle (JSON string) for the supervisor."""
    bundle: dict[str, Any] = {
        "stagnation": {"reason": signal.reason, "counters": signal.counters},
        "lineage_summary": lineage.summary(last_n=8),
        "current_direction": lineage.current_direction(),
        "best_speedup": lineage.best_speedup,
        "recent_attempts": _recent_attempts(lineage, limit=10),
        # P-mem-1: read the run-wide strategy file (same path the variation agents
        # write to), not a per-step dir, so the supervisor sees the real
        # tried/failed history.
        "strategy_state": _read_strategy_state(output_dir),
        "profile_bottleneck": _read_profile_bottleneck(output_dir),
    }
    return json.dumps(bundle, indent=2, default=str)


def run_supervisor(bundle: str, avo_config: dict, *, model: Any = None) -> dict:
    """Return a directive dict. LLM-first, self-validated, deterministic-fallback."""
    if model is not None:
        directive = _run_llm_supervisor(bundle, model)
        if directive is not None:
            return _validate_directive(directive, bundle)
        logger.warning("supervisor: LLM path failed/unparseable; using fallback taxonomy.")
    return _fallback_directive(bundle)


def _validate_directive(directive: dict, bundle: str) -> dict:
    """Self-verify the LLM directive against known-tried strategies (objectivity).

    The LLM can propose directions already marked failed / already the current
    one. We drop those deterministically; if no genuinely-novel direction
    remains, we splice in the next untried fallback-taxonomy direction so the run
    always gets a fresh move. This turns a subjective single-shot proposal into
    a checked one without extra model calls.
    """
    tried = _tried_set(bundle)
    proposed = directive.get("new_strategies") or []
    novel = []
    seen: set[str] = set()
    for strat in proposed:
        name = str(strat.get("name", "")).strip()
        key = name.lower()
        if not name or key in tried or key in seen:
            continue
        seen.add(key)
        novel.append(strat)
    if not novel:
        logger.info("supervisor: all proposed directions already tried; splicing fallback taxonomy.")
        fb = _fallback_directive(bundle).get("new_strategies") or []
        novel = fb[:1]
    directive["new_strategies"] = novel
    return directive


def _tried_set(bundle: str) -> set[str]:
    tried: set[str] = set()
    try:
        data = json.loads(bundle)
        state = data.get("strategy_state", {}) or {}
        for bucket in ("failed", "successful", "exploring", "skipped"):
            for item in state.get(bucket, []) or []:
                tried.add(str(item).lower())
        cur = (data.get("current_direction", {}) or {}).get("strategy")
        if cur:
            tried.add(str(cur).lower())
    except (json.JSONDecodeError, AttributeError):
        pass
    return tried


def apply_directive(
    directive: dict,
    lineage: LineageStore,
    strategy_file: Path,
    *,
    supervisor_cycle: int,
    repo: Path | None = None,
) -> None:
    """Execute a supervisor directive against GEAK's strategy_manager + lineage."""
    from minisweagent.tools.strategy_manager import StrategyManager

    diagnosis = str(directive.get("diagnosis", "")).strip()
    mark_failed = directive.get("mark_failed") or []
    new_strategies = directive.get("new_strategies") or []
    backtrack_to = directive.get("backtrack_to_id")

    manager: StrategyManager | None = None
    if strategy_file.exists():
        manager = StrategyManager(str(strategy_file))

    if manager is not None:
        _mark_failed_by_name(manager, mark_failed, diagnosis)
        for strat in new_strategies:
            try:
                manager.add_strategy(
                    name=str(strat.get("name", "unnamed")),
                    description=str(strat.get("name", "unnamed")),
                    expected=str(strat.get("expected", "")),
                    target=strat.get("priority"),
                )
            except Exception as exc:  # noqa: BLE001 — strategy I/O is best-effort
                logger.warning("supervisor: add_strategy failed for %r: %s", strat, exc)
        try:
            manager.add_note(f"[avo-supervisor] {diagnosis}")
        except Exception:  # noqa: BLE001
            logger.debug("supervisor: add_note failed", exc_info=True)

    # Pick the next direction: first proposed new strategy, else current.
    next_strategy = ""
    if new_strategies:
        next_strategy = str(new_strategies[0].get("name", ""))
    lineage.set_direction(next_strategy, assigned_by="supervisor", supervisor_cycle=supervisor_cycle)

    # Optional backtrack to an earlier lineage node (P2): move the active-best
    # pointer and, if we have the repo, reset the worktree to that version.
    if backtrack_to:
        logger.info("supervisor: directive requests backtrack to %s", backtrack_to)
        if lineage.set_best_pointer(str(backtrack_to)) and repo is not None:
            lineage.reset_worktree_to(repo, str(backtrack_to))

    _log_supervisor(lineage, directive, supervisor_cycle)


# ---------------------------------------------------------------------------
# LLM path
# ---------------------------------------------------------------------------


def _run_llm_supervisor(bundle: str, model: Any) -> dict | None:
    """Single-shot LLM query using the avo-supervisor system prompt."""
    system_prompt = _load_supervisor_system_prompt()
    if not system_prompt:
        return None
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Stagnation bundle:\n{bundle}\n\nReturn ONLY the JSON directive."},
    ]
    try:
        response = model.query(messages)
        if isinstance(response, dict):
            # Some "thinking" models (e.g. claude opus with extended thinking)
            # may emit the JSON inside the thinking block and leave the visible
            # text content empty — fall back to thinking so the directive isn't
            # lost. Tool-call payloads (rare here, no tools are passed) are a
            # last resort.
            content = response.get("content") or response.get("thinking") or ""
            if not content and response.get("tools"):
                content = json.dumps(response.get("tools"), default=str)
        else:
            content = str(response)
    except Exception as exc:  # noqa: BLE001 — never let supervisor errors stop the loop
        logger.warning("supervisor: model.query failed: %s", exc)
        return None
    directive = _parse_directive(content)
    if directive is None:
        # Distinguish "model returned unparseable text" from "prompt missing" /
        # "query failed" so the operator can tell why the LLM path was skipped.
        logger.warning(
            "supervisor: could not parse a JSON directive from the LLM response "
            "(content length=%d, head=%r).",
            len(content or ""),
            (content or "")[:200],
        )
    return directive


def _candidate_subagents_dirs() -> list[Path]:
    """Candidate ``subagents/`` roots, env-first.

    Non-editable pip installs don't ship ``subagents/`` (it lives at the repo
    root, outside the package), so ``get_repo_root()`` alone resolves to a
    site-packages path that lacks it — leaving the supervisor system prompt
    unfindable and the LLM supervisor permanently disabled. Honour the same
    overrides the v3 SubagentRegistry uses.
    """
    cands: list[Path] = []
    env_sub = os.environ.get("GEAK_SUBAGENTS_ROOT")
    if env_sub:
        # GEAK_SUBAGENTS_ROOT points at ``subagents/preprocess``; the supervisor
        # prompt lives one level up under ``subagents/``.
        cands.append(Path(env_sub).parent)
        cands.append(Path(env_sub))
    geak_root = os.environ.get("GEAK_ROOT")
    if geak_root:
        cands.append(Path(geak_root) / "subagents")
    # Package-relative walk (mirrors the v3 SubagentRegistry): from this file up
    # to a checkout root that has BOTH pyproject.toml and subagents/. This is the
    # reliable path for an editable install, and crucially it runs BEFORE
    # get_repo_root() — which returns ``/workspace`` whenever
    # ``/workspace/pyproject.toml`` exists (Docker convention), even when the
    # actual editable source tree (and its subagents/) lives elsewhere.
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "subagents").is_dir():
            cands.append(parent / "subagents")
            break
    try:
        cands.append(get_repo_root() / "subagents")
    except Exception:  # noqa: BLE001 — repo-root resolution is best-effort
        pass
    cands.append(Path("/workspace/subagents"))
    # De-dup while preserving order.
    seen: set[str] = set()
    uniq: list[Path] = []
    for c in cands:
        key = str(c)
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def _load_supervisor_system_prompt() -> str | None:
    global _PROMPT_MISSING_WARNED
    tried: list[str] = []
    for sub in _candidate_subagents_dirs():
        path = sub / "avo-supervisor" / "SYSTEM_PROMPT.md"
        tried.append(str(path))
        if path.exists():
            try:
                return path.read_text(encoding="utf-8")
            except OSError:
                continue
    if not _PROMPT_MISSING_WARNED:
        _PROMPT_MISSING_WARNED = True
        logger.warning(
            "supervisor: avo-supervisor/SYSTEM_PROMPT.md not found — the LLM supervisor is "
            "DISABLED and AVO will fall back to the generic taxonomy every cycle. Set "
            "GEAK_SUBAGENTS_ROOT (…/subagents/preprocess) or GEAK_ROOT (repo root), or install "
            "editable (`pip install -e .`) so subagents/ is reachable. Tried: %s",
            ", ".join(tried),
        )
    return None


#: Keys that identify a real supervisor directive (vs an incidental ``{...}``
#: that appears in the model's prose/thinking echo).
_DIRECTIVE_KEYS = ("new_strategies", "diagnosis", "mark_failed", "backtrack_to_id")


def _iter_balanced_json(text: str):
    """Yield every top-level balanced ``{...}`` substring in ``text``.

    More robust than a single greedy ``\\{.*\\}`` (which over-captures when the
    response wraps JSON in prose or emits multiple objects) and than a lazy
    ``\\{.*?\\}`` (which under-captures nested objects).
    """
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                yield text[start : i + 1]
                start = -1


def _parse_directive(content: str) -> dict | None:
    """Extract a JSON directive from an LLM response.

    Tolerant of: ```json fences, prose/thinking text wrapped around the JSON,
    multiple objects, and nested braces. Among all parseable objects we prefer
    one that looks like a directive (has a known key), else the largest — so an
    incidental ``{}`` in the prose doesn't win over the real payload.
    """
    if not content:
        return None

    candidates: list[str] = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
    candidates.extend(_iter_balanced_json(content))

    parsed: list[dict] = []
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            parsed.append(obj)
    if not parsed:
        return None

    directive_shaped = [d for d in parsed if any(k in d for k in _DIRECTIVE_KEYS)]
    pool = directive_shaped or parsed
    return max(pool, key=lambda d: len(json.dumps(d, default=str)))


# ---------------------------------------------------------------------------
# Deterministic fallback
# ---------------------------------------------------------------------------


def _fallback_directive(bundle: str) -> dict:
    """Pick the next untried taxonomy direction based on the strategy state."""
    tried: set[str] = set()
    try:
        data = json.loads(bundle)
        for item in data.get("strategy_state", {}).get("failed", []):
            tried.add(str(item).lower())
        cur = data.get("current_direction", {}).get("strategy")
        if cur:
            tried.add(str(cur).lower())
    except (json.JSONDecodeError, AttributeError):
        pass

    nxt = next((t for t in _FALLBACK_TAXONOMY if t["name"] not in tried), _FALLBACK_TAXONOMY[0])
    return {
        "diagnosis": "fallback: LLM supervisor unavailable; rotating to next generic direction.",
        "mark_failed": [],
        "new_strategies": [{"name": nxt["name"], "priority": "high", "expected": nxt["expected"]}],
        "backtrack_to_id": None,
    }


# ---------------------------------------------------------------------------
# Bundle helpers
# ---------------------------------------------------------------------------


def _recent_attempts(lineage: LineageStore, limit: int) -> list[dict]:
    path = lineage.attempts_path
    if not path.exists():
        return []
    rows: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines[-limit:]:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        pass
    return rows


def _read_strategy_state(base_dir: Path) -> dict:
    strat_file = base_dir / ".optimization_strategies.md"
    if not strat_file.exists():
        return {"successful": [], "failed": [], "pending": []}
    try:
        from minisweagent.tools.strategy_manager import StrategyManager

        manager = StrategyManager(str(strat_file))
        buckets: dict[str, list[str]] = {"successful": [], "failed": [], "pending": [], "exploring": []}
        for _idx, strat in manager.list_strategies():
            buckets.setdefault(strat.status.value, []).append(strat.name)
        return buckets
    except Exception:  # noqa: BLE001
        return {"successful": [], "failed": [], "pending": []}


def _read_profile_bottleneck(output_dir: Path) -> str:
    profile = Path(output_dir) / "profile.json"
    if not profile.exists():
        return "unknown (no profile.json)"
    try:
        data = json.loads(profile.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unknown (unreadable profile.json)"
    for key in ("bottleneck", "bottleneck_type", "summary", "limiter"):
        if key in data:
            return str(data[key])
    return "unknown (no bottleneck field)"


def _mark_failed_by_name(manager: Any, names: list, diagnosis: str) -> None:
    if not names:
        return
    lowered = {str(n).lower() for n in names}
    try:
        for idx, strat in manager.list_strategies():
            if strat.name.lower() in lowered:
                manager.mark_status(idx, "failed", result="superseded by supervisor", details=diagnosis[:200])
    except Exception as exc:  # noqa: BLE001
        logger.warning("supervisor: mark_failed_by_name failed: %s", exc)


def _log_supervisor(lineage: LineageStore, directive: dict, supervisor_cycle: int) -> None:
    log_path = lineage.state_dir / "supervisor_log.jsonl"
    try:
        import time

        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"ts": time.time(), "cycle": supervisor_cycle, "directive": directive},
                    default=str,
                )
                + "\n"
            )
    except OSError:
        logger.debug("supervisor: failed to write supervisor_log.jsonl", exc_info=True)
