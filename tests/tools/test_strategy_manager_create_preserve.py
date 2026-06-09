"""Regression: ``StrategyManager.create`` preserves accumulated experience.

AVO pins ``.optimization_strategies.md`` to one run-wide location so the
"tried / failed" memory persists across evolution steps. But each step runs a
fresh agent that re-initialises its plan with the ``create`` tool, which used to
*overwrite* the file — wiping the failed/skipped history (the most valuable part
on high-baseline kernels where every attempt is expensive). ``create`` now
carries experience-status strategies forward (appended after the new ones, so
index-based ``mark``/``update`` stay correct), unless
``GEAK_STRATEGY_CREATE_OVERWRITE=1``.
"""

from __future__ import annotations

import pytest

from minisweagent.tools.strategy_manager import (
    Baseline,
    Strategy,
    StrategyManager,
    StrategyManagerTool,
    StrategyStatus,
    _has_usable_metrics,
)


def _make_strategy(name, status=StrategyStatus.PENDING, description="d"):
    return Strategy(name=name, status=status, description=description)


def _seed_old(path):
    """Seed a file with mixed-status strategies via a hard overwrite."""
    mgr = StrategyManager(str(path))
    mgr.create(
        Baseline(metrics={"latency_ms": "100"}),
        [
            _make_strategy("Grid reorder", StrategyStatus.FAILED),
            _make_strategy("Contiguous stride", StrategyStatus.SKIPPED),
            _make_strategy("Vectorize load", StrategyStatus.SUCCESSFUL),
            _make_strategy("Old pending idea", StrategyStatus.PENDING),
            _make_strategy("Old exploring idea", StrategyStatus.EXPLORING),
        ],
    )
    return mgr


def test_create_preserves_experience_and_drops_untried(tmp_path):
    path = tmp_path / ".optimization_strategies.md"
    _seed_old(path)

    mgr = StrategyManager(str(path))
    carried = mgr.create(
        Baseline(metrics={"latency_ms": "100"}),
        [_make_strategy("New split_k"), _make_strategy("New fused scope")],
    )

    # 3 experience entries carried (FAILED + SKIPPED + SUCCESSFUL).
    assert carried == 3

    loaded = mgr.load()
    names = [s.name for s in loaded.strategies]

    # New strategies stay at the head (indices 1..N) so mark/update by index works.
    assert names[:2] == ["New split_k", "New fused scope"]
    # Experience (failed/skipped/successful) carried over.
    assert "Grid reorder" in names
    assert "Contiguous stride" in names
    assert "Vectorize load" in names
    # Untried/in-progress leftovers from the dead agent's plan are dropped.
    assert "Old pending idea" not in names
    assert "Old exploring idea" not in names

    # Carried strategies keep their original status.
    by_name = {s.name: s for s in loaded.strategies}
    assert by_name["Grid reorder"].status is StrategyStatus.FAILED
    assert by_name["Contiguous stride"].status is StrategyStatus.SKIPPED


def test_create_dedups_by_name_new_wins(tmp_path):
    path = tmp_path / ".optimization_strategies.md"
    _seed_old(path)

    mgr = StrategyManager(str(path))
    # Re-propose a previously-failed strategy name → new (pending) entry wins,
    # no duplicate name remains.
    mgr.create(Baseline(metrics={"latency_ms": "100"}), [_make_strategy("Grid reorder")])

    loaded = mgr.load()
    names = [s.name for s in loaded.strategies]
    assert names.count("Grid reorder") == 1
    assert names[0] == "Grid reorder"
    assert loaded.strategies[0].status is StrategyStatus.PENDING


def test_create_preserves_baseline_when_new_has_none(tmp_path):
    path = tmp_path / ".optimization_strategies.md"
    _seed_old(path)

    mgr = StrategyManager(str(path))
    mgr.create(Baseline(metrics={}), [_make_strategy("New idea")])

    loaded = mgr.load()
    assert loaded.baseline.metrics.get("latency_ms") == "100"


def test_create_overwrite_env_restores_hard_reset(tmp_path, monkeypatch):
    path = tmp_path / ".optimization_strategies.md"
    _seed_old(path)

    monkeypatch.setenv("GEAK_STRATEGY_CREATE_OVERWRITE", "1")
    mgr = StrategyManager(str(path))
    carried = mgr.create(Baseline(metrics={"latency_ms": "100"}), [_make_strategy("Only one")])

    assert carried == 0
    loaded = mgr.load()
    assert [s.name for s in loaded.strategies] == ["Only one"]


def test_create_fresh_file_unchanged(tmp_path):
    path = tmp_path / ".optimization_strategies.md"
    mgr = StrategyManager(str(path))
    mgr.create(
        Baseline(metrics={"latency_ms": "100"}),
        [_make_strategy("A"), _make_strategy("B")],
    )
    loaded = mgr.load()
    assert [s.name for s in loaded.strategies] == ["A", "B"]


def test_has_usable_metrics():
    assert _has_usable_metrics(Baseline(metrics={"latency_ms": "100"})) is True
    assert _has_usable_metrics(Baseline(metrics={})) is False
    assert _has_usable_metrics(Baseline(metrics={"": ""})) is False
    assert _has_usable_metrics(Baseline(metrics={"  ": "  "})) is False
    assert _has_usable_metrics(None) is False


def test_create_preserves_old_baseline_when_new_has_only_empty_metrics(tmp_path):
    # Regression: an agent re-creating with a junk baseline (e.g. {"": ""} from a
    # stray ":") must NOT clobber the real prior baseline with a "- :" line.
    path = tmp_path / ".optimization_strategies.md"
    StrategyManager(str(path)).create(Baseline(metrics={"latency_ms": "1.46"}), [_make_strategy("S1")])

    StrategyManager(str(path)).create(Baseline(metrics={"": ""}), [_make_strategy("S2")])

    loaded = StrategyManager(str(path)).load()
    assert loaded.baseline.metrics.get("latency_ms") == "1.46"
    assert "" not in loaded.baseline.metrics


def test_tool_create_drops_empty_metric_key(tmp_path):
    path = tmp_path / ".optimization_strategies.md"
    tool = StrategyManagerTool(str(path))
    # ":" alone parses to an empty key/value; it must be dropped, not rendered "- :".
    out = tool(command="create", baseline_metrics=[":", "latency_ms: 1.46"], strategies=["S1|desc"])
    assert out["returncode"] == 0
    loaded = StrategyManager(str(path)).load()
    assert loaded.baseline.metrics == {"latency_ms": "1.46"}
    assert "- :" not in path.read_text()


def test_tool_create_skips_empty_strategies(tmp_path):
    path = tmp_path / ".optimization_strategies.md"
    tool = StrategyManagerTool(str(path))
    # "" and "|" are empty specs (no name, no description) → must be skipped,
    # not written as nameless "## Strategy N:" / "[pending]" junk.
    out = tool(
        command="create",
        baseline_metrics=["latency_ms: 1.46"],
        strategies=["", "|", "Real strat|does something"],
    )
    assert out["returncode"] == 0
    loaded = StrategyManager(str(path)).load()
    assert [s.name for s in loaded.strategies] == ["Real strat"]
    text = path.read_text()
    assert "## Strategy 1: Real strat" in text
    assert "## Strategy 2:" not in text  # no nameless junk strategy
