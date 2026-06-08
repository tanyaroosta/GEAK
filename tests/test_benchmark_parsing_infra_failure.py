"""Infra-failure surfacing in ``rewrite_best_results``.

When every ``patch_*_test.txt`` (including the baseline) fails to produce a
benchmark result — a broken harness/env such as the ``GEAK_REPO_ROOT: unbound
variable`` wrapper bug — the outcome must NOT be silently clamped to a 1.0x
"no improvement". It must be flagged (``infra_failure``) and logged so the
failure is visible instead of burning steps with zero commits.
"""

from __future__ import annotations

import json
from pathlib import Path

from minisweagent.run.preprocess.benchmark_parsing import (
    _detect_infra_failure,
    rewrite_best_results,
)

_BASELINE = (
    "Performance: 2.0000 ms (P1)\n"
    "GEAK_RESULT_LATENCY_MS=2.0\n"
    "GEAK_RESULT_DIRECTION=lower_is_better\n"
)
_UNBOUND = "/tmp/_geak_test_cmd_x.sh: line 3: GEAK_REPO_ROOT: unbound variable\n"
_VALID = "Performance: 1.5000 ms (P1)\nGEAK_RESULT_LATENCY_MS=1.5\n"


def _seed(patch_dir: Path, *, baseline: str, tests: dict[str, str], patches: dict[str, str]):
    patch_dir.mkdir(parents=True, exist_ok=True)
    (patch_dir / "benchmark_baseline.txt").write_text(baseline)
    for name, content in tests.items():
        (patch_dir / name).write_text(content)
    for name, content in patches.items():
        (patch_dir / name).write_text(content)


def test_detect_infra_failure_flags_unbound_variable(tmp_path):
    pd = tmp_path / "task"
    _seed(
        pd,
        baseline=_BASELINE,
        tests={"patch_0_test.txt": _UNBOUND, "patch_1_test.txt": _UNBOUND},
        patches={},
    )
    assert _detect_infra_failure(pd) == "unbound variable"


def test_detect_infra_failure_none_when_any_valid(tmp_path):
    pd = tmp_path / "task"
    _seed(
        pd,
        baseline=_BASELINE,
        tests={"patch_0_test.txt": _UNBOUND, "patch_1_test.txt": _VALID},
        patches={},
    )
    assert _detect_infra_failure(pd) is None


def test_rewrite_best_results_annotates_infra_failure(tmp_path, caplog):
    pd = tmp_path / "task"
    _seed(
        pd,
        baseline=_BASELINE,
        tests={"patch_0_test.txt": _UNBOUND, "patch_1_test.txt": _UNBOUND},
        patches={"patch_0.patch": "", "patch_1.patch": "diff --git a/k b/k\n"},
    )

    with caplog.at_level("ERROR", logger="minisweagent.run.preprocess.benchmark_parsing"):
        # propagate so caplog sees it (package logger sets propagate=False)
        import logging

        logging.getLogger("minisweagent").propagate = True
        result = rewrite_best_results(pd)

    assert result is not None
    assert result["infra_failure"] is True
    assert result["infra_failure_reason"] == "unbound variable"
    assert result["best_patch_speedup"] == 1.0
    assert "INFRA FAILURE" in result["llm_selection_analysis"]
    # Persisted to disk so downstream tooling can see it.
    on_disk = json.loads((pd / "best_results.json").read_text())
    assert on_disk["infra_failure"] is True
    assert "INFRA FAILURE" in caplog.text


def test_rewrite_best_results_normal_no_infra_flag(tmp_path):
    """A genuine result (a patch beats baseline) must not be flagged infra."""
    pd = tmp_path / "task"
    _seed(
        pd,
        baseline=_BASELINE,
        tests={"patch_0_test.txt": _BASELINE, "patch_1_test.txt": _VALID},
        patches={"patch_0.patch": "", "patch_1.patch": "diff --git a/k b/k\n+x\n"},
    )
    result = rewrite_best_results(pd)
    assert result is not None
    assert result.get("infra_failure") is not True
    assert result["best_patch_speedup"] > 1.0  # 2.0 / 1.5
