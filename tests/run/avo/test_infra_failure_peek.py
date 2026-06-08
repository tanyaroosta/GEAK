"""``_peek_infra_failure`` reads the per-step infra-failure flag.

When ``rewrite_best_results`` marks a step's ``best_results.json`` with
``infra_failure`` (every patch test failed — broken harness/env, not "no
improvement"), the AVO controller must detect it so it can abort instead of
burning the whole budget on a contract that can never commit.
"""

from __future__ import annotations

import json
from pathlib import Path

from minisweagent.run.avo.controller import _peek_infra_failure


def _write_best_results(output_dir: Path, step: int, worker: str, payload: dict) -> None:
    d = output_dir / "results" / f"round_{step}" / worker
    d.mkdir(parents=True, exist_ok=True)
    (d / "best_results.json").write_text(json.dumps(payload), encoding="utf-8")


def test_returns_reason_when_flagged(tmp_path):
    _write_best_results(
        tmp_path,
        3,
        "avo-worker",
        {"best_patch_speedup": 1.0, "infra_failure": True, "infra_failure_reason": "unbound variable"},
    )
    assert _peek_infra_failure(tmp_path, 3) == "unbound variable"


def test_returns_none_when_not_flagged(tmp_path):
    _write_best_results(tmp_path, 3, "avo-worker", {"best_patch_speedup": 1.2})
    assert _peek_infra_failure(tmp_path, 3) is None


def test_returns_none_when_no_results_dir(tmp_path):
    assert _peek_infra_failure(tmp_path, 99) is None


def test_unknown_reason_when_flag_without_reason(tmp_path):
    _write_best_results(tmp_path, 1, "avo-worker", {"infra_failure": True})
    assert _peek_infra_failure(tmp_path, 1) == "unknown"


def test_ignores_malformed_json(tmp_path):
    d = tmp_path / "results" / "round_2" / "avo-worker"
    d.mkdir(parents=True)
    (d / "best_results.json").write_text("{not json")
    assert _peek_infra_failure(tmp_path, 2) is None
