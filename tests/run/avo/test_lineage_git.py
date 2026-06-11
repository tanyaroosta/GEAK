"""Git-backed tests for the AVO lineage materialization (A1) + worktree clean (A2).

These verify that ``avo-v{N}`` tags reflect the *verified* patch (not whatever the
agent left in the worktree) so the next step resumes from the real best.
Skipped when git is unavailable.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from minisweagent.run.avo.lineage_store import LineageStore
from minisweagent.run.avo.result import AttemptRecord, VariationResult

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _init_repo(repo: Path) -> None:
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t.t")
    _git(repo, "config", "user.name", "t")
    (repo / "kernel.txt").write_text("BASE\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")


def _incremental_patch(repo: Path, new_content: str, out: Path) -> Path:
    """Produce a git-diff patch (HEAD -> new_content) like save_and_test does."""
    (repo / "kernel.txt").write_text(new_content, encoding="utf-8")
    _git(repo, "add", "-N", ".")
    patch_text = _git(repo, "diff").stdout
    # revert the working change; the patch is the artifact
    _git(repo, "checkout", "-f", ".")
    _git(repo, "clean", "-fd")
    out.write_text(patch_text, encoding="utf-8")
    return out


def test_seed_tags_baseline(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    store = LineageStore(tmp_path / "avo_state")
    store.seed_from_baseline(tmp_path, repo=repo)
    assert _git(repo, "rev-parse", "avo-v0").returncode == 0


def test_commit_tag_equals_verified_patch(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    store = LineageStore(tmp_path / "avo_state")
    store.seed_from_baseline(tmp_path, repo=repo)

    patch = _incremental_patch(repo, "OPT_v1\n", tmp_path / "v1.patch")
    # Simulate the agent leaving a *different/worse* edit in the worktree.
    (repo / "kernel.txt").write_text("WORSE_ATTEMPT\n", encoding="utf-8")

    result = VariationResult(
        step_index=1,
        step_dir=repo,
        strategy="opt",
        attempts=[AttemptRecord(correctness_passed=True, verified_speedup=1.5)],
        best_patch_path=patch,
        best_speedup=1.5,
        best_correct=True,
    )
    assert store.maybe_commit(result, repo=repo) is True
    assert store.best_id == "v1"

    # The avo-v1 tag must hold the VERIFIED patch, not the worktree's worse edit.
    _git(repo, "checkout", "-f", "avo-v1")
    assert (repo / "kernel.txt").read_text().strip() == "OPT_v1"


def test_commit_message_includes_metrics(tmp_path: Path):
    """avo-vN commit/tag must carry speedup, latency, strategy, parent, per-shape."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    store = LineageStore(tmp_path / "avo_state")
    store.seed_from_baseline(tmp_path, repo=repo)
    # Pin a known baseline latency so the message can show "(baseline ...)".
    store.committed[0].latency_ms = 4.5112

    patch = _incremental_patch(repo, "OPT_v1\n", tmp_path / "v1.patch")
    result = VariationResult(
        step_index=7,
        step_dir=repo,
        strategy="vectorized loads",
        attempts=[AttemptRecord(correctness_passed=True, verified_speedup=1.85)],
        best_patch_path=patch,
        best_speedup=1.85,
        best_latency_ms=2.4385,
        best_correct=True,
        per_shape_speedups={"shapeA": 1.9, "shapeB": 1.7},
        strategy_detail={
            "expected": "~1.8x by widening global loads to vec4",
            "details": "used tl.load with vectorized offsets; aligned to 128B",
        },
        rationale="Profiling showed memory-bound loads; vectorizing cut DRAM traffic ~40%.",
    )
    assert store.maybe_commit(result, repo=repo) is True

    body = _git(repo, "log", "-1", "--format=%B", "avo-v1").stdout
    # Subject line: greppable one-liner in `git log --oneline`.
    assert "avo: avo-v1" in body
    assert "1.850x" in body
    assert "2.4385ms" in body
    assert "vectorized loads" in body
    # Body: full metadata for later auditing.
    assert "baseline 4.5112ms" in body
    assert "parent:   avo-v0" in body
    assert "step:     7" in body
    assert "shapeA=1.900x" in body and "shapeB=1.700x" in body
    # Full strategy entry + rationale (the "complete info", not just the label).
    assert "expected: ~1.8x by widening global loads to vec4" in body
    assert "details: used tl.load with vectorized offsets" in body
    assert "rationale:" in body
    assert "vectorizing cut DRAM traffic ~40%" in body


def test_reset_worktree_to_best_restores_verified(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    store = LineageStore(tmp_path / "avo_state")
    store.seed_from_baseline(tmp_path, repo=repo)
    patch = _incremental_patch(repo, "OPT_v1\n", tmp_path / "v1.patch")
    result = VariationResult(
        step_index=1,
        step_dir=repo,
        strategy="opt",
        attempts=[AttemptRecord(correctness_passed=True, verified_speedup=1.5)],
        best_patch_path=patch,
        best_speedup=1.5,
        best_correct=True,
    )
    store.maybe_commit(result, repo=repo)

    # Dirty the worktree with junk, then reset to best — junk must be gone and
    # the verified best restored.
    (repo / "junk.txt").write_text("garbage", encoding="utf-8")
    (repo / "kernel.txt").write_text("BROKEN\n", encoding="utf-8")
    store.reset_worktree_to_best(repo)
    assert (repo / "kernel.txt").read_text().strip() == "OPT_v1"
    assert not (repo / "junk.txt").exists()
