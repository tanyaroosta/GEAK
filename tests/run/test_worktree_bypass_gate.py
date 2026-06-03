"""Regression tests for the deterministic worktree-bypass gate (issue #246).

Covers the three static detectors that keep a harness from silently evaluating
the UNPATCHED baseline (the "always ~1.00x speedup" class):

* ``find_source_repo_path_leaks`` — hardcoded source-repo absolute paths.
* ``find_aiter_routing_violation`` — aiter editable-install JIT routing.
* ``BashCommand._blocked_scan_root`` — recursive-scan firewall scope-awareness.

These are GPU-free and run in CI as the always-on guard for the bypass bug, so
the corrupted-worktree A/B (which needs a GPU) can't be the only regression net.
"""

from __future__ import annotations

import pytest

from minisweagent.kernel_languages.contract import (
    find_aiter_routing_violation,
    find_source_repo_path_leaks,
)
from minisweagent.tools.bash_command import BashCommand


@pytest.fixture(autouse=True)
def _clear_repo_env(monkeypatch):
    """The leak detector reads GEAK_REPO_ROOT / GEAK_WORK_DIR from the env. Clear
    them so the backstop-pattern tests are hermetic (repo_root passed explicitly
    where a prefix match is intended)."""
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)


# ---------------------------------------------------------------------------
# find_source_repo_path_leaks — true positives (must be rejected)
# ---------------------------------------------------------------------------


def test_leak_repo_root_constant_literal():
    leaks = find_source_repo_path_leaks('REPO_ROOT = "/sgl-workspace/sglang"\n')
    assert leaks, "module-level REPO_ROOT source literal must be flagged"


def test_leak_syspath_absolute_literal():
    src = 'import sys\nsys.path.insert(0, "/sgl-workspace/sglang/python")\n'
    assert find_source_repo_path_leaks(src)


def test_leak_compiler_include_into_source_repo():
    src = 'cmd = ["hipcc", "-I/sgl-workspace/sglang/sgl-kernel/include", "-x", "hip"]\n'
    assert find_source_repo_path_leaks(src)


def test_leak_bare_literal_in_candidate_list():
    # Hidden in a list later fed into sys.path via a variable (backstop 3). The
    # file must manipulate import/include paths for backstop (3) to fire.
    src = 'import sys\nCANDS = ["/sgl-workspace/sglang/python"]\nfor p in CANDS:\n    sys.path.insert(0, p)\n'
    assert find_source_repo_path_leaks(src)


def test_leak_prefix_match_with_explicit_repo_root():
    src = 'KERNEL = "/my/custom/repo/python/kernels/foo.py"\nimport sys\nsys.path.insert(0, KERNEL)\n'
    assert find_source_repo_path_leaks(src, repo_root="/my/custom/repo")


# ---------------------------------------------------------------------------
# find_source_repo_path_leaks — true negatives (must be allowed)
# ---------------------------------------------------------------------------


def test_allow_env_derived_default():
    src = 'import os\nWORK_DIR = os.environ.get("GEAK_WORK_DIR", "/sgl-workspace/sglang")\n'
    assert find_source_repo_path_leaks(src) == []


def test_allow_system_include_rocm():
    # Comment #1 regression: -I/opt/rocm/include is a legitimate toolchain
    # include, NOT a source-repo bypass, and must not trip backstop (2).
    src = 'cmd = ["hipcc", "-I/opt/rocm/include", "-x", "hip"]\n'
    assert find_source_repo_path_leaks(src) == []


def test_allow_system_include_usr():
    src = 'flags = "-I/usr/include -I/usr/local/include"\n'
    assert find_source_repo_path_leaks(src) == []


def test_allow_worktree_derived_include():
    src = (
        "import os\n"
        'WORK_DIR = os.environ.get("GEAK_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))\n'
        'cmd = ["hipcc", f"-I{WORK_DIR}/csrc/include", "-x", "hip"]\n'
    )
    assert find_source_repo_path_leaks(src) == []


# ---------------------------------------------------------------------------
# find_aiter_routing_violation
# ---------------------------------------------------------------------------


def test_aiter_non_aiter_harness_is_ignored():
    assert find_aiter_routing_violation("import torch\nx = torch.zeros(8)\n") is None


def test_aiter_triton_harness_with_torch_cuda_not_flagged():
    # Regression: a pure aiter-Triton harness (no csrc build) that merely uses
    # `torch.cuda` must NOT be flagged for missing AITER_META_DIR — the old
    # `".cu" in text` heuristic matched the `.cu` substring inside `torch.cuda`.
    src = "import torch\nfrom aiter.ops.triton._triton_kernels.foo import bar\nx = torch.cuda.synchronize()\n"
    assert find_aiter_routing_violation(src) is None


def test_aiter_missing_meta_dir():
    src = "import aiter\nout = aiter.silu_and_mul(x)  # compiles csrc/*.cu\n"
    msg = find_aiter_routing_violation(src)
    assert msg and "AITER_META_DIR" in msg


def test_aiter_missing_jit_dir():
    src = 'import os\nos.environ["AITER_META_DIR"] = WORK_DIR\nimport aiter  # csrc\n'
    msg = find_aiter_routing_violation(src)
    assert msg and "AITER_JIT_DIR" in msg


def test_aiter_correct_routing_before_import():
    src = (
        "import os\n"
        'os.environ["AITER_META_DIR"] = WORK_DIR\n'
        'os.environ["AITER_JIT_DIR"] = os.path.join(WORK_DIR, "_geak_build")\n'
        "import aiter  # csrc/*.cu JIT\n"
    )
    assert find_aiter_routing_violation(src) is None


def test_aiter_routing_set_after_import_is_rejected():
    # Comment #3 regression: presence is not enough — vars set AFTER import are
    # ignored by aiter (already bound to baseline), so the gate must flag this.
    src = (
        "import os\n"
        "import aiter  # csrc/*.cu JIT\n"
        'os.environ["AITER_META_DIR"] = WORK_DIR\n'
        'os.environ["AITER_JIT_DIR"] = os.path.join(WORK_DIR, "_geak_build")\n'
    )
    msg = find_aiter_routing_violation(src)
    assert msg and "AFTER" in msg


def test_aiter_jit_dir_after_import_is_rejected():
    src = (
        "import os\n"
        'os.environ["AITER_META_DIR"] = WORK_DIR\n'
        "import aiter  # csrc\n"
        'os.environ["AITER_JIT_DIR"] = os.path.join(WORK_DIR, "_geak_build")\n'
    )
    msg = find_aiter_routing_violation(src)
    assert msg and "AFTER" in msg and "AITER_JIT_DIR" in msg


# ---------------------------------------------------------------------------
# BashCommand recursive-scan firewall — scope awareness (comment #2)
# ---------------------------------------------------------------------------


def test_deny_blocks_unbounded_wekafs_scan(monkeypatch):
    monkeypatch.setenv("GEAK_SEARCH_DENY_ROOTS", "/wekafs")
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)
    hit = BashCommand._blocked_scan_root("grep -r pattern /wekafs/datasets")
    assert hit is not None


def test_deny_allows_worktree_scoped_scan_under_wekafs(monkeypatch):
    # Comment #2 regression: a /wekafs-hosted worktree must stay searchable when
    # the scan is scoped to $GEAK_WORK_DIR, even though it resolves under /wekafs.
    monkeypatch.setenv("GEAK_SEARCH_DENY_ROOTS", "/wekafs")
    monkeypatch.setenv("GEAK_WORK_DIR", "/wekafs/runs/job1/worktrees/slot_0")
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)
    hit = BashCommand._blocked_scan_root("grep -r pattern /wekafs/runs/job1/worktrees/slot_0/csrc")
    assert hit is None


def test_deny_still_blocks_sibling_wekafs_path_outside_worktree(monkeypatch):
    monkeypatch.setenv("GEAK_SEARCH_DENY_ROOTS", "/wekafs")
    monkeypatch.setenv("GEAK_WORK_DIR", "/wekafs/runs/job1/worktrees/slot_0")
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)
    hit = BashCommand._blocked_scan_root("grep -r pattern /wekafs/runs/job1/other")
    assert hit is not None
