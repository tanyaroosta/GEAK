"""Unit tests for AVO ``--kernel-url`` remapping into the isolated work repo.

Preprocess runs on the isolated clone (``work_repo``), not the user's original
repo, so a *path-style* ``--kernel-url`` that names the original repo must be
redirected to the matching file inside the clone. Real URLs (``scheme://``) and
absolute paths outside the repo must pass through untouched.
"""

from __future__ import annotations

from pathlib import Path

from minisweagent.run.avo.controller import _remap_kernel_url


def test_none_passthrough(tmp_path):
    repo = tmp_path / "orig"
    work = tmp_path / "out" / "avo_repo"
    assert _remap_kernel_url(None, repo, work) is None


def test_empty_passthrough(tmp_path):
    repo = tmp_path / "orig"
    work = tmp_path / "out" / "avo_repo"
    assert _remap_kernel_url("", repo, work) == ""


def test_url_passthrough(tmp_path):
    repo = tmp_path / "orig"
    work = tmp_path / "out" / "avo_repo"
    assert _remap_kernel_url("https://hf.co/x/kernel.py", repo, work) == "https://hf.co/x/kernel.py"
    assert _remap_kernel_url("s3://bucket/kernel.py", repo, work) == "s3://bucket/kernel.py"


def test_absolute_path_under_repo_is_remapped(tmp_path):
    repo = tmp_path / "orig"
    (repo / "src").mkdir(parents=True)
    work = tmp_path / "out" / "avo_repo"
    work.mkdir(parents=True)

    given = repo / "src" / "knn.hip"
    out = _remap_kernel_url(str(given), repo, work)

    assert Path(out) == work / "src" / "knn.hip"


def test_relative_path_under_repo_is_remapped(tmp_path):
    repo = tmp_path / "orig"
    work = tmp_path / "out" / "avo_repo"

    out = _remap_kernel_url("src/knn.hip", repo, work)

    # Relative paths are interpreted as repo-relative → land under the clone.
    assert Path(out) == work / "src" / "knn.hip"


def test_absolute_path_outside_repo_passthrough(tmp_path):
    repo = tmp_path / "orig"
    repo.mkdir(parents=True)
    work = tmp_path / "out" / "avo_repo"
    outside = tmp_path / "elsewhere" / "kernel.hip"

    out = _remap_kernel_url(str(outside), repo, work)

    assert Path(out) == outside
