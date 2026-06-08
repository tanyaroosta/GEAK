"""Regression: the test env must always define GEAK_REPO_ROOT.

COMMANDMENT-derived test wrappers run under ``set -euo pipefail`` and
dereference ``${GEAK_REPO_ROOT}``. If a caller (historically AVO variation
steps) only set GEAK_WORK_DIR, every test aborted with
"GEAK_REPO_ROOT: unbound variable" — failing the baseline and every patch
identically, so no candidate was ever scored valid and nothing committed.
``_build_test_env`` now defaults GEAK_REPO_ROOT (to GEAK_WORK_DIR, else cwd).
"""

from __future__ import annotations

import os

from minisweagent.tools.save_and_test import SaveAndTestContext, SaveAndTestTool


def _tool(tmp_path, env_vars):
    tool = SaveAndTestTool()
    tool.set_context(
        SaveAndTestContext(
            cwd=str(tmp_path),
            test_command=None,
            timeout=10,
            patch_output_dir=None,
            env_vars=env_vars,
        )
    )
    return tool


def test_repo_root_defaults_to_work_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)
    work = tmp_path / "wt"
    tool = _tool(tmp_path, {"GEAK_WORK_DIR": str(work)})

    env = tool._build_test_env()

    assert env["GEAK_REPO_ROOT"] == str(work)


def test_repo_root_preserved_when_set(tmp_path, monkeypatch):
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)
    tool = _tool(tmp_path, {"GEAK_WORK_DIR": str(tmp_path / "wt"), "GEAK_REPO_ROOT": "/orig/repo"})

    env = tool._build_test_env()

    assert env["GEAK_REPO_ROOT"] == "/orig/repo"


def test_repo_root_falls_back_to_cwd_when_no_work_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)
    tool = _tool(tmp_path, {})

    env = tool._build_test_env()

    assert env["GEAK_REPO_ROOT"] == os.getcwd()
