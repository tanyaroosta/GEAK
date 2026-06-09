"""``_build_env`` must pin GEAK_WORK_DIR/GEAK_REPO_ROOT to the actual work_dir.

Sanitized COMMANDMENT scripts resolve ``${GEAK_WORK_DIR:-${GEAK_REPO_ROOT:-…}}``
and ``cd`` into it. If the launching shell has a *stale* GEAK_WORK_DIR exported
(e.g. a leftover pointing at a deleted prior run's avo_repo), the baseline /
correctness gate would inherit it and fail instantly with
``cd: No such file or directory`` — a bogus "broken kernel" verdict. The
baseline env must therefore override those vars with THIS run's work_dir.
"""

from __future__ import annotations

from minisweagent.run.preprocess_v3.baseline import _build_env


def test_build_env_pins_work_dir_over_stale_shell_env(tmp_path, monkeypatch):
    work = tmp_path / "run_current" / "avo_repo"
    monkeypatch.setenv("GEAK_WORK_DIR", "/data/old_run/avo_repo")  # stale
    monkeypatch.setenv("GEAK_REPO_ROOT", "/data/old_run/avo_repo")  # stale

    env = _build_env(work, gpu_id=2)

    assert env["GEAK_WORK_DIR"] == str(work)
    assert env["GEAK_REPO_ROOT"] == str(work)
    assert str(work) in env["PYTHONPATH"]
    assert env["HIP_VISIBLE_DEVICES"] == "2"


def test_build_env_no_work_dir_leaves_env_untouched(monkeypatch):
    monkeypatch.setenv("GEAK_WORK_DIR", "/data/old_run/avo_repo")
    env = _build_env(None, gpu_id=0)
    # With no work_dir there's nothing to pin to; inherited value is preserved.
    assert env["GEAK_WORK_DIR"] == "/data/old_run/avo_repo"
