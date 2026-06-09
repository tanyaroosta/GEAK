"""save_and_test must loudly warn when it captures an empty (0-byte) patch.

A common failure on multi-repo setups: the agent edits the kernel in a DIFFERENT
repo (e.g. the original source tree it `cd`'d into for an A/B test) instead of the
worktree. ``git diff`` of the worktree is then empty → the candidate is a no-op →
speedup clamps to 1.0 → nothing commits. The warning must call this out and name
the worktree so the agent corrects course.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

from minisweagent.tools.save_and_test import SaveAndTestContext, SaveAndTestTool


def _tool(tmp_path):
    tool = SaveAndTestTool()
    tool.set_context(
        SaveAndTestContext(
            cwd=str(tmp_path / "worktree"),
            test_command="echo ok",
            timeout=10,
            patch_output_dir=None,
        )
    )
    return tool


def test_empty_patch_warns_with_worktree_and_other_repo_hint(tmp_path):
    tool = _tool(tmp_path)
    with (
        mock.patch.object(SaveAndTestTool, "_get_patch_content", return_value=""),
        mock.patch.object(SaveAndTestTool, "_run_test", return_value=("baseline ran", True, 0)),
        mock.patch.object(SaveAndTestTool, "_maybe_profile_patch", return_value=None),
    ):
        result = tool(description="my attempt")

    out = result["output"]
    assert "NO CODE CHANGES DETECTED" in out
    assert "EMPTY patch (0 bytes)" in out
    # Names the worktree and warns about editing a different repo.
    assert str((tmp_path / "worktree").resolve()) in out
    assert "DIFFERENT repo" in out


def test_nonempty_patch_has_no_warning(tmp_path):
    tool = _tool(tmp_path)
    patch = "diff --git a/kernel.py b/kernel.py\n@@ -1 +1 @@\n-old\n+new\n"
    with (
        mock.patch.object(SaveAndTestTool, "_get_patch_content", return_value=patch),
        mock.patch.object(SaveAndTestTool, "_run_test", return_value=("ok", True, 0)),
        mock.patch.object(SaveAndTestTool, "_maybe_profile_patch", return_value=None),
    ):
        result = tool()

    assert "NO CODE CHANGES DETECTED" not in result["output"]
