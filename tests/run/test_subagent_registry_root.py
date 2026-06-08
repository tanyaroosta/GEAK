"""Discovery-root resolution for the v3 preprocess SubagentRegistry.

Non-editable pip installs don't ship the repo-root ``subagents/`` tree, which
causes ``SubagentRegistry`` to discover nothing ("<none discovered>") and the
harness-sanitizer/generator/verifier subagents to be unavailable. The registry
honours ``GEAK_SUBAGENTS_ROOT`` and (added) ``GEAK_ROOT`` so a deployment can
point at the checkout without shipping subagents inside the wheel.
"""

from __future__ import annotations

from pathlib import Path

from minisweagent.run.preprocess_v3.registry import _default_root


def _make_subagent_tree(base: Path) -> Path:
    sub = base / "subagents" / "preprocess" / "harness-sanitizer"
    sub.mkdir(parents=True)
    (sub / "SUBAGENT.yaml").write_text(
        "name: harness-sanitizer\ndescription: d\nsystem_prompt: p\n",
        encoding="utf-8",
    )
    return base / "subagents" / "preprocess"


def test_geak_subagents_root_wins(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit" / "preprocess"
    explicit.mkdir(parents=True)
    monkeypatch.setenv("GEAK_SUBAGENTS_ROOT", str(explicit))
    monkeypatch.setenv("GEAK_ROOT", str(tmp_path / "elsewhere"))
    assert _default_root() == explicit


def test_geak_root_fallback_used_when_subdir_exists(tmp_path, monkeypatch):
    monkeypatch.delenv("GEAK_SUBAGENTS_ROOT", raising=False)
    expected = _make_subagent_tree(tmp_path)
    monkeypatch.setenv("GEAK_ROOT", str(tmp_path))
    assert _default_root() == expected


def test_geak_root_ignored_when_subdir_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("GEAK_SUBAGENTS_ROOT", raising=False)
    # GEAK_ROOT set but no subagents/preprocess under it → fall through.
    monkeypatch.setenv("GEAK_ROOT", str(tmp_path))
    result = _default_root()
    assert result != tmp_path / "subagents" / "preprocess"
