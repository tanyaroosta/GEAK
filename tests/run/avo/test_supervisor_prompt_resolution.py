"""Supervisor system-prompt resolution + directive parsing.

The LLM supervisor was permanently disabled (every cycle fell back to the
generic taxonomy) because ``SYSTEM_PROMPT.md`` resolved only via
``get_repo_root()`` — which points at site-packages on a non-editable install
where ``subagents/`` isn't shipped. Resolution now honours GEAK_SUBAGENTS_ROOT /
GEAK_ROOT, and parse failures are distinguished from a missing prompt.
"""

from __future__ import annotations

import minisweagent.run.avo.supervisor as sup
from minisweagent.run.avo.supervisor import (
    _load_supervisor_system_prompt,
    _parse_directive,
)


def _seed_prompt(subagents_dir):
    d = subagents_dir / "avo-supervisor"
    d.mkdir(parents=True, exist_ok=True)
    (d / "SYSTEM_PROMPT.md").write_text("SUPERVISOR SYSTEM PROMPT", encoding="utf-8")


def test_prompt_found_via_geak_subagents_root(tmp_path, monkeypatch):
    # GEAK_SUBAGENTS_ROOT points at <root>/subagents/preprocess; the prompt is
    # one level up under <root>/subagents/avo-supervisor/.
    subagents = tmp_path / "subagents"
    _seed_prompt(subagents)
    monkeypatch.setenv("GEAK_SUBAGENTS_ROOT", str(subagents / "preprocess"))
    monkeypatch.delenv("GEAK_ROOT", raising=False)

    assert _load_supervisor_system_prompt() == "SUPERVISOR SYSTEM PROMPT"


def test_prompt_found_via_geak_root(tmp_path, monkeypatch):
    _seed_prompt(tmp_path / "subagents")
    monkeypatch.delenv("GEAK_SUBAGENTS_ROOT", raising=False)
    monkeypatch.setenv("GEAK_ROOT", str(tmp_path))

    assert _load_supervisor_system_prompt() == "SUPERVISOR SYSTEM PROMPT"


def test_prompt_found_via_package_walk_when_get_repo_root_is_wrong(tmp_path, monkeypatch):
    # Editable checkout at tmp_path/GEAK with subagents/, while get_repo_root()
    # (mis)resolves to a /workspace-like dir that lacks subagents/ — the exact
    # container trap: /workspace/pyproject.toml exists but the real source tree
    # is elsewhere. The package-relative walk must still find the prompt.
    checkout = tmp_path / "GEAK"
    fake_file = checkout / "src" / "minisweagent" / "run" / "avo" / "supervisor.py"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("# stub\n")
    (checkout / "pyproject.toml").write_text("[project]\n")
    _seed_prompt(checkout / "subagents")

    wrong_root = tmp_path / "workspace"
    wrong_root.mkdir()
    monkeypatch.delenv("GEAK_SUBAGENTS_ROOT", raising=False)
    monkeypatch.delenv("GEAK_ROOT", raising=False)
    monkeypatch.setattr(sup, "__file__", str(fake_file))
    monkeypatch.setattr(sup, "get_repo_root", lambda: wrong_root)

    assert _load_supervisor_system_prompt() == "SUPERVISOR SYSTEM PROMPT"


def test_prompt_missing_warns_once_and_returns_none(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.setenv("GEAK_SUBAGENTS_ROOT", str(tmp_path / "empty" / "preprocess"))
    monkeypatch.setenv("GEAK_ROOT", str(tmp_path / "empty"))
    monkeypatch.setattr(sup, "get_repo_root", lambda: tmp_path / "empty", raising=True)
    # Neutralize the package-relative walk too: point __file__ at an isolated
    # location with no pyproject.toml + subagents/ ancestor.
    isolated = tmp_path / "isolated" / "supervisor.py"
    isolated.parent.mkdir(parents=True)
    isolated.write_text("# stub\n")
    monkeypatch.setattr(sup, "__file__", str(isolated))
    monkeypatch.setattr(sup, "_PROMPT_MISSING_WARNED", False, raising=False)
    logging.getLogger("minisweagent").propagate = True

    with caplog.at_level("WARNING", logger="minisweagent.run.avo.supervisor"):
        assert _load_supervisor_system_prompt() is None
        _load_supervisor_system_prompt()  # second call must NOT warn again

    warnings = [r for r in caplog.records if "SYSTEM_PROMPT.md not found" in r.message]
    assert len(warnings) == 1


def test_parse_directive_fenced_json():
    content = 'here you go:\n```json\n{"diagnosis": "d", "new_strategies": []}\n```\n'
    out = _parse_directive(content)
    assert out == {"diagnosis": "d", "new_strategies": []}


def test_parse_directive_bare_json():
    content = 'prose {"a": 1, "new_strategies": [{"name": "x"}]} trailing'
    out = _parse_directive(content)
    assert out["new_strategies"] == [{"name": "x"}]


def test_parse_directive_returns_none_on_garbage():
    assert _parse_directive("no json here at all") is None
    assert _parse_directive("") is None


def test_parse_directive_prefers_directive_shaped_over_incidental_braces():
    # An incidental ``{}`` in prose must not win over the real directive object.
    content = "I considered options {} and then decided.\n" '{"diagnosis": "d", "new_strategies": [{"name": "x"}]}'
    out = _parse_directive(content)
    assert out["diagnosis"] == "d"
    assert out["new_strategies"] == [{"name": "x"}]


def test_parse_directive_handles_nested_braces():
    content = 'prose {"diagnosis": "d", "meta": {"a": {"b": 1}}, "new_strategies": []} tail'
    out = _parse_directive(content)
    assert out["meta"] == {"a": {"b": 1}}


def test_parse_directive_multiple_objects_picks_directive():
    content = '{"unrelated": 1}\nthen\n{"new_strategies": [{"name": "y"}], "mark_failed": []}'
    out = _parse_directive(content)
    assert out["new_strategies"] == [{"name": "y"}]
