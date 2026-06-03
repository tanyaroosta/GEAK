import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import minisweagent.run.preprocess.resolve_kernel_url as resolve_kernel_url_module
from minisweagent.run.preprocess_v3.adapter import _preprocess_result_to_legacy_context, _resolve_kernel_and_repo
from minisweagent.run.preprocess_v3.baseline import _build_env
from minisweagent.run.preprocess_v3.orchestrator import (
    FinishedSuccessfully,
    PreprocessOrchestratorAgent,
    PreprocessOrchestratorConfig,
)
from minisweagent.run.preprocess_v3.tools import (
    _make_tool_commandment_from_user_command,
    _make_tool_dispatch_subagent,
    _make_tool_finish_preprocess,
    _resolve_gate_work_dir,
)


def test_resolve_kernel_path_relative_to_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    kernel = repo / "kernels" / "silu.hip"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("// hip kernel\n")

    resolved_kernel, resolved_repo = _resolve_kernel_and_repo("kernels/silu.hip", repo, console=None)

    assert resolved_kernel == kernel.resolve()
    assert resolved_repo == str(repo.resolve())


def test_resolve_kernel_fallback_uses_legacy_resolver_keys(tmp_path: Path, monkeypatch) -> None:
    cloned_repo = tmp_path / "cloned-repo"
    kernel = cloned_repo / "kernel.py"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("# kernel\n")

    def fake_resolve_kernel_url(kernel_url: str, repo: str | None = None) -> dict:
        assert kernel_url == "https://example.test/repo/blob/main/kernel.py"
        assert repo == str(tmp_path / "repo")
        return {
            "error": None,
            "local_file_path": str(kernel),
            "local_repo_path": str(cloned_repo),
        }

    monkeypatch.setattr(resolve_kernel_url_module, "resolve_kernel_url", fake_resolve_kernel_url)

    resolved_kernel, resolved_repo = _resolve_kernel_and_repo(
        "https://example.test/repo/blob/main/kernel.py",
        tmp_path / "repo",
        console=None,
    )

    assert resolved_kernel == kernel.resolve()
    assert resolved_repo == str(cloned_repo.resolve())


def test_path_a_commandment_runs_user_command_through_run_sh(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    out_path = tmp_path / "COMMANDMENT.md"
    raw_command = (
        f"python3 {repo}/scripts/task_runner.py compile && "
        "python3 scripts/task_runner.py correctness && "
        "python3 scripts/task_runner.py performance"
    )
    agent = PreprocessOrchestratorAgent(
        model=object(),
        config=PreprocessOrchestratorConfig(repo=repo),
    )

    tool = _make_tool_commandment_from_user_command(agent)
    result = tool(
        run_command=raw_command,
        out_path=str(out_path),
        modes_covered=["benchmark"],
        inferred_modes=["correctness", "full_benchmark"],
    )

    text = out_path.read_text()
    assert result["ok"] is True
    assert "printf '#!/bin/bash" in text
    assert "exec bash -lc" in text
    assert "${GEAK_WORK_DIR}/run.sh" in text
    assert "cd ${GEAK_WORK_DIR} && python3" not in text
    assert str(repo) not in text
    assert "${GEAK_WORK_DIR}/scripts/task_runner.py" in text


def test_dispatch_subagent_uses_sandbox_worktree_env(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "kernel.py").write_text("# kernel\n")
    output_dir = tmp_path / "out"
    agent = PreprocessOrchestratorAgent(
        model=object(),
        config=PreprocessOrchestratorConfig(repo=repo),
    )
    agent._extra_template_vars = {
        "repo_root": str(repo),
        "output_dir": str(output_dir),
        "gpu_id": 2,
    }
    seen: dict = {}

    class FakeDispatcher:
        def __call__(self, **kwargs):
            seen.update(kwargs)
            return {
                "name": kwargs["name"],
                "success": True,
                "output": f"HARNESS_PATH: {output_dir / '_preprocess_subagent_worktree' / 'harness.py'}",
            }

    tool = _make_tool_dispatch_subagent(agent, FakeDispatcher())
    result = tool(name="harness-generator", task="make a harness", context={"repo_root": str(repo)})

    sandbox = output_dir / "_preprocess_subagent_worktree"
    assert result["success"] is True
    assert Path(seen["cwd"]) == sandbox.resolve()
    assert sandbox.is_dir()
    assert (sandbox / "kernel.py").is_file()
    assert seen["context"]["sandbox_repo_root"] == str(sandbox.resolve())
    assert seen["context"]["_tool_env"]["GEAK_REPO_ROOT"] == str(repo.resolve())
    assert seen["context"]["_tool_env"]["GEAK_WORK_DIR"] == str(sandbox.resolve())
    assert seen["context"]["_tool_env"]["GEAK_GPU_DEVICE"] == "2"


def test_harness_generator_retry_cap_is_enforced(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "kernel.py").write_text("# kernel\n")
    output_dir = tmp_path / "out"
    agent = PreprocessOrchestratorAgent(
        model=object(),
        config=PreprocessOrchestratorConfig(repo=repo),
    )
    agent._extra_template_vars = {
        "repo_root": str(repo),
        "output_dir": str(output_dir),
        "gpu_id": 0,
    }
    calls = {"count": 0}

    class FakeDispatcher:
        def __call__(self, **kwargs):
            calls["count"] += 1
            return {"name": kwargs["name"], "success": False, "output": "HARNESS_VERIFIED=false"}

    tool = _make_tool_dispatch_subagent(agent, FakeDispatcher())
    for attempt in range(1, 4):
        result = tool(name="harness-generator", task="try", context={})
        assert result["success"] is False
        assert agent._collected["_harness_generator_attempts"] == attempt

    capped = tool(name="harness-generator", task="try again", context={})
    assert capped["success"] is False
    assert "retry budget exhausted" in capped["error"]
    assert calls["count"] == 3


def test_build_env_exports_geak_work_dir(tmp_path: Path, monkeypatch) -> None:
    """The baseline/profile gate must export GEAK_WORK_DIR + GEAK_GPU_DEVICE.

    Regression: a contract-compliant HIP/CUDA harness resolves its ``.cu``
    source from ``os.environ['GEAK_WORK_DIR']``; without it the harness fell
    back to its own directory and the correctness gate died with
    FileNotFoundError on a perfectly valid kernel.
    """
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)
    monkeypatch.delenv("GEAK_GPU_DEVICE", raising=False)
    work = tmp_path / "worktree"
    work.mkdir()

    env = _build_env(work, gpu_id=3)

    assert env["GEAK_WORK_DIR"] == str(work)
    assert env["GEAK_GPU_DEVICE"] == "3"
    assert env["HIP_VISIBLE_DEVICES"] == "3"
    assert str(work) in env["PYTHONPATH"].split(":")


def test_build_env_does_not_override_external_geak_work_dir(tmp_path: Path, monkeypatch) -> None:
    """``setdefault`` keeps an externally-pinned worktree authoritative."""
    monkeypatch.setenv("GEAK_WORK_DIR", "/external/pinned")
    env = _build_env(tmp_path, gpu_id=0)
    assert env["GEAK_WORK_DIR"] == "/external/pinned"


def test_build_env_without_work_dir_does_not_inject(monkeypatch) -> None:
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)
    env = _build_env(None, gpu_id=0)
    assert "GEAK_WORK_DIR" not in env


def test_resolve_gate_work_dir_defaults_to_sandbox_and_publishes_env(tmp_path: Path, monkeypatch) -> None:
    """With no explicit work_dir, the gate routes through the subagent sandbox
    worktree and publishes the GEAK_* contract vars into ``os.environ`` so
    profiler-mcp's child process inherits them."""
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "kernel.py").write_text("# kernel\n")
    output_dir = tmp_path / "out"
    agent = PreprocessOrchestratorAgent(
        model=object(),
        config=PreprocessOrchestratorConfig(repo=repo),
    )
    agent._extra_template_vars = {
        "repo_root": str(repo),
        "output_dir": str(output_dir),
        "gpu_id": 1,
    }

    resolved = _resolve_gate_work_dir(agent, None)

    sandbox = (output_dir / "_preprocess_subagent_worktree").resolve()
    assert resolved == sandbox
    assert os.environ["GEAK_WORK_DIR"] == str(sandbox)
    assert os.environ["GEAK_REPO_ROOT"] == str(repo.resolve())
    # Make sure we don't leak the tmp sandbox path into sibling tests.
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)
    monkeypatch.delenv("GEAK_REPO_ROOT", raising=False)


def test_resolve_gate_work_dir_respects_explicit_work_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    agent = PreprocessOrchestratorAgent(
        model=object(),
        config=PreprocessOrchestratorConfig(repo=repo),
    )
    agent._extra_template_vars = {"repo_root": str(repo), "output_dir": str(tmp_path / "out"), "gpu_id": 0}

    explicit = tmp_path / "explicit_worktree"
    resolved = _resolve_gate_work_dir(agent, str(explicit))

    assert resolved == explicit
    monkeypatch.delenv("GEAK_WORK_DIR", raising=False)


def test_finish_preprocess_allows_failed_result_to_terminate() -> None:
    agent = PreprocessOrchestratorAgent(model=object())
    agent._collected = {}
    tool = _make_tool_finish_preprocess(agent)

    with pytest.raises(FinishedSuccessfully):
        tool(errors=["harness-generator retry budget exhausted"])


def test_legacy_context_recovers_harness_path_from_promoted_command(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    harness = repo / "tests" / "test_topk_harness.py"
    kernel = repo / "aiter" / "ops" / "triton" / "topk.py"
    output_dir = tmp_path / "out"
    harness.parent.mkdir(parents=True)
    kernel.parent.mkdir(parents=True)
    output_dir.mkdir()
    harness.write_text(
        "import argparse\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--profile', action='store_true')\n"
        "parser.add_argument('--correctness', action='store_true')\n"
        "parser.add_argument('--benchmark', action='store_true')\n"
        "parser.add_argument('--full-benchmark', action='store_true')\n"
        "parser.add_argument('--iterations', type=int, default=1)\n"
        "print('harness')\n"
    )
    kernel.write_text("# kernel\n")
    commandment = output_dir / "COMMANDMENT.md"
    commandment.write_text("# Commandment\n")
    baseline = SimpleNamespace(
        median_ms=1.25,
        samples_ms=[1.2, 1.3],
        stdev_ms=0.1,
        repeats=2,
        command="python harness --benchmark",
        success=True,
        raw_outputs=[
            {
                "returncode": 0,
                "stdout": "GEAK_RESULT_LATENCY_MS=1.25\n",
                "latency_ms": 1.25,
            }
        ],
    )
    result = SimpleNamespace(
        kernel_path=kernel,
        kernel_language=SimpleNamespace(name="triton"),
        baseline=baseline,
        full_benchmark_stdout=None,
        profile=None,
        commandment_path=commandment,
        codebase_context=None,
        harness_path=None,
        translation=None,
        subagent_runs=[],
        elapsed_s=1.0,
        path_taken="A",
    )

    ctx = _preprocess_result_to_legacy_context(
        result=result,
        repo_root=str(repo),
        output_dir=output_dir,
        kernel_path_input=kernel,
        eval_command=f"python {harness}",
    )

    assert ctx["test_command"] == f"python {harness}"
    assert ctx["harness_path"] == str(harness.resolve())
    assert ctx["benchmark_baseline"] == str(output_dir / "benchmark_baseline.txt")
    assert ctx["full_benchmark_baseline"] == str(output_dir / "full_benchmark_baseline.txt")
    assert (output_dir / "benchmark_baseline.txt").read_text() == "GEAK_RESULT_LATENCY_MS=1.25\n"
    assert ctx["v3_path_taken"] == "A"
