from __future__ import annotations

from pathlib import Path

from minisweagent.run.preprocess.compile_profile import (
    infer_kernel_language_kind,
    is_commandment_section_executable,
    normalize_compile_for_worktree,
    render_worktree_setup_block,
    resolve_compile_profile,
    validate_commandment_executable_sections,
    write_evaluation_contract,
)


def test_infer_kernel_language_kind_cu_is_cpp() -> None:
    assert infer_kernel_language_kind("/repo/kernels/foo.cu") == "cpp"


def test_infer_kernel_language_kind_header_extensions_are_cpp() -> None:
    """Header-only HIP/CUDA kernels must still pick up the cpp profile path.

    Regression test: ``.cuh`` and friends used to fall through to
    ``kind="python"`` and skip the ``jit_ext`` / ``prefix_pip`` selection.
    """
    for suffix in (".cuh", ".hpp", ".hxx", ".hh", ".h", ".hip"):
        assert infer_kernel_language_kind(f"/repo/kernels/foo{suffix}") == "cpp", suffix


def test_aiter_cuh_kernel_still_resolves_jit_ext_profile(tmp_path: Path) -> None:
    """A header-only ``.cuh`` kernel under an aiter-style repo must still
    pick up the ``jit_ext`` profile (AITER_JIT_DIR isolation), not fall back
    to the language-agnostic ``none`` profile.
    """
    repo = tmp_path / "aiter"
    repo.mkdir()
    (repo / "setup.py").write_text("# pkg", encoding="utf-8")
    kernel = repo / "csrc" / "include" / "kernel.cuh"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("template <typename T> __device__ void k();\n", encoding="utf-8")

    profile = resolve_compile_profile(kernel_path=kernel, repo_root=repo)

    assert profile.name == "jit_ext"
    assert profile.kernel_language_kind == "cpp"


def test_normalize_compile_rewrites_repo_root(tmp_path: Path) -> None:
    repo = tmp_path / "aiter"
    repo.mkdir()
    cmd = f"cd {repo} && make -j8"
    normalized = normalize_compile_for_worktree(cmd, repo_root=repo)
    assert normalized is not None
    assert str(repo) not in normalized
    assert "${GEAK_WORK_DIR}" in normalized


def test_aiter_repo_uses_jit_ext_profile(tmp_path: Path) -> None:
    repo = tmp_path / "aiter"
    repo.mkdir()
    (repo / "setup.py").write_text("# pkg", encoding="utf-8")
    kernel = repo / "csrc" / "kernels" / "k.cu"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("__global__ void k() {}", encoding="utf-8")

    profile = resolve_compile_profile(kernel_path=kernel, repo_root=repo)
    env_block = "\n".join(profile.env_exports)

    assert profile.name == "jit_ext"
    assert profile.kernel_language_kind == "cpp"
    # Cache isolation: separate AITER_JIT_DIR per worktree.
    assert "AITER_JIT_DIR" in env_block
    # aiter is import-time JIT: torch.utils.cpp_extension / aiter.jit handle
    # both the directory creation and the actual compile themselves.
    assert profile.compile_command is None


def test_jit_ext_profile_forces_rebuild_and_worktree_source(tmp_path: Path) -> None:
    """Regression guard for the silent-stale-.so hazard.

    aiter caches by ``.so`` filename only -- no source mtime/hash check.
    Without these two env vars, the second ``save_and_test`` iteration would
    load the first iteration's stale ``.so`` and silently ignore the agent's
    latest patch:

    * ``AITER_META_DIR=${GEAK_WORK_DIR}`` -- compile sources come from the
      agent's patched worktree, not the globally installed aiter package.
    * ``AITER_REBUILD=1`` (default) -- forces aiter to rebuild the target
      module once per ``python3`` process, so each iteration gets a fresh
      ``.so``.
    """
    repo = tmp_path / "aiter"
    repo.mkdir()
    (repo / "setup.py").write_text("# pkg", encoding="utf-8")
    kernel = repo / "csrc" / "kernels" / "k.cu"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("__global__ void k() {}", encoding="utf-8")

    profile = resolve_compile_profile(kernel_path=kernel, repo_root=repo)
    env_block = "\n".join(profile.env_exports)

    assert 'AITER_META_DIR="${GEAK_WORK_DIR}"' in env_block
    assert 'AITER_REBUILD="${AITER_REBUILD:-1}"' in env_block


def test_jit_ext_setup_has_no_flock_line(tmp_path: Path) -> None:
    """jit_ext Setup must not wrap anything in flock — there's no build to lock."""
    repo = tmp_path / "aiter"
    repo.mkdir()
    (repo / "setup.py").write_text("", encoding="utf-8")
    kernel = repo / "csrc" / "kernels" / "k.cu"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("", encoding="utf-8")

    profile = resolve_compile_profile(kernel_path=kernel, repo_root=repo)
    block = render_worktree_setup_block(profile, include_run_sh=False)

    assert "flock" not in block
    assert "AITER_JIT_DIR" in block
    assert "AITER_META_DIR" in block
    assert "AITER_REBUILD" in block
    assert "TORCH_EXTENSIONS_DIR" in block


def test_vllm_repo_uses_prefix_pip(tmp_path: Path) -> None:
    repo = tmp_path / "vllm"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='vllm'\n", encoding="utf-8")
    kernel = repo / "csrc" / "attention.cu"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("__global__ void k() {}", encoding="utf-8")

    profile = resolve_compile_profile(kernel_path=kernel, repo_root=repo)

    assert profile.name == "prefix_pip"
    assert profile.compile_command is not None
    assert "site-packages" in profile.compile_command
    # ISSUE-3: pip --target is idempotent; we must not wipe site-packages
    assert "rm -rf" not in profile.compile_command


def test_render_worktree_setup_contains_isolation_markers() -> None:
    profile = resolve_compile_profile(
        kernel_path="/repo/k.cu",
        repo_root="/repo",
        compile_profile_override="none",
    )
    block = render_worktree_setup_block(profile, include_run_sh=False)
    assert "GEAK_BUILD_ROOT" in block
    assert "TORCH_EXTENSIONS_DIR" in block
    assert "PIP_CACHE_DIR" in block


def test_render_worktree_setup_run_sh_styles() -> None:
    profile = resolve_compile_profile(
        kernel_path="/repo/k.cu",
        repo_root="/repo",
        compile_profile_override="none",
    )
    py_block = render_worktree_setup_block(profile, include_run_sh=True, run_sh_style="python")
    assert "exec python3" in py_block
    assert "exec bash -lc" not in py_block

    bash_block = render_worktree_setup_block(profile, include_run_sh=True, run_sh_style="bash")
    assert "exec bash -lc" in bash_block
    assert "exec python3" not in bash_block


def test_validate_commandment_rejects_path_a_correctness(tmp_path: Path) -> None:
    cmd = tmp_path / "COMMANDMENT.md"
    cmd.write_text(
        "\n".join(
            [
                "# Commandment",
                "",
                "## Setup",
                "",
                "```bash",
                'export GEAK_BUILD_ROOT="${GEAK_WORK_DIR}/.geak_build"',
                "```",
                "",
                "## Correctness",
                "",
                "```bash",
                "# PATH_A_PARTIAL_COVERAGE: correctness not covered",
                "```",
                "",
                "## Benchmark",
                "",
                "```bash",
                "echo ok",
                "```",
                "",
                "## Full Benchmark",
                "",
                "```bash",
                "echo ok",
                "```",
                "",
                "## Profile",
                "",
                "```bash",
                "echo ok",
                "```",
            ]
        ),
        encoding="utf-8",
    )

    errors = validate_commandment_executable_sections(cmd)
    assert errors
    assert any("CORRECTNESS" in err for err in errors)


def test_validate_commandment_rejects_path_a_benchmark(tmp_path: Path) -> None:
    cmd = tmp_path / "COMMANDMENT.md"
    cmd.write_text(
        "\n".join(
            [
                "# Commandment",
                "",
                "## Setup",
                "",
                "```bash",
                'export GEAK_BUILD_ROOT="${GEAK_WORK_DIR}/.geak_build"',
                "```",
                "",
                "## Correctness",
                "",
                "```bash",
                "python3 harness.py --correctness",
                "```",
                "",
                "## Benchmark",
                "",
                "```bash",
                "# PATH_A_PARTIAL_COVERAGE: benchmark not covered",
                "```",
                "",
                "## Full Benchmark",
                "",
                "```bash",
                "# PATH_A_PARTIAL_COVERAGE: full_benchmark not covered",
                "```",
                "",
                "## Profile",
                "",
                "```bash",
                "echo ok",
                "```",
            ]
        ),
        encoding="utf-8",
    )

    errors = validate_commandment_executable_sections(cmd)
    assert errors
    assert any("BENCHMARK" in err for err in errors)


def test_validate_commandment_accepts_full_benchmark_only(tmp_path: Path) -> None:
    cmd = tmp_path / "COMMANDMENT.md"
    cmd.write_text(
        "\n".join(
            [
                "# Commandment",
                "",
                "## Setup",
                "",
                "```bash",
                'export GEAK_BUILD_ROOT="${GEAK_WORK_DIR}/.geak_build"',
                "```",
                "",
                "## Correctness",
                "",
                "```bash",
                "python3 harness.py --correctness",
                "```",
                "",
                "## Benchmark",
                "",
                "```bash",
                "# PATH_A_PARTIAL_COVERAGE: benchmark not covered",
                "```",
                "",
                "## Full Benchmark",
                "",
                "```bash",
                "python3 harness.py --full-benchmark",
                "```",
                "",
                "## Profile",
                "",
                "```bash",
                "echo ok",
                "```",
            ]
        ),
        encoding="utf-8",
    )

    errors = validate_commandment_executable_sections(cmd)
    assert not errors


def test_is_commandment_section_executable() -> None:
    assert not is_commandment_section_executable("# PATH_A_PARTIAL_COVERAGE: x")
    assert is_commandment_section_executable("python3 harness.py --correctness")


def test_write_evaluation_contract_roundtrip(tmp_path: Path) -> None:
    repo = tmp_path / "sglang"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    kernel = repo / "csrc" / "k.cu"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("__global__ void k() {}", encoding="utf-8")

    profile = resolve_compile_profile(kernel_path=kernel, repo_root=repo)
    contract = {"compile_profile": profile.name, **{"compile_command": profile.compile_command}}
    path = write_evaluation_contract(tmp_path, {"version": 1, **contract})
    assert path.is_file()
