"""Worktree-safe compile profiles for COMMANDMENT Setup sections.

Resolves a deterministic :class:`CompileProfile` from repo layout, kernel
path, and optional user eval commands.  Rendered Setup blocks isolate build
artifacts under ``${GEAK_WORK_DIR}/.geak_build`` so parallel git worktrees do
not share global ``pip`` egg-links or ``~/.cache`` extension builds.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minisweagent.run.preprocess.contract_normalize import infer_compile_command_from_eval

logger = logging.getLogger(__name__)

#: File suffixes that signal a C/C++/HIP/CUDA kernel from a compile-profile
#: point of view (i.e. needs a real build step in Setup, not just a Python
#: import). Mirrors the broader ``_NONPY_KERNEL_SUFFIXES`` used by the
#: legacy preprocessor so ``.cuh``/``.hpp``/``.h`` header-only kernels are
#: classified as ``cpp`` and pick up ``jit_ext``/``prefix_pip``/``cmake``
#: profiles, not the language-agnostic ``none`` fallback.
_CPP_KERNEL_SUFFIXES = frozenset(
    {".cu", ".cuh", ".hip", ".cpp", ".cxx", ".cc", ".hpp", ".hxx", ".hh", ".h"}
)
_PYTHON_PACKAGING_MARKERS = ("setup.py", "pyproject.toml", "setup.cfg")


@dataclass(frozen=True)
class CompileProfile:
    """Deterministic compile strategy frozen at preprocess time."""

    name: str
    kernel_language_kind: str = "python"
    env_exports: tuple[str, ...] = ()
    compile_command: str | None = None
    post_compile_exports: tuple[str, ...] = ()
    tier0_source: str = "heuristic"


def infer_kernel_language_kind(kernel_path: Path | str) -> str:
    """Return legacy ``generate_commandment`` language kind (``cpp`` vs ``python``)."""
    suffix = Path(kernel_path).suffix.lower()
    return "cpp" if suffix in _CPP_KERNEL_SUFFIXES else "python"


def normalize_compile_for_worktree(
    command: str | None,
    *,
    repo_root: Path | str | None = None,
) -> str | None:
    """Rewrite absolute repo paths to ``${GEAK_WORK_DIR}`` for agent worktrees."""
    if not command or not str(command).strip():
        return None
    text = str(command).strip()
    if repo_root:
        root = Path(repo_root).resolve()
        text = text.replace(str(root), "${GEAK_WORK_DIR}")
        text = text.replace(str(root).replace("\\", "/"), "${GEAK_WORK_DIR}")
    text = re.sub(r"\bcd\s+\$\{GEAK_REPO_ROOT\}", "cd ${GEAK_WORK_DIR}", text)
    text = re.sub(r"\bcd\s+\$\{GEAK_WORK_DIR\}\s*&&\s*cd\s+\$\{GEAK_WORK_DIR\}", "cd ${GEAK_WORK_DIR}", text)
    return text.strip() or None


def _repo_has_packaging(repo_root: Path) -> bool:
    return any((repo_root / marker).exists() for marker in _PYTHON_PACKAGING_MARKERS)


def _profile_prefix_pip(*, kernel_language_kind: str) -> CompileProfile:
    # NOTE: we deliberately do NOT ``rm -rf site-packages`` here. ``pip install``
    # with ``--target`` is idempotent: when nothing in the project changed
    # it's a no-op (fast), when sources changed it re-installs. Wiping the
    # directory every iteration would force a multi-minute reinstall on every
    # ``save_and_test`` call.
    inner = (
        "python3 -m pip install . --no-deps --no-build-isolation --upgrade "
        '--target "${GEAK_BUILD_ROOT}/site-packages" 2>&1 | tail -20'
    )
    return CompileProfile(
        name="prefix_pip",
        kernel_language_kind=kernel_language_kind,
        compile_command=inner,
        post_compile_exports=(
            'export PYTHONPATH="${GEAK_BUILD_ROOT}/site-packages:${GEAK_WORK_DIR}:${GEAK_REPO_ROOT}:${PYTHONPATH:-}"',
        ),
        tier0_source="heuristic:prefix_pip",
    )


def _profile_jit_ext(*, kernel_language_kind: str) -> CompileProfile:
    # aiter / torch.utils.cpp_extension are import-time JIT: the *first*
    # call to a ``@compile_ops``-decorated function (e.g.
    # ``add_rmsnorm(...)``) inside CORRECTNESS triggers a hipcc build and
    # writes the resulting ``.so`` under ``AITER_JIT_DIR``. Both
    # ``torch.utils.cpp_extension.load`` and ``aiter.jit.core`` call
    # ``os.makedirs(exist_ok=True)`` before writing, so we deliberately
    # leave ``compile_command=None``.
    #
    # CRITICAL: aiter's source-change detection is just "does .so exist
    # in AITER_JIT_DIR?" -- there is NO mtime check, NO source hash. In
    # GEAK's iteration loop this would silently load the *first* iteration's
    # ``.so`` on every subsequent ``save_and_test`` call, ignoring later
    # patches. We mitigate with two env vars:
    #
    # 1. ``AITER_META_DIR=${GEAK_WORK_DIR}`` -- so aiter compiles sources
    #    from the agent's worktree, not the globally installed copy.
    #    (See ``jit/core.py`` ``AITER_CSRC_DIR = AITER_META_DIR/csrc``.)
    #
    # 2. ``AITER_REBUILD=1`` -- forces aiter to ``rm_module`` + rebuild the
    #    target module once per Python process. Since ``save_and_test``
    #    launches a fresh ``python3`` per iteration, each iteration gets
    #    exactly one rebuild (so the agent's latest patch is reflected),
    #    not N rebuilds within the same process.
    return CompileProfile(
        name="jit_ext",
        kernel_language_kind=kernel_language_kind,
        env_exports=(
            'export AITER_META_DIR="${GEAK_WORK_DIR}"',
            'export AITER_JIT_DIR="${GEAK_BUILD_ROOT}/jit"',
            'export AITER_REBUILD="${AITER_REBUILD:-1}"',
        ),
        compile_command=None,
        post_compile_exports=(
            'export PYTHONPATH="${GEAK_WORK_DIR}:${GEAK_REPO_ROOT}:${PYTHONPATH:-}"',
        ),
        tier0_source="heuristic:jit_ext",
    )


def _profile_cmake(*, kernel_language_kind: str) -> CompileProfile:
    return CompileProfile(
        name="cmake",
        kernel_language_kind=kernel_language_kind,
        compile_command='cmake --build build -- -j"$(nproc)" 2>&1 | tail -20',
        post_compile_exports=(
            'export PYTHONPATH="${GEAK_WORK_DIR}:${GEAK_REPO_ROOT}:${PYTHONPATH:-}"',
        ),
        tier0_source="heuristic:cmake",
    )


def _profile_make(*, kernel_language_kind: str) -> CompileProfile:
    return CompileProfile(
        name="make",
        kernel_language_kind=kernel_language_kind,
        compile_command='make -j"$(nproc)" 2>&1 | tail -20',
        post_compile_exports=(
            'export PYTHONPATH="${GEAK_WORK_DIR}:${GEAK_REPO_ROOT}:${PYTHONPATH:-}"',
        ),
        tier0_source="heuristic:make",
    )


def _profile_eval_only(
    compile_command: str,
    *,
    kernel_language_kind: str,
) -> CompileProfile:
    return CompileProfile(
        name="eval_only",
        kernel_language_kind=kernel_language_kind,
        compile_command=compile_command,
        post_compile_exports=(
            'export PYTHONPATH="${GEAK_WORK_DIR}:${GEAK_REPO_ROOT}:${PYTHONPATH:-}"',
        ),
        tier0_source="eval_command",
    )


def _profile_none(*, kernel_language_kind: str) -> CompileProfile:
    return CompileProfile(
        name="none",
        kernel_language_kind=kernel_language_kind,
        post_compile_exports=(
            'export PYTHONPATH="${GEAK_WORK_DIR}:${GEAK_REPO_ROOT}:${PYTHONPATH:-}"',
        ),
        tier0_source="none",
    )


def _heuristic_profile(
    *,
    kernel_path: Path,
    repo_root: Path,
    kernel_language_kind: str,
) -> CompileProfile:
    repo_name = repo_root.name.lower()
    repo_text = str(repo_root).lower()
    kernel_text = str(kernel_path).lower()

    if "aiter" in repo_name or "aiter" in repo_text or "/aiter/" in kernel_text:
        return _profile_jit_ext(kernel_language_kind=kernel_language_kind)

    if kernel_language_kind == "cpp" and _repo_has_packaging(repo_root):
        if "sglang" in repo_name or "vllm" in repo_name:
            return _profile_prefix_pip(kernel_language_kind=kernel_language_kind)
        if "csrc" in kernel_text or "kernels" in kernel_text:
            return _profile_jit_ext(kernel_language_kind=kernel_language_kind)
        return _profile_prefix_pip(kernel_language_kind=kernel_language_kind)

    if (repo_root / "CMakeLists.txt").is_file():
        return _profile_cmake(kernel_language_kind=kernel_language_kind)
    if (repo_root / "Makefile").is_file():
        return _profile_make(kernel_language_kind=kernel_language_kind)
    if _repo_has_packaging(repo_root):
        return _profile_prefix_pip(kernel_language_kind=kernel_language_kind)

    return _profile_none(kernel_language_kind=kernel_language_kind)


def resolve_compile_profile(
    *,
    kernel_path: Path | str,
    repo_root: Path | str,
    eval_command: str | None = None,
    discovery: dict[str, Any] | None = None,
    compile_command_override: str | None = None,
    compile_profile_override: str | None = None,
) -> CompileProfile:
    """Pick a worktree-safe compile profile for COMMANDMENT Setup."""
    kp = Path(kernel_path).resolve()
    rr = Path(repo_root).resolve()
    kernel_language_kind = infer_kernel_language_kind(kp)

    if compile_command_override:
        normalized = normalize_compile_for_worktree(compile_command_override, repo_root=rr)
        if normalized:
            return _profile_eval_only(normalized, kernel_language_kind=kernel_language_kind)

    tier0 = infer_compile_command_from_eval(eval_command if isinstance(eval_command, str) else None)
    if tier0:
        normalized = normalize_compile_for_worktree(tier0, repo_root=rr)
        if normalized:
            return _profile_eval_only(normalized, kernel_language_kind=kernel_language_kind)

    if compile_profile_override:
        name = compile_profile_override.strip().lower()
        factories = {
            "jit_ext": lambda: _profile_jit_ext(kernel_language_kind=kernel_language_kind),
            "prefix_pip": lambda: _profile_prefix_pip(kernel_language_kind=kernel_language_kind),
            "cmake": lambda: _profile_cmake(kernel_language_kind=kernel_language_kind),
            "make": lambda: _profile_make(kernel_language_kind=kernel_language_kind),
            "none": lambda: _profile_none(kernel_language_kind=kernel_language_kind),
        }
        factory = factories.get(name)
        if factory:
            return factory()
        logger.warning("resolve_compile_profile: unknown compile_profile_override=%r", compile_profile_override)

    _ = discovery  # reserved for future discovery-driven hints
    return _heuristic_profile(
        kernel_path=kp,
        repo_root=rr,
        kernel_language_kind=kernel_language_kind,
    )


def _flock_compile_line(compile_command: str) -> str:
    inner = compile_command.replace("\\", "\\\\").replace('"', '\\"')
    return (
        'flock -w 600 "${GEAK_BUILD_ROOT}/.compile.lock" '
        f'bash -lc "cd \\"${{GEAK_WORK_DIR}}\\" && {inner}"'
    )


def render_worktree_setup_block(
    profile: CompileProfile,
    *,
    include_run_sh: bool = False,
    run_sh_style: str = "python",
) -> str:
    """Render the ``## Setup`` bash body for COMMANDMENT consumers.

    Args:
        profile: deterministic compile profile.
        include_run_sh: when True, append a ``run.sh`` writer so the rest of
            the COMMANDMENT can use ``${GEAK_WORK_DIR}/run.sh ...``.
        run_sh_style:
            * ``"python"`` (default) → ``exec python3 "$@"`` — matches the
              legacy Path-B harness contract (``run.sh harness.py --flag``).
            * ``"bash"`` → ``exec bash -lc "$*"`` — needed by Path A where
              the section body is an arbitrary user-provided shell pipeline
              (``run.sh "make && python3 harness.py --correctness"``).
    """
    lines: list[str] = [
        'export GEAK_WORK_DIR="${GEAK_WORK_DIR:-${PWD}}"',
        'export GEAK_BUILD_ROOT="${GEAK_WORK_DIR}/.geak_build"',
        'mkdir -p "${GEAK_BUILD_ROOT}"',
        'export TORCH_EXTENSIONS_DIR="${GEAK_BUILD_ROOT}/torch_ext"',
        'export PIP_CACHE_DIR="${GEAK_BUILD_ROOT}/pip_cache"',
        'export XDG_CACHE_HOME="${GEAK_BUILD_ROOT}/xdg_cache"',
    ]
    lines.extend(profile.env_exports)
    if profile.compile_command:
        lines.append(_flock_compile_line(profile.compile_command))
    lines.extend(profile.post_compile_exports)
    if include_run_sh:
        if run_sh_style == "bash":
            exec_line = 'cd "%s" && exec bash -lc "$*"\\n'
        elif run_sh_style == "python":
            exec_line = 'cd "%s" && exec python3 "$@"\\n'
        else:
            raise ValueError(f"render_worktree_setup_block: unknown run_sh_style={run_sh_style!r}")
        lines.append(
            "printf '#!/bin/bash\\nexport PYTHONPATH=%s:%s:${PYTHONPATH}\\n"
            "export HIP_VISIBLE_DEVICES=%s\\n"
            f"{exec_line}' "
            '"${GEAK_WORK_DIR}" "${GEAK_REPO_ROOT}" "${GEAK_GPU_DEVICE}" '
            '"${GEAK_WORK_DIR}" '
            "> ${GEAK_WORK_DIR}/run.sh && chmod +x ${GEAK_WORK_DIR}/run.sh"
        )
    return "\n".join(lines)


def profile_to_contract_fields(profile: CompileProfile) -> dict[str, Any]:
    """JSON-serializable compile fields for ``evaluation_contract.json``."""
    return {
        "compile_profile": profile.name,
        "compile_command": profile.compile_command,
        "compile_env_exports": list(profile.env_exports),
        "compile_post_exports": list(profile.post_compile_exports),
        "kernel_language_kind": profile.kernel_language_kind,
        "compile_tier0_source": profile.tier0_source,
        "worktree_setup_block": render_worktree_setup_block(
            profile, include_run_sh=False, run_sh_style="python"
        ),
    }


def build_evaluation_contract_with_profile(ctx: Any) -> dict[str, Any]:
    """Extend :func:`build_evaluation_contract` with compile profile fields."""
    from minisweagent.run.preprocess.contract_normalize import build_evaluation_contract

    base = build_evaluation_contract(ctx)
    kernel_path = base.get("kernel_path") or getattr(ctx, "kernel_path", "")
    repo_root = base.get("repo_root") or getattr(ctx, "repo_root", "")
    if not kernel_path or not repo_root:
        return base

    profile = resolve_compile_profile(
        kernel_path=kernel_path,
        repo_root=repo_root,
        eval_command=base.get("eval_command"),
        discovery=getattr(ctx, "discovery", None) if isinstance(getattr(ctx, "discovery", None), dict) else None,
        compile_command_override=getattr(ctx, "compile_command_override", None),
        compile_profile_override=getattr(ctx, "compile_profile_override", None),
    )
    base.update(profile_to_contract_fields(profile))
    return base


def write_evaluation_contract(output_dir: Path, contract: dict[str, Any]) -> Path:
    out_path = Path(output_dir) / "evaluation_contract.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(contract, indent=2, default=str), encoding="utf-8")
    return out_path


def load_evaluation_contract(output_dir: Path | str) -> dict[str, Any] | None:
    path = Path(output_dir) / "evaluation_contract.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("load_evaluation_contract: unreadable %s: %s", path, exc)
        return None


def profile_from_contract(contract: dict[str, Any]) -> CompileProfile | None:
    if not contract:
        return None
    name = contract.get("compile_profile")
    if not name:
        return None
    return CompileProfile(
        name=str(name),
        kernel_language_kind=str(contract.get("kernel_language_kind") or "python"),
        env_exports=tuple(contract.get("compile_env_exports") or ()),
        compile_command=contract.get("compile_command"),
        post_compile_exports=tuple(contract.get("compile_post_exports") or ()),
        tier0_source=str(contract.get("compile_tier0_source") or "contract"),
    )


def resolve_compile_profile_for_output_dir(
    *,
    output_dir: Path | str,
    kernel_path: Path | str,
    repo_root: Path | str,
    eval_command: str | None = None,
) -> CompileProfile:
    contract = load_evaluation_contract(output_dir)
    loaded = profile_from_contract(contract) if contract else None
    if loaded is not None:
        return loaded
    return resolve_compile_profile(
        kernel_path=kernel_path,
        repo_root=repo_root,
        eval_command=eval_command,
    )


def is_commandment_section_executable(section_body: str | None) -> bool:
    """Return True when a COMMANDMENT section contains a non-comment shell command."""
    if not section_body:
        return False
    for raw_line in section_body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("# PATH_A_PARTIAL_COVERAGE"):
            continue
        return True
    return False


def validate_commandment_executable_sections(commandment_path: Path | str) -> list[str]:
    """Return human-readable errors when CORRECTNESS/BENCHMARK are non-executable."""
    from minisweagent.run.dispatch import _read_commandment_section

    errors: list[str] = []
    path = Path(commandment_path)
    correctness = _read_commandment_section(str(path), "CORRECTNESS")
    if not is_commandment_section_executable(correctness):
        errors.append(
            "CORRECTNESS section has no executable commands "
            "(PATH_A partial-coverage placeholders are not valid for optimization)"
        )
    # Either BENCHMARK or FULL_BENCHMARK must be runnable so the optimizer
    # has a perf signal. Path A frequently leaves both as PATH_A_PARTIAL_COVERAGE
    # placeholders, which silently degrades optimization rounds to no-op.
    benchmark = _read_commandment_section(str(path), "BENCHMARK")
    full_benchmark = _read_commandment_section(str(path), "FULL_BENCHMARK")
    if not is_commandment_section_executable(benchmark) and not is_commandment_section_executable(full_benchmark):
        errors.append(
            "BENCHMARK / FULL_BENCHMARK sections have no executable commands "
            "(optimizer cannot score improvements without a perf signal)"
        )
    setup = _read_commandment_section(str(path), "SETUP")
    if setup and "GEAK_BUILD_ROOT" not in setup and "GEAK_WORK_DIR" not in setup:
        errors.append("SETUP section missing GEAK worktree isolation (GEAK_WORK_DIR / GEAK_BUILD_ROOT)")
    return errors


__all__ = [
    "CompileProfile",
    "build_evaluation_contract_with_profile",
    "infer_kernel_language_kind",
    "is_commandment_section_executable",
    "load_evaluation_contract",
    "normalize_compile_for_worktree",
    "profile_from_contract",
    "profile_to_contract_fields",
    "render_worktree_setup_block",
    "resolve_compile_profile",
    "resolve_compile_profile_for_output_dir",
    "validate_commandment_executable_sections",
    "write_evaluation_contract",
]
