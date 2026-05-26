"""Generate and validate COMMANDMENT.md files for OpenEvolve.

A COMMANDMENT.md is the evaluation contract between the agent and OpenEvolve.
It has exactly five sections:
  ## SETUP          -- prepare the evaluation environment
  ## CORRECTNESS    -- verify the optimized kernel is correct
  ## PROFILE        -- deep hardware analysis (Metrix, 5 PROFILE_SHAPES)
  ## BENCHMARK      -- canonical wall-clock latency benchmark
  ## FULL_BENCHMARK -- legacy alias of the canonical benchmark

This module generates a valid COMMANDMENT.md deterministically from:
  - kernel_path: the kernel file to optimize
  - harness_path: the test harness (must support --correctness, --profile,
    --benchmark, and --full-benchmark)
  - repo_root: the repository root (for PYTHONPATH)
  - inner_kernel: whether the kernel is an inner kernel imported by a wrapper

Generation includes a built-in validation loop: after generating, the content
is validated using ``validate_commandment()``.  If validation fails, known
fixable issues are auto-corrected and re-validated, up to ``max_retries``
times.  The generator returns only fully-valid content.

Usage (Python):
    from minisweagent.run.preprocess.commandment import generate_commandment
    content = generate_commandment(
        kernel_path="/path/to/kernel.py",
        harness_path="/path/to/test_harness.py",
        repo_root="/path/to/repo",
    )

Usage (CLI):
    python -m minisweagent.tools.commandment \\
        --kernel-path /path/to/kernel.py \\
        --harness /path/to/test_harness.py \\
        --repo-root /path/to/repo \\
        --output COMMANDMENT.md
"""

from __future__ import annotations

# Import validate_commandment directly from the sibling module to avoid
# pulling in the full minisweagent.tools package (whose __init__.py imports
# heavy dependencies like typer via strategy_manager).
import re
import site
from pathlib import Path

from minisweagent.run.preprocess.validate_commandment import (
    format_validation_message,
    validate_commandment,
)

_MAX_FIX_RETRIES = 3

# Path to the package-overlay shell helper, shipped alongside this module.
_OVERLAY_SCRIPT_PATH = Path(__file__).parent / "scripts" / "_geak_pkg_overlay.sh"


def _detect_installed_package(
    kernel_path: str | Path,
    repo_root: str | Path | None = None,
) -> tuple[str, str, str] | None:
    """Detect if *kernel_path* lives inside an installed Python package.

    Returns ``(pkg_name, pkg_install_dir, rel_path_within_pkg)`` or *None*.

    *repo_root* is the root of the repository being optimized.  If the
    kernel lives **inside** *repo_root*, it is part of the repo itself
    (handled by the normal worktree mechanism) and is NOT treated as an
    installed package -- returns *None*.

    Detection strategy (applied only to kernels **outside** repo_root):

    1. Check whether the resolved path falls under any ``site-packages``
       directory known to the running interpreter.
    2. Walk upward from the kernel file looking for the topmost contiguous
       ``__init__.py``-bearing ancestor.  This identifies source-installed
       packages that live outside ``site-packages``
       (e.g. ``/sgl-workspace/aiter/aiter/ops/hip/foo.py``).
    """
    resolved = Path(kernel_path).resolve()

    # If kernel is inside the repo being optimized, the normal worktree
    # mechanism handles it -- no overlay needed.
    if repo_root is not None:
        repo_root_resolved = Path(repo_root).resolve()
        try:
            if resolved.is_relative_to(repo_root_resolved):
                return None
        except (TypeError, ValueError):
            pass

    # --- Method 1: site-packages ---
    sp_dirs: list[str] = []
    try:
        sp_dirs.extend(site.getsitepackages())
    except AttributeError:
        pass
    try:
        sp_dirs.append(site.getusersitepackages())
    except AttributeError:
        pass
    for sp in sp_dirs:
        sp_path = Path(sp)
        try:
            if resolved.is_relative_to(sp_path):
                rel = resolved.relative_to(sp_path)
                pkg_name = rel.parts[0]
                pkg_dir = str(sp_path / pkg_name)
                inner_rel = str(Path(*rel.parts[1:]))
                return (pkg_name, pkg_dir, inner_rel)
        except (TypeError, ValueError):
            continue

    # --- Method 2: walk up looking for the topmost __init__.py chain ---
    # e.g.  /workspace/ROCm_aiter/aiter/ops/hip/foo.py
    #   -> finds /workspace/ROCm_aiter/aiter/ as the package root
    #
    # Guard: only applies when the kernel is outside repo_root (checked
    # above).  If repo_root was not provided, we SKIP this heuristic
    # entirely to avoid false positives on repo-internal packages.
    if repo_root is None:
        return None

    parts = resolved.parts
    pkg_root: Path | None = None
    for i in range(len(parts) - 1, 0, -1):
        candidate = Path(*parts[:i])
        if (candidate / "__init__.py").exists():
            pkg_root = candidate
        else:
            # Stop at the first gap -- everything above is not a package.
            if pkg_root is not None:
                break

    if pkg_root is not None:
        pkg_name = pkg_root.name
        pkg_dir = str(pkg_root)
        try:
            inner_rel = str(resolved.relative_to(pkg_root))
        except ValueError:
            inner_rel = resolved.name
        return (pkg_name, pkg_dir, inner_rel)

    return None


def _jit_isolation_block() -> str:
    """Return shell commands that redirect JIT caches into the worktree.

    Injected into every COMMANDMENT SETUP section so that parallel
    slots never share a JIT cache directory, regardless of whether the
    package-overlay mechanism is active.
    """
    return (
        "# -- GEAK JIT cache isolation --\n"
        "export AITER_JIT_DIR=${GEAK_WORK_DIR}/.geak_jit_cache\n"
        "export TORCH_EXTENSIONS_DIR=${GEAK_WORK_DIR}/.geak_torch_ext\n"
        "export TRITON_CACHE_DIR=${GEAK_WORK_DIR}/.geak_triton_cache\n"
        "export PYTORCH_KERNEL_CACHE_PATH=${GEAK_WORK_DIR}/.geak_pt_kernel_cache\n"
        "mkdir -p ${GEAK_WORK_DIR}/.geak_jit_cache ${GEAK_WORK_DIR}/.geak_torch_ext "
        "${GEAK_WORK_DIR}/.geak_triton_cache ${GEAK_WORK_DIR}/.geak_pt_kernel_cache"
    )


def generate_commandment(
    kernel_path: str | Path,
    harness_path: str | Path,
    repo_root: str | Path | None = None,
    *,
    inner_kernel: bool = False,
    inner_kernel_relpath: str | None = None,
    warmup_runs: int = 2,
    profile_replays: int = 5,
    kernel_language: str = "python",
    installed_pkg_name: str | None = None,
    installed_pkg_dir: str | None = None,
    overlay_replace_files: list[str] | None = None,
) -> str:
    """Generate a valid COMMANDMENT.md and return its content.

    Args:
        kernel_path: Absolute path to the kernel file being optimized.
        harness_path: Absolute path to the test harness script.  Must accept
            ``--correctness``, ``--profile``, ``--benchmark``, and
            ``--full-benchmark`` flags.
        repo_root: Repository root for PYTHONPATH.  If *None*, uses the
            parent of *kernel_path*.
        inner_kernel: If *True*, the kernel is an inner file imported by a
            wrapper.  The SETUP section will create package directory
            structure inside ``${GEAK_WORK_DIR}`` and shadow the original.
        inner_kernel_relpath: Relative path from *repo_root* to the inner
            kernel file (e.g. ``aiter/ops/triton/_triton_kernels/rope/rope.py``).
            Required when *inner_kernel* is True.
        warmup_runs: Number of warm-up invocations before profiling.  Kept
            in sync with profiler-mcp's default so that agent-side and
            preprocessor-side profiling see identical warm-up conditions.
        profile_replays: Number of replay passes for ``kernel-profile``.
        kernel_language: ``"python"``, ``"cpp"``, ``"hip"``, or ``"asm"``.  When
            ``"cpp"`` or ``"hip"``, SETUP includes a build step and JIT cache isolation.
        installed_pkg_name: Package name (e.g. ``"aiter"``) when the kernel
            lives inside an installed Python package.  Activates the
            symlink-based overlay mechanism.
        installed_pkg_dir: Absolute path to the installed package directory
            (e.g. ``"/opt/venv/lib/python3.12/site-packages/aiter"``).
            Required when *installed_pkg_name* is set.
        overlay_replace_files: Relative paths (within the package) of files
            the agent will modify (e.g. ``["ops/hip/custom_all_reduce.py"]``).
            These files are copied from ``${GEAK_WORK_DIR}`` into the
            overlay, replacing the symlinks to the original.

    Returns:
        The content of a valid COMMANDMENT.md as a string.

    Raises:
        ValueError: If validation still fails after auto-fix retries.
    """
    kernel_path = Path(kernel_path).resolve()
    harness_path = Path(harness_path).resolve()

    if repo_root is not None:
        repo_root = Path(repo_root).resolve()
    else:
        repo_root = kernel_path.parent

    if inner_kernel and not inner_kernel_relpath:
        try:
            inner_kernel_relpath = str(kernel_path.relative_to(repo_root))
        except ValueError:
            inner_kernel_relpath = kernel_path.name

    if installed_pkg_name and installed_pkg_dir:
        content = _generate_overlay_kernel(
            kernel_path=kernel_path,
            harness_path=harness_path,
            repo_root=repo_root,
            pkg_name=installed_pkg_name,
            pkg_dir=installed_pkg_dir,
            replace_files=overlay_replace_files or [],
            warmup_runs=warmup_runs,
            profile_replays=profile_replays,
        )
    elif inner_kernel:
        content = _generate_inner_kernel(
            kernel_path=kernel_path,
            harness_path=harness_path,
            repo_root=repo_root,
            inner_kernel_relpath=inner_kernel_relpath,
            warmup_runs=warmup_runs,
            profile_replays=profile_replays,
        )
    else:
        content = _generate_simple(
            kernel_path=kernel_path,
            harness_path=harness_path,
            repo_root=repo_root,
            warmup_runs=warmup_runs,
            profile_replays=profile_replays,
            kernel_language=kernel_language,
        )

    return _validate_and_fix(content, harness_path=str(harness_path))


def _warmup_block(command: str, warmup_runs: int) -> str:
    """Build the warmup section for the PROFILE block.

    Returns a single command for 1 run, or a bash for-loop for multiple runs
    (avoids emitting duplicate identical lines).
    """
    if warmup_runs <= 0:
        return ""
    if warmup_runs == 1:
        return command
    return f"for _i in $(seq 1 {warmup_runs}); do {command}; done"


def _detect_build_command(repo_root: Path) -> str:
    """Return the appropriate build command for a C++ repo."""
    if (repo_root / "setup.py").exists() or (repo_root / "pyproject.toml").exists():
        return "cd ${GEAK_WORK_DIR} && pip install -e . --no-deps --no-build-isolation 2>&1 | tail -5"
    if (repo_root / "CMakeLists.txt").exists():
        return "cd ${GEAK_WORK_DIR} && cmake --build build/ 2>&1 | tail -5"
    if (repo_root / "Makefile").exists():
        return "cd ${GEAK_WORK_DIR} && make 2>&1 | tail -5"
    return "cd ${GEAK_WORK_DIR} && pip install -e . --no-deps --no-build-isolation 2>&1 | tail -5"


def _generate_simple(
    kernel_path: Path,
    harness_path: Path,
    repo_root: Path,
    warmup_runs: int,
    profile_replays: int,
    kernel_language: str = "python",
) -> str:
    """Generate COMMANDMENT for a simple (non-inner) kernel.

    The harness path is hardcoded at generation time so agents cannot
    accidentally override it.  Dynamic paths use environment variables:

      * ``GEAK_WORK_DIR``  -- the agent's working copy / worktree root
      * ``GEAK_REPO_ROOT`` -- the original repository root
      * ``GEAK_GPU_DEVICE`` -- GPU device ID
    """
    harness_abs = str(harness_path.resolve())
    warmup_block = _warmup_block(
        f"${{GEAK_WORK_DIR}}/run.sh {harness_abs} --profile > /dev/null 2>&1 || true",
        warmup_runs,
    )

    jit_block = _jit_isolation_block()

    if kernel_language in ("cpp", "hip"):
        build_cmd = _detect_build_command(repo_root)
        setup_section = (
            build_cmd + "\n"
            + jit_block + "\n"
            "printf '#!/bin/bash\\nexport PYTHONPATH=%s/_geak_overlay:%s:%s:${PYTHONPATH}\\n"
            "export HIP_VISIBLE_DEVICES=%s\\n"
            "export AITER_JIT_DIR=%s/.geak_jit_cache\\n"
            "export TORCH_EXTENSIONS_DIR=%s/.geak_torch_ext\\n"
            "export TRITON_CACHE_DIR=%s/.geak_triton_cache\\n"
            "export PYTORCH_KERNEL_CACHE_PATH=%s/.geak_pt_kernel_cache\\n"
            'cd "%s" && exec python3 "$@"\\n\' '
            '"${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_REPO_ROOT}" "${GEAK_GPU_DEVICE}" '
            '"${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" '
            "> ${GEAK_WORK_DIR}/run.sh && chmod +x ${GEAK_WORK_DIR}/run.sh"
        )
    else:
        setup_section = (
            jit_block + "\n"
            "printf '#!/bin/bash\\nexport PYTHONPATH=%s/_geak_overlay:%s:%s:${PYTHONPATH}\\n"
            "export HIP_VISIBLE_DEVICES=%s\\n"
            "export AITER_JIT_DIR=%s/.geak_jit_cache\\n"
            "export TORCH_EXTENSIONS_DIR=%s/.geak_torch_ext\\n"
            "export TRITON_CACHE_DIR=%s/.geak_triton_cache\\n"
            "export PYTORCH_KERNEL_CACHE_PATH=%s/.geak_pt_kernel_cache\\n"
            'cd "%s" && exec python3 "$@"\\n\' '
            '"${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_REPO_ROOT}" "${GEAK_GPU_DEVICE}" '
            '"${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" '
            "> ${GEAK_WORK_DIR}/run.sh && chmod +x ${GEAK_WORK_DIR}/run.sh"
        )

    return f"""\
## SETUP
{setup_section}

## CORRECTNESS
${{GEAK_WORK_DIR}}/run.sh {harness_abs} --correctness

## PROFILE
{warmup_block}
kernel-profile "${{GEAK_WORK_DIR}}/run.sh {harness_abs} --profile" --gpu-devices ${{GEAK_GPU_DEVICE}} --replays {profile_replays} --json -o ${{GEAK_WORK_DIR}}/profile.json

## BENCHMARK
${{GEAK_WORK_DIR}}/run.sh {harness_abs} --full-benchmark ${{GEAK_BENCHMARK_EXTRA_ARGS:-}}

## FULL_BENCHMARK
${{GEAK_WORK_DIR}}/run.sh {harness_abs} --full-benchmark ${{GEAK_BENCHMARK_EXTRA_ARGS:-}}
"""


def _generate_overlay_kernel(
    kernel_path: Path,
    harness_path: Path,
    repo_root: Path,
    pkg_name: str,
    pkg_dir: str,
    replace_files: list[str],
    warmup_runs: int,
    profile_replays: int,
) -> str:
    """Generate COMMANDMENT for a kernel inside an installed Python package.

    Uses the symlink-based overlay mechanism: the SETUP section sources
    ``_geak_pkg_overlay.sh`` and calls ``_geak_overlay_pkg`` to create a
    symlink mirror of the installed package inside ``${GEAK_WORK_DIR}``,
    then replaces the specific files being optimized with real copies.

    Each worktree/eval slot gets its own overlay, so parallel agents
    never conflict and the original installation is never modified.
    """
    harness_abs = str(harness_path.resolve())
    overlay_script = str(_OVERLAY_SCRIPT_PATH.resolve())
    replace_args = " ".join(f'"{f}"' for f in replace_files) if replace_files else ""

    warmup_block = _warmup_block(
        f"${{GEAK_WORK_DIR}}/run.sh {harness_abs} --profile > /dev/null 2>&1 || true",
        warmup_runs,
    )

    jit_block = _jit_isolation_block()

    setup_lines = [
        f'source "{overlay_script}"',
        f'_geak_overlay_pkg "{pkg_name}" "{pkg_dir}" {replace_args}',
        "_geak_isolate_jit_cache",
        jit_block,
        (
            "printf '#!/bin/bash\\nexport PYTHONPATH=%s/_geak_overlay:%s:%s:${PYTHONPATH}\\n"
            "export HIP_VISIBLE_DEVICES=%s\\n"
            "export AITER_JIT_DIR=%s/.geak_jit_cache\\n"
            "export TORCH_EXTENSIONS_DIR=%s/.geak_torch_ext\\n"
            "export TRITON_CACHE_DIR=%s/.geak_triton_cache\\n"
            "export PYTORCH_KERNEL_CACHE_PATH=%s/.geak_pt_kernel_cache\\n"
            'cd "%s" && exec python3 "$@"\\n\' '
            '"${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_REPO_ROOT}" "${GEAK_GPU_DEVICE}" '
            '"${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" "${GEAK_WORK_DIR}" '
            "> ${GEAK_WORK_DIR}/run.sh && chmod +x ${GEAK_WORK_DIR}/run.sh"
        ),
    ]

    setup_block = "\n".join(setup_lines)

    return f"""\
## SETUP
{setup_block}

## CORRECTNESS
${{GEAK_WORK_DIR}}/run.sh {harness_abs} --correctness

## PROFILE
{warmup_block}
kernel-profile "${{GEAK_WORK_DIR}}/run.sh {harness_abs} --profile" --gpu-devices ${{GEAK_GPU_DEVICE}} --replays {profile_replays} --json -o ${{GEAK_WORK_DIR}}/profile.json

## BENCHMARK
${{GEAK_WORK_DIR}}/run.sh {harness_abs} --full-benchmark ${{GEAK_BENCHMARK_EXTRA_ARGS:-}}

## FULL_BENCHMARK
${{GEAK_WORK_DIR}}/run.sh {harness_abs} --full-benchmark ${{GEAK_BENCHMARK_EXTRA_ARGS:-}}
"""


def _generate_inner_kernel(
    kernel_path: Path,
    harness_path: Path,
    repo_root: Path,
    inner_kernel_relpath: str,
    warmup_runs: int,
    profile_replays: int,
) -> str:
    """Generate COMMANDMENT for an inner kernel (imported by a wrapper).

    The SETUP section creates the package directory structure inside
    ``${GEAK_WORK_DIR}`` so the mutated candidate shadows the original.
    """
    rel_path = Path(inner_kernel_relpath)
    rel_dir = rel_path.parent
    basename = rel_path.name

    # Build mkdir for the package directory
    mkdir_path = f"${{GEAK_WORK_DIR}}/{rel_dir}"

    # Build touch commands for __init__.py at each package level
    init_paths = []
    current = rel_dir
    while str(current) not in (".", ""):
        init_paths.append(f"${{GEAK_WORK_DIR}}/{current}/__init__.py")
        current = current.parent
    init_touch = " ".join(init_paths) if init_paths else ""

    # Copy candidate to the correct import path
    copy_cmd = f"cp ${{GEAK_WORK_DIR}}/{kernel_path.name} ${{GEAK_WORK_DIR}}/{rel_dir}/{basename}"

    warmup_block = _warmup_block(
        "${GEAK_WORK_DIR}/run_harness.sh --profile > /dev/null 2>&1 || true",  # harness path is baked into run_harness.sh
        warmup_runs,
    )

    setup_lines = [
        f"mkdir -p {mkdir_path}",
        copy_cmd,
    ]
    if init_touch:
        setup_lines.append(f"touch {init_touch}")

    harness_abs = str(harness_path.resolve())
    setup_lines.append(
        f"printf '#!/bin/bash\\nexport PYTHONPATH=%s:%s:${{PYTHONPATH}}\\n"
        f'export HIP_VISIBLE_DEVICES=%s\\ncd "%s" && exec python3 {harness_abs} "$@"\\n\' '
        '"${GEAK_WORK_DIR}" "${GEAK_REPO_ROOT}" "${GEAK_GPU_DEVICE}" "${GEAK_WORK_DIR}" > ${GEAK_WORK_DIR}/run_harness.sh '
        "&& chmod +x ${GEAK_WORK_DIR}/run_harness.sh"
    )

    setup_block = "\n".join(setup_lines)

    return f"""\
## SETUP
{setup_block}

## CORRECTNESS
${{GEAK_WORK_DIR}}/run_harness.sh --correctness

## PROFILE
{warmup_block}
kernel-profile "${{GEAK_WORK_DIR}}/run_harness.sh --profile" --gpu-devices ${{GEAK_GPU_DEVICE}} --replays {profile_replays} --json -o ${{GEAK_WORK_DIR}}/profile.json

## BENCHMARK
${{GEAK_WORK_DIR}}/run_harness.sh --full-benchmark ${{GEAK_BENCHMARK_EXTRA_ARGS:-}}

## FULL_BENCHMARK
${{GEAK_WORK_DIR}}/run_harness.sh --full-benchmark ${{GEAK_BENCHMARK_EXTRA_ARGS:-}}
"""


def _validate_and_fix(content: str, *, harness_path: str | None = None) -> str:
    """Validate content and attempt to auto-fix known issues.

    Raises ValueError if the content cannot be made valid after retries.
    """
    for attempt in range(_MAX_FIX_RETRIES + 1):
        result = validate_commandment(content, harness_path=harness_path)
        if result["valid"]:
            return content

        if attempt == _MAX_FIX_RETRIES:
            break

        content = _auto_fix(content, result["errors"])

    msg = format_validation_message(validate_commandment(content, harness_path=harness_path))
    raise ValueError(f"COMMANDMENT.md generation failed validation after {_MAX_FIX_RETRIES} retries:\n{msg}")


def _auto_fix(content: str, errors: list[str]) -> str:
    """Attempt to fix known validation errors in-place."""
    for error in errors:
        # Fix: unknown section headers -> remove them
        m = re.search(r"Unknown section\(s\): (.*?)\.", error)
        if m:
            unknown_names = re.findall(r"## (\w+)", m.group(1))
            for name in unknown_names:
                content = re.sub(rf"^## {re.escape(name)}\b.*$", "", content, flags=re.MULTILINE)

        # Fix: shell built-in as command prefix -> wrap in bash -c
        # Match both single and double quotes (repr() may use either)
        m = re.search(r"Command starts with shell built-in ['\"](\w+)['\"].*?['\"](.+?)['\"]", error)
        if m:
            original_cmd = m.group(2)
            fixed_cmd = f'bash -c "{original_cmd}"'
            content = content.replace(original_cmd, fixed_cmd)

        # Fix: inline env var prefix -> wrap in bash -c
        # Match both single and double quotes (repr() may use either)
        m = re.search(r"Command uses inline env var prefix ['\"](\w+=\S+)['\"].*?['\"](.+?)['\"]", error)
        if m:
            original_cmd = m.group(2)
            fixed_cmd = f'bash -c "{original_cmd}"'
            content = content.replace(original_cmd, fixed_cmd)

    return content


def generate_commandment_from_commands(
    kernel_path: str | Path,
    compile_command: str | list[str] | None = None,
    correctness_command: str | list[str] | None = None,
    performance_command: str | list[str] | None = None,
    repo_root: str | Path | None = None,
    *,
    warmup_runs: int = 2,
    profile_replays: int = 5,
    installed_pkg_name: str | None = None,
    installed_pkg_dir: str | None = None,
    overlay_replace_files: list[str] | None = None,
) -> str:
    """Generate a valid COMMANDMENT.md from explicit compile/correctness/performance commands.

    This is the HIP/C++ equivalent of generate_commandment() which takes a harness.
    Instead of a harness with --correctness/--profile/--benchmark modes, this function
    builds COMMANDMENT sections from separate shell commands.

    Args:
        kernel_path: Path to the kernel file being optimized.
        compile_command: Command(s) to compile the kernel (e.g. "make" or ["make clean", "make"]).
        correctness_command: Command(s) to validate correctness.
        performance_command: Command(s) to benchmark performance.
        repo_root: Repository root for PYTHONPATH.
        warmup_runs: Number of warm-up invocations before profiling.
        profile_replays: Number of replay passes for kernel-profile.

    Returns:
        The content of a valid COMMANDMENT.md as a string.
    """
    kernel_path = Path(kernel_path).resolve()
    if repo_root is not None:
        repo_root = Path(repo_root).resolve()
    else:
        repo_root = kernel_path.parent

    def _join_cmds(cmds):
        if cmds is None:
            return ""
        if isinstance(cmds, str):
            return cmds.strip()
        return " && ".join(c.strip() for c in cmds if c.strip())

    compile_cmd = _join_cmds(compile_command)
    correctness_cmd = _join_cmds(correctness_command)
    performance_cmd = _join_cmds(performance_command)

    # SETUP: compile step (cd to workdir first)
    setup_parts = []
    # Overlay for installed-package kernels
    if installed_pkg_name and installed_pkg_dir:
        replace_args = " ".join(f'"{f}"' for f in (overlay_replace_files or []))
        setup_parts.append(f'source "{_OVERLAY_SCRIPT_PATH}"')
        setup_parts.append(
            f'_geak_overlay_pkg "{installed_pkg_name}" "{installed_pkg_dir}" {replace_args}'
        )
        setup_parts.append("_geak_isolate_jit_cache")
        pp_prefix = "${GEAK_WORK_DIR}/_geak_overlay:"
    else:
        pp_prefix = ""
    setup_parts.append(
        f"printf '#!/bin/bash\\nexport PYTHONPATH={pp_prefix}%s:%s:${{PYTHONPATH}}\\n"
        "export HIP_VISIBLE_DEVICES=%s\\n"
        'exec "$@"\\n\' '
        '"${GEAK_WORK_DIR}" "${GEAK_REPO_ROOT}" "${GEAK_GPU_DEVICE}" '
        "> ${GEAK_WORK_DIR}/run.sh && chmod +x ${GEAK_WORK_DIR}/run.sh"
    )
    # JIT cache isolation (even without overlay)
    if not (installed_pkg_name and installed_pkg_dir):
        setup_parts.append(_jit_isolation_block())
    if compile_cmd:
        setup_parts.append(f"cd ${{GEAK_WORK_DIR}} && {compile_cmd}")
    setup_section = "\n".join(setup_parts)

    # CORRECTNESS
    if correctness_cmd:
        correctness_section = f"cd ${{GEAK_WORK_DIR}} && {correctness_cmd}"
    else:
        correctness_section = "echo 'No correctness command specified'"

    # PROFILE: use correctness command for profiling if no separate profile command
    profile_target = correctness_cmd or performance_cmd or "echo 'no profile target'"
    warmup_block = _warmup_block(
        f"cd ${{GEAK_WORK_DIR}} && {profile_target} > /dev/null 2>&1 || true",
        warmup_runs,
    )
    profile_section = (
        f"{warmup_block}\n"
        f'kernel-profile "cd ${{GEAK_WORK_DIR}} && {profile_target}" '
        f"--gpu-devices ${{GEAK_GPU_DEVICE}} --replays {profile_replays} "
        f"--json -o ${{GEAK_WORK_DIR}}/profile.json"
    )

    # BENCHMARK and FULL_BENCHMARK
    if performance_cmd:
        benchmark_section = f"cd ${{GEAK_WORK_DIR}} && {performance_cmd}"
    else:
        benchmark_section = correctness_section  # fallback to correctness

    content = f"""\
## SETUP
{setup_section}

## CORRECTNESS
{correctness_section}

## PROFILE
{profile_section}

## BENCHMARK
{benchmark_section}

## FULL_BENCHMARK
{benchmark_section}
"""

    return _validate_and_fix(content, harness_path=None)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _extract_harness_from_command(command: str) -> str | None:
    """Extract the .py script path from a test command like 'python /path/to/test.py -v'."""
    import shlex

    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    for token in tokens:
        if token.endswith(".py"):
            return token
    return None


def main():
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(
        description="Generate a valid COMMANDMENT.md for OpenEvolve",
    )
    parser.add_argument("--kernel-path", default=None, help="Path to the kernel file")
    parser.add_argument("--harness", default=None, help="Path to the test harness script")
    parser.add_argument("--repo-root", default=None, help="Repository root for PYTHONPATH (default: kernel parent dir)")
    parser.add_argument(
        "--from-discovery",
        default=None,
        metavar="FILE",
        help="Read discovery.json and extract kernel-path, harness, and repo-root",
    )
    parser.add_argument("--inner-kernel", action="store_true", help="Kernel is an inner file imported by a wrapper")
    parser.add_argument("--inner-kernel-relpath", default=None, help="Relative path from repo-root to inner kernel")
    parser.add_argument("--warmup-runs", type=int, default=2, help="Warm-up runs before profiling (default: 2)")
    parser.add_argument("--profile-replays", type=int, default=5, help="Profiling replay count (default: 5)")
    parser.add_argument("-o", "--output", default=None, help="Output file path (default: stdout)")

    args = parser.parse_args()

    # Populate from discovery JSON if provided (explicit flags override)
    if args.from_discovery:
        disc = json.loads(Path(args.from_discovery).read_text())
        if not args.kernel_path:
            args.kernel_path = (disc.get("kernel") or {}).get("file")
        if not args.repo_root:
            args.repo_root = disc.get("workspace")
        if not args.harness:
            focused = disc.get("focused_test") or {}
            args.harness = focused.get("focused_test_file")
            if not args.harness:
                tests = disc.get("tests") or []
                if tests:
                    args.harness = _extract_harness_from_command(tests[0].get("command", ""))

    if not args.kernel_path:
        parser.error("--kernel-path is required (or provide --from-discovery)")
    if not args.harness:
        parser.error("--harness is required (or provide --from-discovery)")

    try:
        content = generate_commandment(
            kernel_path=args.kernel_path,
            harness_path=args.harness,
            repo_root=args.repo_root,
            inner_kernel=args.inner_kernel,
            inner_kernel_relpath=args.inner_kernel_relpath,
            warmup_runs=args.warmup_runs,
            profile_replays=args.profile_replays,
        )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(content)
        print(f"Wrote {out_path}", file=sys.stderr)

        # Print validation summary to stderr
        result = validate_commandment(content)
        print(format_validation_message(result), file=sys.stderr)
    else:
        print(content)


if __name__ == "__main__":
    main()
