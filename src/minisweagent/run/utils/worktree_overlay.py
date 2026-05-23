"""Generic worktree overlay: make agent edits actually take effect at test time.

Problem
-------
GEAK copies the repo into a per-task worktree and runs the agent there, but
``import <framework>`` in test subprocesses resolves via ``sys.path``, which
typically picks the *installed* copy (e.g. ``site-packages`` / ``pip install -e
/sgl-workspace/aiter``) instead of the worktree. Result: the agent's edits to
``<worktree>/aiter/foo.py`` are invisible to the test.

Solution (framework-agnostic, no YAML required)
-----------------------------------------------
For every worktree we auto-detect top-level Python packages and emit three
layers of overrides:

    L1 (universal):  ``PYTHONPATH`` prepended with the worktree's package
                     parent dir(s), so ``.py`` edits shadow the installed copy.

    L2 (universal):  Symlink prebuilt binary artifacts (``.so`` / ``.pyd`` /
                     ``.dylib``) from the installed location into the matching
                     worktree paths, so Python-only edits don't force a full
                     C++/CUDA rebuild.

    L3 (per-framework, auto): if the package matches a known framework
                     (aiter / vllm / sglang), point its JIT / compile cache
                     env var at a worktree-local directory so build outputs
                     and locks are isolated.

Discovery is structural — we scan ``pyproject.toml`` / ``setup.py`` and look
for ``<name>/__init__.py`` under the worktree (root and one level deep, e.g.
sglang's ``python/sglang/`` layout). No YAML knobs; if a new framework is
later added, just one entry in ``FRAMEWORK_CACHE_ENV`` enables L3 for it.

Returned env vars are meant to be merged into the test subprocess env via the
existing ``SaveAndTestContext.env_vars`` pipeline (see
``save_and_test._build_test_env``).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Directories never to scan for packages or .so files. Keep this conservative;
# anything that looks like a build artifact, third-party vendor tree, or test
# fixture should be in here.
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".github",
        ".tox",
        ".venv",
        "venv",
        ".pytest_cache",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "third_party",
        "3rdparty",
        "vendor",
        "tests",
        "test",
        "docs",
        "examples",
        "scripts",
        "benchmarks",
        # GEAK runtime / artifact dirs
        "optimization_logs",
        "worktrees",
        "results",
        ".geak_resolved",
        ".aiter_jit",
        ".vllm_compile_cache",
        ".sglang_cache",
        ".jit_cache",
    }
)

_BINARY_GLOBS: tuple[str, ...] = ("*.so", "*.pyd", "*.dylib")

# When a top-level package matches one of these names, also export a
# framework-specific cache-dir env var so its build/JIT output lands inside
# the worktree instead of polluting the shared install. Adding a new
# framework is a one-line entry here.
FRAMEWORK_CACHE_ENV: dict[str, tuple[str, str]] = {
    # package_name -> (env_var, worktree_subdir)
    "aiter": ("AITER_JIT_DIR", ".aiter_jit"),
    "vllm": ("VLLM_TORCH_COMPILE_CACHE_DIR", ".vllm_compile_cache"),
    "sglang": ("SGLANG_CACHE_DIR", ".sglang_cache"),
}


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _is_skip_dir(d: Path) -> bool:
    return d.name in _SKIP_DIR_NAMES or d.name.startswith(".")


def _read_pyproject_name(pp: Path) -> str | None:
    """Return [project].name or [tool.poetry].name from a pyproject.toml."""
    try:
        if sys.version_info >= (3, 11):
            import tomllib  # type: ignore[import-not-found]

            data = tomllib.loads(pp.read_text(encoding="utf-8"))
        else:  # pragma: no cover - py<3.11 fallback
            import tomli as tomllib  # type: ignore[import-not-found]

            data = tomllib.loads(pp.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug("worktree_overlay: failed to parse %s: %s", pp, exc)
        return None
    name = (data.get("project") or {}).get("name")
    if not name:
        name = ((data.get("tool") or {}).get("poetry") or {}).get("name")
    return name if isinstance(name, str) and name else None


_SETUP_NAME_RE = re.compile(r"""name\s*=\s*['"]([A-Za-z0-9_\-.]+)['"]""")


def _read_setup_py_name(setup: Path) -> str | None:
    """Return ``name=...`` kwarg from a setup.py via cheap regex."""
    try:
        text = setup.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        logger.debug("worktree_overlay: failed to read %s: %s", setup, exc)
        return None
    m = _SETUP_NAME_RE.search(text)
    return m.group(1) if m else None


def _normalize_pkg(name: str) -> str:
    """Normalize a distribution name to its likely import name token."""
    return name.split(".")[0].replace("-", "_").lower()


def _iter_config_files(worktree: Path) -> list[Path]:
    """Find pyproject.toml / setup.py at worktree root and one level deep."""
    candidates: list[Path] = []
    for pattern in ("pyproject.toml", "setup.py"):
        # Root level
        root_match = worktree / pattern
        if root_match.is_file():
            candidates.append(root_match)
        # One level deep (handles sglang's python/pyproject.toml layout)
        for sub in worktree.iterdir():
            if sub.is_dir() and not _is_skip_dir(sub):
                nested = sub / pattern
                if nested.is_file():
                    candidates.append(nested)
    return candidates


def discover_packages(worktree: Path) -> list[tuple[str, Path]]:
    """Auto-detect top-level Python packages inside *worktree*.

    Returns a list of ``(import_name, sys_path_root)`` pairs where
    ``sys_path_root`` is the directory you would prepend to ``PYTHONPATH``
    to make ``import import_name`` resolve into the worktree.

    Detection strategy (cheap, deterministic, no Python execution):
        1. Walk ``pyproject.toml`` / ``setup.py`` (root + one level deep) and
           read the declared distribution name. Look for
           ``<config.parent>/<name>/__init__.py``; if present, that's a hit.
        2. If nothing was found, fall back to scanning the worktree root for
           any dir containing ``__init__.py`` — covers ad-hoc repos that
           ship a package without setup metadata.
    """
    if not worktree.is_dir():
        return []

    found: dict[str, Path] = {}  # import_name -> sys.path root

    for cfg in _iter_config_files(worktree):
        raw_name = (
            _read_pyproject_name(cfg) if cfg.name == "pyproject.toml" else _read_setup_py_name(cfg)
        )
        if not raw_name:
            continue
        pkg = _normalize_pkg(raw_name)
        if pkg in found:
            continue

        # Direct hit: <cfg.parent>/<pkg>/__init__.py
        direct = cfg.parent / pkg
        if (direct / "__init__.py").is_file():
            found[pkg] = cfg.parent
            continue

        # Case-insensitive match in the same dir
        for sub in cfg.parent.iterdir():
            if not sub.is_dir() or _is_skip_dir(sub):
                continue
            if sub.name.lower() == pkg and (sub / "__init__.py").is_file():
                found[sub.name] = cfg.parent
                break

    if not found:
        for d in worktree.iterdir():
            if d.is_dir() and not _is_skip_dir(d) and (d / "__init__.py").is_file():
                found[d.name] = worktree

    return sorted(found.items())


# ---------------------------------------------------------------------------
# Installed-location lookup + .so bridging
# ---------------------------------------------------------------------------


def _installed_location(package: str, python_bin: str) -> Path | None:
    """Ask ``python_bin`` where ``package`` currently resolves to.

    Returns the package's filesystem dir (``__path__[0]``) or None if the
    package isn't importable from that interpreter.
    """
    try:
        out = subprocess.check_output(
            [
                python_bin,
                "-c",
                (
                    "import importlib, sys;"
                    f"m=importlib.import_module({package!r});"
                    "p=getattr(m,'__path__',None);"
                    "print(list(p)[0] if p else '')"
                ),
            ],
            text=True,
            timeout=15,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception as exc:
        logger.debug("worktree_overlay: installed-location probe for %s failed: %s", package, exc)
        return None
    if not out:
        return None
    p = Path(out)
    return p if p.is_dir() else None


def bridge_binaries(installed: Path, worktree_pkg: Path) -> int:
    """Symlink prebuilt binaries from *installed* into *worktree_pkg*.

    Walks ``installed`` for ``.so``/``.pyd``/``.dylib`` and creates a symlink
    at the matching relative path inside ``worktree_pkg``. Existing files in
    the worktree (real files OR prior symlinks) are left untouched, so a
    rebuild that lands a real artifact in the worktree wins over the global
    one. Returns the number of new symlinks created.

    No-op when the two paths resolve to the same directory (e.g. when the
    framework is editable-installed from the same repo).
    """
    if not installed.is_dir() or not worktree_pkg.is_dir():
        return 0
    try:
        if installed.resolve() == worktree_pkg.resolve():
            return 0
    except OSError:
        return 0

    n = 0
    for pat in _BINARY_GLOBS:
        for src in installed.rglob(pat):
            try:
                rel = src.relative_to(installed)
            except ValueError:
                continue
            # Skip artifacts inside dirs we don't want to mirror
            if any(part in _SKIP_DIR_NAMES for part in rel.parts):
                continue
            dst = worktree_pkg / rel
            if dst.exists() or dst.is_symlink():
                continue
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src.resolve())
                n += 1
            except OSError as exc:
                logger.debug("worktree_overlay: symlink %s -> %s failed: %s", dst, src, exc)
    return n


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_overlay_env(
    repo_path: Path,  # noqa: ARG001 -- kept for API symmetry; reserved for future per-repo hooks
    worktree: Path,
    *,
    python_bin: str | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Generate env vars that make *worktree* shadow the installed framework.

    The returned mapping is intended to be merged into the test/profile
    subprocess env. The current implementation has no return-value side
    effects on the parent process; only the local symlinking inside
    *worktree* and the env mapping itself.

    Universal output (always set when discovery finds at least one package):
        PYTHONPATH = <worktree pkg root(s)> : <existing PYTHONPATH>

    Per-framework output (when a known package is detected):
        AITER_JIT_DIR / VLLM_TORCH_COMPILE_CACHE_DIR / SGLANG_CACHE_DIR
        pointing at ``<worktree>/.<framework>_cache``.

    Failures in discovery / probing degrade gracefully to ``{}``; the caller
    can treat absence of overlay env as a no-op (preserves old behavior).
    """
    python_bin = python_bin or sys.executable
    base_env_map = base_env if base_env is not None else os.environ

    try:
        packages = discover_packages(worktree)
    except Exception as exc:
        logger.warning("worktree_overlay: discovery failed for %s: %s", worktree, exc)
        return {}

    if not packages:
        logger.debug("worktree_overlay: no packages discovered in %s", worktree)
        return {}

    # L1: PYTHONPATH prepended with each unique sys.path root
    sys_path_roots: list[str] = []
    seen_roots: set[str] = set()
    for _, root in packages:
        r = str(root)
        if r not in seen_roots:
            seen_roots.add(r)
            sys_path_roots.append(r)

    env: dict[str, str] = {
        "PYTHONPATH": os.pathsep.join(
            filter(None, [*sys_path_roots, base_env_map.get("PYTHONPATH", "")])
        ),
    }

    # L2: bridge prebuilt .so per package
    # L3: framework-specific cache env
    for pkg_name, root in packages:
        worktree_pkg = root / pkg_name
        if not worktree_pkg.is_dir():
            continue
        try:
            installed = _installed_location(pkg_name, python_bin)
        except Exception as exc:
            logger.debug("worktree_overlay: probe %s failed: %s", pkg_name, exc)
            installed = None
        if installed is not None:
            try:
                count = bridge_binaries(installed, worktree_pkg)
                if count:
                    logger.debug(
                        "worktree_overlay: bridged %d binaries for %s (%s -> %s)",
                        count,
                        pkg_name,
                        installed,
                        worktree_pkg,
                    )
            except Exception as exc:
                logger.warning("worktree_overlay: bridging failed for %s: %s", pkg_name, exc)

        cache_spec = FRAMEWORK_CACHE_ENV.get(pkg_name)
        if cache_spec is not None:
            var, subdir = cache_spec
            if var not in env:
                target = worktree / subdir
                try:
                    target.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    logger.debug("worktree_overlay: failed to mkdir %s: %s", target, exc)
                env[var] = str(target)

    return env
