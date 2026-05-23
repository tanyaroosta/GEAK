"""Tests for worktree overlay env builder.

Covers the four behaviours that matter for the agent-edits-must-be-visible
property to hold:

  1. Auto-discovery picks up a flat-layout package (aiter / vllm style).
  2. Auto-discovery handles nested ``python/<pkg>`` layouts (sglang style).
  3. Prebuilt ``.so`` from an "installed" mirror gets symlinked into the
     worktree, while existing worktree files win.
  4. ``build_overlay_env`` emits PYTHONPATH + per-framework cache env, and
     gracefully no-ops when nothing is discoverable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from minisweagent.run.utils import worktree_overlay
from minisweagent.run.utils.worktree_overlay import (
    FRAMEWORK_CACHE_ENV,
    bridge_binaries,
    build_overlay_env,
    discover_packages,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_pyproject(path: Path, name: str) -> None:
    path.write_text(f'[project]\nname = "{name}"\nversion = "0.0.0"\n', encoding="utf-8")


def _make_pkg(parent: Path, name: str, with_init: bool = True) -> Path:
    pkg = parent / name
    pkg.mkdir(parents=True, exist_ok=True)
    if with_init:
        (pkg / "__init__.py").write_text("", encoding="utf-8")
    return pkg


# ---------------------------------------------------------------------------
# discover_packages
# ---------------------------------------------------------------------------


class TestDiscoverPackages:
    def test_flat_layout_via_pyproject(self, tmp_path: Path) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        _write_pyproject(wt / "pyproject.toml", "aiter")
        _make_pkg(wt, "aiter")

        result = discover_packages(wt)
        assert result == [("aiter", wt)]

    def test_nested_layout_via_pyproject(self, tmp_path: Path) -> None:
        """sglang-style: python/pyproject.toml + python/sglang/__init__.py."""
        wt = tmp_path / "wt"
        py = wt / "python"
        py.mkdir(parents=True)
        _write_pyproject(py / "pyproject.toml", "sglang")
        _make_pkg(py, "sglang")

        result = discover_packages(wt)
        assert result == [("sglang", py)]

    def test_setup_py_fallback(self, tmp_path: Path) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        (wt / "setup.py").write_text(
            'from setuptools import setup\nsetup(name="vllm", version="0")\n',
            encoding="utf-8",
        )
        _make_pkg(wt, "vllm")

        result = discover_packages(wt)
        assert result == [("vllm", wt)]

    def test_hyphenated_name_normalized(self, tmp_path: Path) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        _write_pyproject(wt / "pyproject.toml", "my-cool-lib")
        _make_pkg(wt, "my_cool_lib")

        result = discover_packages(wt)
        assert result == [("my_cool_lib", wt)]

    def test_fallback_when_no_config(self, tmp_path: Path) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        _make_pkg(wt, "rawpkg")

        result = discover_packages(wt)
        assert result == [("rawpkg", wt)]

    def test_skip_dirs_not_returned(self, tmp_path: Path) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        # Real package + something that looks like a package but lives under
        # a skip-dir name. Discovery must surface only the real one.
        _make_pkg(wt, "realpkg")
        _make_pkg(wt / "build", "fakepkg")

        result = discover_packages(wt)
        assert result == [("realpkg", wt)]

    def test_missing_init_not_returned(self, tmp_path: Path) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        _write_pyproject(wt / "pyproject.toml", "aiter")
        # Declared in pyproject but no __init__.py on disk; discovery must
        # not invent a hit.
        (wt / "aiter").mkdir()

        result = discover_packages(wt)
        assert result == []

    def test_empty_dir(self, tmp_path: Path) -> None:
        assert discover_packages(tmp_path / "nonexistent") == []
        empty = tmp_path / "empty"
        empty.mkdir()
        assert discover_packages(empty) == []


# ---------------------------------------------------------------------------
# bridge_binaries
# ---------------------------------------------------------------------------


class TestBridgeBinaries:
    def test_creates_symlinks_for_so_files(self, tmp_path: Path) -> None:
        installed = tmp_path / "installed"
        installed.mkdir()
        (installed / "_C.so").write_bytes(b"\x7fELF stub")
        (installed / "sub").mkdir()
        (installed / "sub" / "_helper.so").write_bytes(b"\x7fELF stub")

        wt_pkg = tmp_path / "wt" / "aiter"
        wt_pkg.mkdir(parents=True)

        n = bridge_binaries(installed, wt_pkg)

        assert n == 2
        assert (wt_pkg / "_C.so").is_symlink()
        assert (wt_pkg / "_C.so").resolve() == (installed / "_C.so").resolve()
        assert (wt_pkg / "sub" / "_helper.so").is_symlink()

    def test_existing_worktree_file_wins(self, tmp_path: Path) -> None:
        installed = tmp_path / "installed"
        installed.mkdir()
        (installed / "_C.so").write_bytes(b"\x7fELF global")

        wt_pkg = tmp_path / "wt" / "aiter"
        wt_pkg.mkdir(parents=True)
        local = wt_pkg / "_C.so"
        local.write_bytes(b"\x7fELF local")

        n = bridge_binaries(installed, wt_pkg)

        assert n == 0
        assert not local.is_symlink()
        assert local.read_bytes() == b"\x7fELF local"

    def test_existing_symlink_left_alone(self, tmp_path: Path) -> None:
        installed = tmp_path / "installed"
        installed.mkdir()
        (installed / "_C.so").write_bytes(b"\x7fELF global")

        wt_pkg = tmp_path / "wt" / "aiter"
        wt_pkg.mkdir(parents=True)
        other = tmp_path / "other.so"
        other.write_bytes(b"\x7fELF other")
        (wt_pkg / "_C.so").symlink_to(other)

        n = bridge_binaries(installed, wt_pkg)

        assert n == 0
        assert (wt_pkg / "_C.so").resolve() == other.resolve()

    def test_same_dir_is_noop(self, tmp_path: Path) -> None:
        pkg = tmp_path / "aiter"
        pkg.mkdir()
        (pkg / "_C.so").write_bytes(b"\x7fELF")

        assert bridge_binaries(pkg, pkg) == 0

    def test_handles_missing_paths(self, tmp_path: Path) -> None:
        assert bridge_binaries(tmp_path / "missing", tmp_path / "also_missing") == 0


# ---------------------------------------------------------------------------
# build_overlay_env (end-to-end)
# ---------------------------------------------------------------------------


class TestBuildOverlayEnv:
    def test_known_framework_emits_pythonpath_and_cache_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        _write_pyproject(wt / "pyproject.toml", "aiter")
        _make_pkg(wt, "aiter")

        # Skip the installed-location probe; this test is about env shape.
        monkeypatch.setattr(worktree_overlay, "_installed_location", lambda *_a, **_kw: None)

        env = build_overlay_env(tmp_path, wt, base_env={})

        var, subdir = FRAMEWORK_CACHE_ENV["aiter"]
        assert env[var] == str(wt / subdir)
        assert (wt / subdir).is_dir()
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(wt)

    def test_unknown_framework_emits_only_pythonpath(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        _write_pyproject(wt / "pyproject.toml", "some_random_lib")
        _make_pkg(wt, "some_random_lib")

        monkeypatch.setattr(worktree_overlay, "_installed_location", lambda *_a, **_kw: None)

        env = build_overlay_env(tmp_path, wt, base_env={})

        assert set(env.keys()) == {"PYTHONPATH"}
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(wt)

    def test_no_packages_returns_empty(self, tmp_path: Path) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        assert build_overlay_env(tmp_path, wt, base_env={}) == {}

    def test_prepends_existing_pythonpath(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        _make_pkg(wt, "aiter")

        monkeypatch.setattr(worktree_overlay, "_installed_location", lambda *_a, **_kw: None)

        env = build_overlay_env(
            tmp_path, wt, base_env={"PYTHONPATH": f"/already/here{os.pathsep}/and/here"}
        )

        parts = env["PYTHONPATH"].split(os.pathsep)
        assert parts[0] == str(wt)
        assert "/already/here" in parts
        assert "/and/here" in parts

    def test_nested_sglang_layout_pythonpath_points_to_python_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wt = tmp_path / "wt"
        py = wt / "python"
        py.mkdir(parents=True)
        _write_pyproject(py / "pyproject.toml", "sglang")
        _make_pkg(py, "sglang")

        monkeypatch.setattr(worktree_overlay, "_installed_location", lambda *_a, **_kw: None)

        env = build_overlay_env(tmp_path, wt, base_env={})

        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(py)
        var, subdir = FRAMEWORK_CACHE_ENV["sglang"]
        assert env[var] == str(wt / subdir)

    def test_invokes_bridge_when_installed_location_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        _make_pkg(wt, "aiter")

        installed = tmp_path / "installed_aiter"
        installed.mkdir()
        (installed / "_C.so").write_bytes(b"\x7fELF")

        monkeypatch.setattr(
            worktree_overlay,
            "_installed_location",
            lambda pkg, _bin: installed if pkg == "aiter" else None,
        )

        build_overlay_env(tmp_path, wt, base_env={})

        assert (wt / "aiter" / "_C.so").is_symlink()
        assert (wt / "aiter" / "_C.so").resolve() == (installed / "_C.so").resolve()

    def test_installed_location_probe_uses_provided_python_bin(
        self, tmp_path: Path
    ) -> None:
        wt = tmp_path / "wt"
        wt.mkdir()
        # Use this interpreter; `sys` is always importable; it has no __path__
        # so the probe should return None and bridging should silently skip.
        _make_pkg(wt, "aiter")

        env = build_overlay_env(tmp_path, wt, python_bin=sys.executable, base_env={})

        # PYTHONPATH is still set (universal layer); cache var is still set
        # (aiter is in FRAMEWORK_CACHE_ENV). Bridge is a no-op because aiter
        # isn't importable from this interpreter -- and that no-op must not
        # raise.
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(wt)
