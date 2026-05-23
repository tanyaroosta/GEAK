"""Unit tests for generated_artifacts.py helpers.

Covers:
  * is_generated_helper_artifact (existing semantics regression)
  * is_jit_cache_artifact          (NEW: JIT runtime cache predicate)
  * strip_generated_helper_sections (existing semantics regression)
  * strip_jit_cache_sections       (NEW: post-strip JIT cache pkls)
  * jit_cache_diff_basename_excludes (NEW: diff -ruN basename helper)

CI-friendly: no git, no subprocess, no GPU. Run with:
    pytest tests/run/test_generated_artifacts.py -v --noconftest
"""

from __future__ import annotations

import pytest

from minisweagent.run.utils.generated_artifacts import (
    is_generated_helper_artifact,
    is_jit_cache_artifact,
    jit_cache_diff_basename_excludes,
    strip_generated_helper_sections,
    strip_jit_cache_sections,
)


# ===================================================================
# is_jit_cache_artifact -- the predicate that drives both layers
# ===================================================================


class TestIsJitCacheArtifact:
    """Path-segment classifier for JIT runtime cache artifacts."""

    # ---- positive cases (must return True) -------------------------------

    @pytest.mark.parametrize(
        "rel_path",
        [
            # The 693-pkl flydsl_cache offender from the actual pass2 run.
            "aiter/jit/flydsl_cache/launch_gemm_0143a186ba71d14a74843631fe2640d0/4d42b0f492d9d171.pkl",
            # Same segment anywhere in the tree.
            "flydsl_cache/x.pkl",
            "vendor/sub/flydsl_cache/launch_xx/abc.pkl",
            # Triton variants.
            ".triton/cache/foo",
            "pkg/.triton/cache.json",
            "pkg/triton_cache/abc.bin",
            "pkg/torch_compile_cache/0/output_code.py",
            # Nested .aiter_jit (the root version is already covered by
            # generated_helper_excludes, but defence-in-depth at any depth).
            "vendor/.aiter_jit/scratch.tmp",
            # jit/build/... and jit/__pycache__/... combos.
            "aiter/jit/build/foo.o",
            "some/pkg/jit/build/sub/output.so",
            "aiter/jit/__pycache__/module.cpython-310.pyc",
        ],
    )
    def test_positive_paths(self, rel_path: str) -> None:
        assert is_jit_cache_artifact(rel_path), f"expected JIT match for {rel_path!r}"

    # ---- negative cases (must return False) ------------------------------

    @pytest.mark.parametrize(
        "rel_path",
        [
            # Real source files.
            "csrc/kernels/activation_kernels.cu",
            "csrc/cpp_itfs/mha_fwd_batch_prefill.cu",
            "aiter/ops/foo.py",
            "aiter/jit/utils.py",          # jit/ alone, not jit/build|__pycache__
            # Top-level build/ is NOT a JIT cache (handled by root helpers).
            "build/foo.o",
            # A literal directory called "build" elsewhere is also NOT
            # automatically a JIT cache -- only if preceded by `jit`.
            "third_party/build/x.cpp",
            # Generic __pycache__ outside a jit/ subtree -- handled by
            # the existing *.pyc / __pycache__/ rule, not by this predicate.
            "aiter/ops/__pycache__/foo.pyc",
            # Similar prefix but not an exact segment match.
            "aiter/jit/flydsl_cache_OLD/foo.pkl",
            "aiter/jit/.tritonbackup/foo",
            # Empty / sentinel inputs.
            "",
            ".",
        ],
    )
    def test_negative_paths(self, rel_path: str) -> None:
        assert not is_jit_cache_artifact(rel_path), f"expected NO match for {rel_path!r}"

    def test_none_input_returns_false(self) -> None:
        assert is_jit_cache_artifact(None) is False

    def test_leading_dot_slash_is_normalized(self) -> None:
        # generated_artifacts._normalize_rel_path strips a leading "./"
        # so ./aiter/jit/flydsl_cache/foo.pkl must still match.
        assert is_jit_cache_artifact("./aiter/jit/flydsl_cache/launch/x.pkl") is True
        assert is_jit_cache_artifact("./csrc/kernels/foo.cu") is False


# ===================================================================
# is_generated_helper_artifact -- regression on existing semantics
# ===================================================================


class TestIsGeneratedHelperArtifactRegression:
    """The refactor of strip_*_sections into a shared predicate-based
    helper must NOT change the externally-visible behaviour of
    is_generated_helper_artifact."""

    @pytest.mark.parametrize(
        "rel_path",
        [
            "build/foo.o",
            "build_harness/sub/x.cpp",
            # NOTE: ".aiter_jit/whatever" is intentionally NOT tested here.
            # The existing _normalize_rel_path has a pre-existing
            # lstrip("./") bug that strips leading dots, so the legacy
            # predicate currently fails to match ".aiter_jit/..." even
            # though _ROOT_GENERATED_DIRS lists it. We don't fix that here
            # (out of scope); the new is_jit_cache_artifact predicate
            # uses a safer normalization that DOES handle leading dots.
            "_eval_worktree/inner/file",
            "run.sh",
            "test_harness.py",
            "rocprim_version.hpp",
            "_geak_test_cmd_1.sh",
            "test_foo_harness.py",
            "test_foo_harness.cpp",
            "test_foo_focused.py",
            "kernel_standalone",
            "kernel_standalone.cpp",
            "foo_test",
            "foo.bak",
            "foo.o",
            "foo.obj",
            "foo.out",
            "foo.bin",
        ],
    )
    def test_legacy_positive(self, rel_path: str) -> None:
        assert is_generated_helper_artifact(rel_path)

    @pytest.mark.parametrize(
        "rel_path",
        [
            "csrc/kernels/activation_kernels.cu",
            "aiter/ops/foo.py",
            # Nested versions of the root globs are NOT matched (legacy).
            "src/run.sh",
            "src/test_harness.py",
        ],
    )
    def test_legacy_negative(self, rel_path: str) -> None:
        assert not is_generated_helper_artifact(rel_path)


# ===================================================================
# strip_jit_cache_sections -- patch text post-processing
# ===================================================================


_REAL_KERNEL_SECTION = (
    "diff --git a/csrc/kernels/activation_kernels.cu b/csrc/kernels/activation_kernels.cu\n"
    "index 1111111..2222222 100644\n"
    "--- a/csrc/kernels/activation_kernels.cu\n"
    "+++ b/csrc/kernels/activation_kernels.cu\n"
    "@@ -1,3 +1,3 @@\n"
    "-old line\n"
    "+new line\n"
    " unchanged\n"
)

_JIT_PKL_SECTION = (
    "diff --git a/aiter/jit/flydsl_cache/launch_gemm_aaa/zzz.pkl b/aiter/jit/flydsl_cache/launch_gemm_aaa/zzz.pkl\n"
    "new file mode 100644\n"
    "index 000000000..e69de29bb\n"
)

_JIT_BUILD_SECTION = (
    "diff --git a/aiter/jit/build/foo.o b/aiter/jit/build/foo.o\n"
    "new file mode 100644\n"
    "index 000000000..e69de29bb\n"
)

_TRITON_SECTION = (
    "diff --git a/pkg/.triton/cache/blob b/pkg/.triton/cache/blob\n"
    "new file mode 100644\n"
    "index 000000000..e69de29bb\n"
)


class TestStripJitCacheSections:

    def test_empty_patch_returns_empty(self) -> None:
        cleaned, removed = strip_jit_cache_sections("")
        assert cleaned == ""
        assert removed == []

    def test_whitespace_only_patch_returns_unchanged(self) -> None:
        cleaned, removed = strip_jit_cache_sections("\n\n  \n")
        assert removed == []
        assert cleaned == "\n\n  \n"

    def test_real_only_patch_unchanged(self) -> None:
        cleaned, removed = strip_jit_cache_sections(_REAL_KERNEL_SECTION)
        assert cleaned == _REAL_KERNEL_SECTION
        assert removed == []

    def test_jit_only_patch_becomes_empty_preamble(self) -> None:
        cleaned, removed = strip_jit_cache_sections(_JIT_PKL_SECTION)
        assert cleaned == ""
        assert removed == ["aiter/jit/flydsl_cache/launch_gemm_aaa/zzz.pkl"]

    def test_mixed_patch_keeps_real_drops_jit(self) -> None:
        """The realistic case: one real source change + many JIT pkls."""
        many_pkls = "".join(
            _JIT_PKL_SECTION.replace("launch_gemm_aaa", f"launch_gemm_{i:03d}").replace(
                "zzz.pkl", f"hash{i:03d}.pkl"
            )
            for i in range(50)
        )
        patch = many_pkls + _REAL_KERNEL_SECTION
        cleaned, removed = strip_jit_cache_sections(patch)
        assert cleaned == _REAL_KERNEL_SECTION
        assert len(removed) == 50
        assert all("flydsl_cache" in p for p in removed)

    def test_jit_build_and_triton_sections_also_dropped(self) -> None:
        patch = _JIT_BUILD_SECTION + _REAL_KERNEL_SECTION + _TRITON_SECTION
        cleaned, removed = strip_jit_cache_sections(patch)
        assert cleaned == _REAL_KERNEL_SECTION
        assert sorted(removed) == sorted(
            ["aiter/jit/build/foo.o", "pkg/.triton/cache/blob"]
        )

    def test_preamble_lines_are_preserved(self) -> None:
        patch = "garbage line\nanother\n" + _JIT_PKL_SECTION + _REAL_KERNEL_SECTION
        cleaned, _ = strip_jit_cache_sections(patch)
        assert cleaned.startswith("garbage line\nanother\n")
        assert _REAL_KERNEL_SECTION in cleaned

    def test_unparseable_diff_header_preserved(self) -> None:
        weird_section = (
            "diff --git nopath\n"  # no a/ b/ prefix -> unparseable
            "garbage\n"
        )
        patch = weird_section + _JIT_PKL_SECTION + _REAL_KERNEL_SECTION
        cleaned, _ = strip_jit_cache_sections(patch)
        assert weird_section in cleaned
        assert _REAL_KERNEL_SECTION in cleaned
        assert "flydsl_cache" not in cleaned


# ===================================================================
# strip_generated_helper_sections -- regression after shared-helper refactor
# ===================================================================


class TestStripGeneratedHelperSectionsRegression:

    def test_real_only_patch_unchanged(self) -> None:
        cleaned, removed = strip_generated_helper_sections(_REAL_KERNEL_SECTION)
        assert cleaned == _REAL_KERNEL_SECTION
        assert removed == []

    def test_helper_section_stripped(self) -> None:
        helper = (
            "diff --git a/test_harness.py b/test_harness.py\n"
            "new file mode 100644\n"
            "index 000000000..e69de29bb\n"
        )
        cleaned, removed = strip_generated_helper_sections(helper + _REAL_KERNEL_SECTION)
        assert cleaned == _REAL_KERNEL_SECTION
        assert removed == ["test_harness.py"]

    def test_jit_pkl_NOT_stripped_by_generated_helper_filter(self) -> None:
        """The two filters are intentionally non-overlapping: a flydsl_cache
        pkl must NOT be dropped by the generated-helper filter (only by
        strip_jit_cache_sections). Otherwise the two filters duplicate work
        and tests can't distinguish layer A from layer B in isolation."""
        cleaned, removed = strip_generated_helper_sections(
            _JIT_PKL_SECTION + _REAL_KERNEL_SECTION
        )
        assert cleaned == _JIT_PKL_SECTION + _REAL_KERNEL_SECTION
        assert removed == []


# ===================================================================
# jit_cache_diff_basename_excludes -- diff -ruN --exclude= helper
# ===================================================================


class TestJitCacheDiffBasenameExcludes:

    def test_returns_known_segment_basenames(self) -> None:
        names = jit_cache_diff_basename_excludes()
        assert "flydsl_cache" in names
        assert ".triton" in names
        assert "triton_cache" in names
        assert "torch_compile_cache" in names
        assert ".aiter_jit" in names

    def test_returns_sorted_and_deduped(self) -> None:
        names = jit_cache_diff_basename_excludes()
        assert names == sorted(set(names))

    def test_no_path_components_only_basenames(self) -> None:
        """diff -ruN --exclude= matches against basenames; passing a path
        with slashes would silently match nothing."""
        names = jit_cache_diff_basename_excludes()
        for n in names:
            assert "/" not in n
            assert "\\" not in n


# ===================================================================
# Layer A wiring: save_and_test._strip_jit_cache_from_patch
# ===================================================================
#
# The actual git-diff capture in save_and_test._get_patch_content is hard
# to mock cleanly (heavy subprocess, context object), but the post-strip
# wrapper that fixes the 693-pkl bug is a pure-Python static method we
# can call directly. This test guards that the wrapper:
#   (a) calls strip_jit_cache_sections (i.e. the wiring exists), and
#   (b) returns the sanitized text unchanged when no JIT paths are present.


class TestSaveAndTestJitStripWiring:

    def test_strips_jit_pkls_from_captured_patch(self) -> None:
        from minisweagent.tools.save_and_test import SaveAndTestTool

        patch = _JIT_PKL_SECTION * 10 + _REAL_KERNEL_SECTION
        sanitized = SaveAndTestTool._strip_jit_cache_from_patch(patch)
        assert sanitized == _REAL_KERNEL_SECTION
        assert "flydsl_cache" not in sanitized

    def test_pass_through_for_real_only_patch(self) -> None:
        from minisweagent.tools.save_and_test import SaveAndTestTool

        sanitized = SaveAndTestTool._strip_jit_cache_from_patch(_REAL_KERNEL_SECTION)
        assert sanitized == _REAL_KERNEL_SECTION

    def test_empty_string_returned_as_is(self) -> None:
        from minisweagent.tools.save_and_test import SaveAndTestTool

        assert SaveAndTestTool._strip_jit_cache_from_patch("") == ""

    def test_real_pass2_patch_shape_is_reduced(self) -> None:
        """Reproduces the actual pass2 patch composition the user reported:
        693 flydsl_cache pkl additions + 1 real .cu modification. The
        wrapper must keep the .cu hunk and drop all 693 pkl hunks."""
        from minisweagent.tools.save_and_test import SaveAndTestTool

        n_pkls = 693
        pkl_sections = "".join(
            _JIT_PKL_SECTION.replace(
                "launch_gemm_aaa", f"launch_gemm_{i:06d}"
            ).replace("zzz.pkl", f"hash_{i:06d}.pkl")
            for i in range(n_pkls)
        )
        captured = pkl_sections + _REAL_KERNEL_SECTION

        sanitized = SaveAndTestTool._strip_jit_cache_from_patch(captured)
        assert sanitized.count("diff --git") == 1, (
            f"expected 1 hunk after strip; got {sanitized.count('diff --git')}"
        )
        assert "activation_kernels.cu" in sanitized
        assert "flydsl_cache" not in sanitized
