"""Regression guards for JIT runtime cache detection.

Triton (and torch inductor) write JIT artifacts into per-kernel cache
directories. When those files ride along inside a patch they later cause
``git apply`` to abort with "already exists in working directory" the next
time the same kernel is recompiled. ``is_jit_cache_artifact`` must therefore
recognise every cache directory name we have observed in the wild — including
``.triton_cache`` (leading dot), which is distinct from both ``.triton`` and
``triton_cache``.
"""

import pytest

from minisweagent.run.utils.generated_artifacts import (
    is_jit_cache_artifact,
    jit_cache_diff_basename_excludes,
    strip_jit_cache_sections,
)


@pytest.mark.parametrize(
    "rel_path",
    [
        ".triton_cache/ZTO57675AE2K/_gather_dequant_v32_kernel.llir",
        ".triton_cache/ZXXEMD/_unified_sparse_decode_kernel.amdgcn",
        "sub/dir/.triton_cache/abc/kern.ttir",
        "triton_cache/abc/kern.json",
        ".triton/cache/abc/kern.ttir",
        "flydsl_cache/abc.pkl",
        ".inductor_cache/xx/foo.py",
    ],
)
def test_recognises_jit_cache_paths(rel_path):
    assert is_jit_cache_artifact(rel_path) is True


@pytest.mark.parametrize(
    "rel_path",
    [
        "kernel.py",
        "src/op/triton_kernel.py",
        "src/triton_cache_helper.py",
    ],
)
def test_does_not_flag_real_sources(rel_path):
    assert is_jit_cache_artifact(rel_path) is False


def test_triton_cache_segment_in_diff_excludes():
    assert ".triton_cache" in jit_cache_diff_basename_excludes()


def test_strip_drops_triton_cache_section():
    real = "diff --git a/kernel.py b/kernel.py\n@@ -1 +1 @@\n-old\n+new\n"
    jit = (
        "diff --git a/.triton_cache/ABC/_kernel.llir b/.triton_cache/ABC/_kernel.llir\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "Binary files /dev/null and b/.triton_cache/ABC/_kernel.llir differ\n"
    )

    sanitized, removed = strip_jit_cache_sections(real + jit)

    assert "kernel.py" in sanitized
    assert ".triton_cache" not in sanitized
    assert any(".triton_cache" in p for p in removed)
