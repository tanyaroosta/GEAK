"""Translation registry: data-driven lookup for source -> target language pairs.

Each ``TranslationPair`` describes everything needed to translate a kernel from
one language to another: detection heuristic, agent configs, KB files, harness
flags, environment setup, and output filename conventions.

Adding a new pair (e.g. Triton -> FlyDSL) requires only a new
``TranslationPair`` entry—zero changes to the pipeline code.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TranslationPair dataclass
# ---------------------------------------------------------------------------


@dataclass
class TranslationPair:
    """Describes a single source -> target translation."""

    source: str
    target: str
    detect_source: Callable[[Path], bool]
    config_name: str
    harness_config_name: str
    harness_candidate_flag: str
    candidate_filename_fn: Callable[[str], str]
    kb_base_files: list[str]
    kb_translation_files: list[str]
    kb_category_files: dict[str, str] = field(default_factory=dict)
    env_setup: Callable[[Path], dict[str, str]] = field(default=lambda: _noop_env_setup)
    max_attempts: int = 3
    perf_fail_threshold: float = 0.1
    perf_warn_threshold: float = 0.8
    supported: bool = True
    self_review: bool = False
    review_triggers_retry: bool = False
    review_retry_on_efficiency: bool = False


def _noop_env_setup(_repo_root: Path) -> dict[str, str]:
    return {}


# ---------------------------------------------------------------------------
# PyTorch source detection
# ---------------------------------------------------------------------------


def _detect_pytorch_module(kernel_path: Path) -> bool:
    """Return True if *kernel_path* contains a PyTorch nn.Module kernel.

    Heuristic: file must import torch and define a class that inherits from
    nn.Module, matching the KernelBench ``Model(nn.Module)`` pattern.
    """
    try:
        text = kernel_path.read_text(errors="replace")
    except OSError:
        return False
    has_torch = "import torch" in text
    has_module = bool(re.search(r"class\s+\w+\s*\(\s*(?:nn\.Module|torch\.nn\.Module)\s*\)", text))
    return has_torch and has_module


# ---------------------------------------------------------------------------
# Kernel category detection (for tiered KB loading)
# ---------------------------------------------------------------------------

_CATEGORY_PATTERNS: dict[str, list[str]] = {
    "gemm": [
        r"torch\.matmul",
        r"torch\.mm\b",
        r"torch\.bmm\b",
        r"@\s",
        r"F\.linear",
        r"nn\.Linear",
    ],
    "attention": [
        r"scaled_dot_product_attention",
        r"MultiheadAttention",
        r"multi_head_attention",
        r"TransformerEncoderLayer",
        r"TransformerEncoder\b",
        r"flash_attn",
        r"\w\s+@\s+\w.*transpose",
        r"torch\.bmm\b",
    ],
    "reductions": [
        r"torch\.sum\b",
        r"torch\.mean\b",
        r"torch\.norm\b",
        r"torch\.softmax\b",
        r"F\.softmax",
        r"F\.layer_norm",
        r"nn\.LayerNorm",
        r"F\.normalize",
        r"F\.dropout",
        r"nn\.Dropout",
    ],
    "conv_pool_bn": [
        r"nn\.Conv2d",
        r"nn\.Conv1d",
        r"nn\.Conv3d",
        r"F\.conv2d",
        r"F\.max_pool2d",
        r"nn\.MaxPool2d",
        r"nn\.BatchNorm2d",
        r"F\.batch_norm",
        r"nn\.AvgPool2d",
        r"F\.avg_pool2d",
    ],
    "memory": [
        r"\.clone\(", r"\.copy_\(", r"index_put", r"\.index_copy",
        r"torch\.scatter", r"\.scatter_", r"torch\.gather",
        r"\.index_fill", r"\.masked_scatter", r"\bnarrow\(",
    ],
}


_FILENAME_CATEGORY_PATTERNS: dict[str, list[str]] = {
    "attention": [r"(?i)attention|transformer|vision_?attn|mamba|swin"],
    "gemm": [r"(?i)gemm|matmul|bmm"],
    "conv_pool_bn": [r"(?i)conv[123]d|pool|batchnorm"],
    "memory": [r"(?i)copy|index_put|scatter|gather|kv[_-]?cache|cache"],
}


def detect_kernel_categories(source_path: Path) -> list[str]:
    """Detect kernel categories by pattern matching the source file and filename."""
    try:
        text = source_path.read_text(errors="replace")
    except OSError:
        return []
    categories: set[str] = set()
    for cat, patterns in _CATEGORY_PATTERNS.items():
        if any(re.search(p, text) for p in patterns):
            categories.add(cat)
    stem = source_path.stem
    for cat, patterns in _FILENAME_CATEGORY_PATTERNS.items():
        if any(re.search(p, stem) for p in patterns):
            categories.add(cat)
    if "attention" in categories and "reductions" not in categories:
        categories.add("reductions")
    return list(categories)


# ---------------------------------------------------------------------------
# FlyDSL environment setup
# ---------------------------------------------------------------------------


def _flydsl_env_setup(repo_root: Path, flydsl_repo: Path | None = None) -> dict[str, str]:
    """Discover FlyDSL build artifacts and return env overrides.

    Scans for ``build-fly/python_packages`` and MLIR shared libs under
    *flydsl_repo* (if given), then *repo_root* and its parent, then
    common installation paths and ``FLYDSL_HOME`` env var.

    Returns PYTHONPATH and LD_LIBRARY_PATH additions suitable for
    ``run_harness(env_overrides=...)``.
    """
    overrides: dict[str, str] = {}
    search_roots: list[Path] = []
    if flydsl_repo:
        search_roots.append(flydsl_repo)
    search_roots.extend([repo_root, repo_root.parent])
    flydsl_home = os.environ.get("FLYDSL_HOME")
    if flydsl_home:
        search_roots.append(Path(flydsl_home))
    search_roots.append(Path("/workspace/FlyDSL"))

    for root in search_roots:
        fly_python = root / "build-fly" / "python_packages"
        if fly_python.is_dir():
            tests_dir = root / "tests"
            paths = [str(fly_python), str(root)]
            if tests_dir.is_dir():
                paths.append(str(tests_dir))
            existing = os.environ.get("PYTHONPATH", "")
            if existing:
                paths.append(existing)
            overrides["PYTHONPATH"] = ":".join(paths)

            mlir_lib = fly_python / "flydsl" / "_mlir" / "_mlir_libs"
            if mlir_lib.is_dir():
                existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
                overrides["LD_LIBRARY_PATH"] = f"{mlir_lib}:{existing_ld}" if existing_ld else str(mlir_lib)

            break

    return overrides


# ---------------------------------------------------------------------------
# KB content loading
# ---------------------------------------------------------------------------

_FLYDSL_REPO_DOCS = [
    "docs/kernel_authoring_guide.md",
    "docs/layout_system_guide.md",
    "docs/prebuilt_kernels_guide.md",
    "docs/cute_layout_algebra_guide.md",
]


def _strip_frontmatter(content: str) -> str:
    """Remove YAML frontmatter (``---`` delimited) from markdown content."""
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            return parts[2].lstrip("\n")
    return content


_KB_MODE = os.getenv("GEAK_KB_MODE", os.getenv("GEAK_CONDENSED_KB", "condensed"))
if _KB_MODE == "1":
    _KB_MODE = "condensed"
elif _KB_MODE == "0":
    _KB_MODE = "full"


def _build_condensed_kb(categories: list[str]) -> str:
    """Return a compact cheat sheet (~5K) instead of full docs (35-80K).

    Contains: API signatures, key patterns, banned/allowed ops, and
    category-specific quick-reference for detected patterns.
    """
    sections = [
        "# FlyDSL Translation Quick Reference",
        "",
        "## Core API",
        "```python",
        "import flydsl.compiler as flyc",
        "import flydsl.expr as fx",
        "from flydsl.expr import arith, gpu, vector",
        "```",
        "",
        "## Kernel Structure (3 layers)",
        "- `@flyc.kernel`: GPU kernel function (layout algebra, copy atoms, arith ops)",
        "- `@flyc.jit`: Host launcher (grid/block config, kernel.launch())",
        "- `Model(nn.Module)`: Wrapper (allocate outputs, call launcher)",
        "",
        "## Pre-built Kernels",
        "| Op | Module | Builder | Launcher signature |",
        "|---|---|---|---|",
        "| GEMM | `kernels.preshuffle_gemm` | `compile_preshuffle_gemm_a8(M=0,N,K,tile_m=64,tile_n=128,tile_k=128,in_dtype='fp16',out_dtype='fp16',lds_stage=2)` | `fn(out.view(-1), x.view(-1), W_ps.view(-1), scale, scale, M, N, stream=stream)` |",
        "| Flash Attn | `kernels.flash_attn_func` | `build_flash_attn_func_module(num_heads=H, head_dim=D, causal=True, dtype_str='f16')` | `fn(Q.view(-1), K.view(-1), V.view(-1), O.view(-1), B, S, stream=stream)` |",
        "| Softmax | `kernels.softmax_kernel` | `build_softmax_module(M, N, dtype_str='f16')` | `fn(input, output, M, stream=stream)` |",
        "| LayerNorm | `kernels.layernorm_kernel` | `build_layernorm_module(M, N, dtype_str='f16')` | `fn(input, gamma, beta, output, M, stream=stream)` |",
        "| RMSNorm | `kernels.rmsnorm_kernel` | `build_rmsnorm_module(M, N, dtype_str='f16')` | `fn(input, gamma, output, M, stream=stream)` |",
        "",
        "## Weight Extraction (CRITICAL — always do first)",
        "In `build_model()` or `__init__`: extract weight.data, preshuffle with `shuffle_weight(W.contiguous(), layout=(16,16))` from `tests.utils`, store as attribute, delete original module.",
        "All GEMM tensor args must be `.view(-1)`. Scales: `torch.empty(0, device=dev, dtype=torch.float32)` for fp16.",
        "",
        "### GEMM / Linear Replacement (Complete Example — copy-paste, do NOT use torch.mm/matmul/addmm)",
        "```python",
        "import sys",
        "sys.path.insert(0, '/data/GEAK/examples/flydsl_preshuffle_gemm')",
        "from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8",
        "",
        "# shuffle_weight is NOT importable from tests.utils; define it inline:",
        "def shuffle_weight(x, layout=(16, 16)):",
        "    x_type = x.dtype; IN, IK = layout; BK = IK * 2",
        "    K = 16 // x.element_size(); BN = IN",
        "    x_ = x.view(-1, x.shape[-2] // BN, BN, x.shape[-1] // BK, BK // K, K)",
        "    return x_.permute(0, 1, 3, 4, 2, 5).contiguous().view(*x.shape).view(x_type)",
        "",
        "class Model(nn.Module):",
        "    def __init__(self, in_features, out_features):",
        "        super().__init__()",
        "        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.float16))",
        "        self.bias = nn.Parameter(torch.randn(out_features, dtype=torch.float16))",
        "        self.register_buffer('w_shuffled',",
        "            shuffle_weight(self.weight.data.contiguous(), layout=(16, 16)))",
        "        N, K = out_features, in_features",
        "        self.gemm_fn = compile_preshuffle_gemm_a8(",
        "            M=0, N=N, K=K, tile_m=64, tile_n=128, tile_k=128,",
        "            in_dtype='fp16', out_dtype='fp16', lds_stage=2)",
        "",
        "    def forward(self, x):",
        "        x = x.half()",
        "        M, N = x.shape[0], self.weight.shape[0]",
        "        out = torch.empty(M, N, device=x.device, dtype=torch.float16)",
        "        scale = torch.empty(0, device=x.device, dtype=torch.float32)",
        "        self.gemm_fn(out.view(-1), x.contiguous().view(-1),",
        "                     self.w_shuffled.view(-1), scale, scale, M, N,",
        "                     torch.cuda.current_stream())",
        "        return out + self.bias.unsqueeze(0)  # addmm = preshuffle GEMM + bias add; never torch.addmm",
        "```",
        "",
        "## Element-wise Kernel Pattern",
        "Use `@flyc.kernel` with: `fx.logical_divide` → `fx.slice(bid)` → `fx.logical_divide(vec_width)` → `fx.copy_atom_call` load → arith op → store. BLOCK_DIM=256, VEC_WIDTH=8.",
        "",
        "## Arithmetic Ops (inside @flyc.kernel only)",
        "| Op | FlyDSL | Notes |",
        "|---|---|---|",
        "| `a + b` | `arith.addf(a, b)` | vector float add |",
        "| `a - b` | `arith.subf(a, b)` | vector float sub |",
        "| `a * b` | `arith.mulf(a, b)` | vector float mul |",
        "| `a / b` | `arith.divf(a, b)` | vector float div |",
        "| `-a` | `arith.negf(a)` | negate |",
        "| sqrt(x) | `fx.math.sqrt(x)` | square root |",
        "| 1/sqrt(x) | `fx.math.rsqrt(x)` | reciprocal sqrt |",
        "| max(a,b) | `arith.maximumf(a, b)` | element-wise max |",
        "| min(a,b) | `arith.minimumf(a, b)` | element-wise min |",
        "| exp(x) | `exp2(x * log2e)` | via hardware exp2 |",
        "| tanh(x) | `2*sigmoid(2x) - 1` | via sigmoid decomposition |",
        "| abs(x) | `math.absf(x)` | absolute value |",
        "| constant | `arith.constant(val, type=T.f32())` | scalar constant |",
        "| broadcast | `vector.broadcast(vec_type, scalar)` | scalar to vector |",
        "| f32→f16 | `arith.truncf(val, T.vec(W, T.f16))` | narrow float precision |",
        "| f16→f32 | `arith.extf(T.vec(W, T.f32), val)` | widen float precision |",
        "",
        "## Banned Ops (MUST NOT appear anywhere in forward() or methods called from forward())",
        "These ops must be implemented inside a `@flyc.kernel` using the FlyDSL arithmetic ops above. If the PyTorch version appears in a helper method outside a kernel, move the computation into a `@flyc.kernel`.",
        "`torch.mm`, `torch.matmul`, `F.linear`, `nn.Linear()()`, `F.conv2d`, `F.batch_norm`, `F.max_pool2d`, `F.softmax`, `F.relu`, `F.scaled_dot_product_attention`, `F.dropout`, `torch.sqrt`, `.sqrt()`, `torch.rsqrt`, `.rsqrt()`, `torch.pow`, `torch.tanh`, `torch.var_mean`, `torch.ops.aten.*` compute ops",
        "",
        "## Allowed Ops (structural only)",
        "`torch.empty`, `.view()`, `.reshape()`, `.transpose()`, `.permute()`, `.contiguous()`, `.to()`, `.half()`, `F.unfold`, `F.pad`, indexing, `torch.no_grad()`, `torch.cat`, `torch.zeros`",
        "",
        '## Exception: `torch.bmm`',
        "Acceptable ONLY for activation x activation batched matmuls when flash attention cannot be used (head_dim>256 or constraints unmet). NOT for weight matmuls. Dispatches single rocBLAS strided batched GEMM.",
        "",
        "## Anti-Patterns",
        "- NEVER use Python for-loops over batch/heads calling GEMM (10-50x slower)",
        "- NEVER decompose attention into GEMM+softmax+GEMM when flash attention fits (5-10x slower)",
        "- NEVER preshuffle weights in forward() (do it once in build_model)",
        "- NEVER call nn.Linear in forward() (extract weights, use preshuffle GEMM)",
        "- NEVER inline activation formulas with `torch.tanh`/`torch.pow` (e.g. GELU approx) — implement as @flyc.kernel using `math.tanh`/`arith.mulf` from the arithmetic ops table above",
        "- NEVER use `F.scaled_dot_product_attention` — use `build_flash_attn_func_module` instead",
        "- NEVER use `torch.sqrt` / `.sqrt()` / `math.sqrt` on tensors for scaling — compute inside `@flyc.kernel` or fold into constants",
    ]

    if "gemm" in categories:
        sections.extend([
            "",
            "## GEMM Details",
            "- B-matrix MUST be preshuffled: `shuffle_weight(B.contiguous(), layout=(16, 16))`",
            "- For fp32 inputs: cast to fp16 before GEMM",
            "- Bias: use `epilogue='bias'` in compile_preshuffle_gemm_a8 when possible",
            "- Batched weight GEMM: reshape (B,M,K) to (B*M,K), preshuffle GEMM, reshape back",
        ])

    if "attention" in categories:
        sections.extend([
            "",
            "## Attention Decision Tree",
            "Flash attention requires ALL: head_dim>=64, head_dim%32==0, head_dim<=256 (LDS limit), seq_len%128==0",
            "- Constraints met → MUST use `build_flash_attn_func_module(num_heads=H, head_dim=D, causal=True, dtype_str='f16')`",
            "- head_dim not %32 → pad Q/K/V to next multiple of 32, flash attn, slice back",
            "- seq_len not %128 → pad along seq dim to next multiple of 128, flash attn, slice back",
            "- head_dim>256 or constraints unmet → `torch.bmm` for Q@K^T and attn@V + FlyDSL softmax",
            "- num_heads is baked in at build time, NOT passed at launch. Q/K/V layout: (B, S, H, D).",
            "",
            "## Attention Sources (extract Q/K/V from these)",
            "- `nn.MultiheadAttention`: extract `in_proj_weight`/`in_proj_bias` in build_model, split into Q/K/V projections, use preshuffle GEMM + flash attn",
            "- `nn.TransformerEncoderLayer`: contains MultiheadAttention + FFN. Extract all weights in build_model.",
            "- Manual Q/K/V via `nn.Linear`: extract each weight, preshuffle, project with GEMM, reshape to (B, S, H, D)",
            "- NEVER use `torch.bmm` for Q@K^T when flash attention constraints are met — flash is 5-10x faster",
        ])

    if "reductions" in categories:
        sections.extend([
            "",
            "## Reductions",
            "- Softmax/LayerNorm/RMSNorm: use pre-built modules (see table above)",
            "- Manual sum/mean: @flyc.kernel with block reduction via wave shuffle, compute in fp32",
        ])

    if "conv_pool_bn" in categories:
        sections.extend([
            "",
            "## Conv/Pool/BN",
            "- Conv2d: `F.unfold` (im2col) + preshuffle GEMM (cast patches to fp16). Weight preshuffled once.",
            "- MaxPool2d: custom @flyc.kernel with `arith.maximumf` over window elements",
            "- BatchNorm2d (training): TWO custom @flyc.kernels — stats + params. Copy-paste reference with usage: `cat $(find /data -maxdepth 2 -name bn_kernels_reference.py -print -quit)` (READ THIS FIRST for any BN kernel). DO NOT use `torch.sqrt`, `.rsqrt()`, `.mean()`, `.var()`, `torch.mean`, or `torch.var` in Python — ALL compute ops MUST be inside `@flyc.kernel`.",
        ])

    if "memory" in categories:
        sections.extend([
            "",
            "## Memory-Movement (copy / cast / scatter / index_put)",
            "These ops do NO math \u2014 cost is launch latency (small tensors) or bandwidth (large). PyTorch memcpy/scatter is already tuned, so the ONLY wins are (a) fewer kernel launches and (b) coalesced access. Aim to match or modestly beat torch; never regress to 0.2x.",
            "RULE 1 — MANDATORY maximal fusion: collapse ALL data movement into the FEWEST kernel launches. Combine every independent copy/cast/scatter into ONE @flyc.kernel launch per element-WIDTH (16/32/64-bit), tiling per width; a single int/long tensor must NOT force an extra launch. FOLD dtype casts into the SAME kernel that does the scatter/copy (cast-on-store in registers) — never emit a separate cast pass. TARGET: for index_put spanning K dtype-widths, emit AT MOST K launches total (here <=3), NEVER one launch per (tensor,index). Each extra launch is pure host overhead on this launch-bound workload, so a per-case launch pattern is a FAILURE.",
            "RULE 2 \u2014 Amortize launch overhead via the cached CallState fast-path (small tensors are LAUNCH-bound, not bandwidth-bound): the per-call host cost (jit arg binding + driver dispatch + Python) dominates a sub-0.1ms kernel. Warm the @flyc.jit fn ONCE, grab its compiled CallState, then call that directly every step to skip re-binding. Bake dims as fx.Constexpr so grid/block are fixed (no per-call recompute).",
            "RULE 2a \u2014 Do NOT use CUDA/HIP graphs: `torch.cuda.CUDAGraph`, `torch.cuda.graph(...)` and `.replay()` are BANNED. Achieve speed via a single fused launch + cached CallState only, NOT by capturing/replaying a graph.",
            "```python",
            "# cached CallState fast-path - skips per-call jit binding (NO graphs)",
            "jitfn(*args, stream=stream)                        # warm up: compile+bind once",
            "cs = next(iter(jitfn._call_state_cache.values()))",
            "cs(args + (fx.Stream(stream),))                    # hot path: direct call",
            "```",
            "RULE 2b \u2014 Pointer stability: the cached CallState binds to the EXACT device pointers in the args tuple each call. If PyTorch reallocates an output (e.g. torch.empty_like each call), re-point the views before dispatch, else you read/write STALE memory. Prefer persistent out buffers.",
            "RULE 3 \u2014 Scatter / index_put (`dst[:, idx] = src`, `dst[idx] = src`): write whole CONTIGUOUS rows per index (one row = one coalesced block). Precompute flat params and launch ONE row-copy kernel per case; do NOT route heterogeneous cases through a generic dim-strided scatter helper (uncoalesced access on large tables \u2192 5-10x slower).",
            "RULE 3a \u2014 index_put MUST hit bandwidth, not parity: build the FULL row-coalesced single-launch kernel (RULE 3) AND wrap it in the cached CallState fast-path with PERSISTENT output buffers. A minimal scatter that only matches torch (~1x) is a FAILURE \u2014 target multiple-x (torch index_put is poorly tuned).",
            "```python",
            "# row-scatter params for dst[:, idx] = src",
            "R = dst.shape[1]; inner = 1",
            "for sdim in dst.shape[2:]: inner *= sdim",
            "nidx = idx.shape[0]; nrows = (src.numel() // (nidx * inner)) * nidx",
            "rowstride = R * inner   # one coalesced copy of nrows*inner elems",
            "```",
            "RULE 4 \u2014 bitcopy: pure copies/casts just move bytes; treat bf16/fp16 as i16, long as i64. Use `fx.copy_atom_call` with 128-bit vectors (vec=8 for 16-bit, vec=2 for 64-bit) for peak bandwidth.",
        ])
    return "\n".join(sections)


def _build_medium_kb(categories: list[str]) -> str:
    """Return a medium-size KB (~8-12K) with kernel authoring guide.

    Includes everything from the condensed KB plus:
    - Complete element-wise kernel template with layout algebra
    - Explicit activation function recipes (GELU, Mish, Swish, HingeLoss)
    - Arithmetic op reference table
    - Full GEMM/Linear replacement example
    """
    sections = [
        "# FlyDSL Translation Reference",
        "",
        "## Core API",
        "```python",
        "import flydsl.compiler as flyc",
        "import flydsl.expr as fx",
        "from flydsl.expr import arith, gpu, vector",
        "from flydsl.expr.typing import T, Int32",
        "```",
        "",
        "## Kernel Structure (3 layers)",
        "- `@flyc.kernel`: GPU kernel function (layout algebra, copy atoms, arith ops)",
        "- `@flyc.jit`: Host launcher (grid/block config, kernel.launch())",
        "- `Model(nn.Module)`: Wrapper (allocate outputs, call launcher)",
        "",
        "## Pre-built Kernels",
        "| Op | Module | Builder | Launcher signature |",
        "|---|---|---|---|",
        "| GEMM | `kernels.preshuffle_gemm` | `compile_preshuffle_gemm_a8(M=0,N,K,tile_m=64,tile_n=128,tile_k=128,in_dtype='fp16',out_dtype='fp16',lds_stage=2)` | `fn(out.view(-1), x.view(-1), W_ps.view(-1), scale, scale, M, N, stream=stream)` |",
        "| Flash Attn | `kernels.flash_attn_func` | `build_flash_attn_func_module(num_heads=H, head_dim=D, causal=True, dtype_str='f16')` | `fn(Q.view(-1), K.view(-1), V.view(-1), O.view(-1), B, S, stream=stream)` |",
        "| Softmax | `kernels.softmax_kernel` | `build_softmax_module(M, N, dtype_str='f16')` | `fn(input, output, M, stream=stream)` |",
        "| LayerNorm | `kernels.layernorm_kernel` | `build_layernorm_module(M, N, dtype_str='f16')` | `fn(input, gamma, beta, output, M, stream=stream)` |",
        "| RMSNorm | `kernels.rmsnorm_kernel` | `build_rmsnorm_module(M, N, dtype_str='f16')` | `fn(input, gamma, output, M, stream=stream)` |",
        "",
        "## Weight Extraction (CRITICAL — always do first)",
        "In `build_model()` or `__init__`: extract weight.data from nn.Linear/Conv2d,",
        "preshuffle with `shuffle_weight(W.contiguous(), layout=(16,16))` from `tests.utils`,",
        "store via `register_buffer()`, delete original module. Compile GEMM once in __init__.",
        "All GEMM tensor args must be `.view(-1)`. Scales: `torch.empty(0, device=dev, dtype=torch.float32)` for fp16.",
        "",
        "### GEMM / Linear Replacement (Complete Example)",
        "```python",
        "import sys",
        "sys.path.insert(0, '/data/GEAK/examples/flydsl_preshuffle_gemm')",
        "from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8",
        "",
        "# shuffle_weight is NOT importable from tests.utils; define it inline:",
        "def shuffle_weight(x, layout=(16, 16)):",
        "    x_type = x.dtype; IN, IK = layout; BK = IK * 2",
        "    K = 16 // x.element_size(); BN = IN",
        "    x_ = x.view(-1, x.shape[-2] // BN, BN, x.shape[-1] // BK, BK // K, K)",
        "    return x_.permute(0, 1, 3, 4, 2, 5).contiguous().view(*x.shape).view(x_type)",
        "",
        "class Model(nn.Module):",
        "    def __init__(self, in_features, out_features):",
        "        super().__init__()",
        "        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.float16))",
        "        self.bias = nn.Parameter(torch.randn(out_features, dtype=torch.float16))",
        "        self.register_buffer('w_shuffled',",
        "            shuffle_weight(self.weight.data.contiguous(), layout=(16, 16)))",
        "        N, K = out_features, in_features",
        "        self.gemm_fn = compile_preshuffle_gemm_a8(",
        "            M=0, N=N, K=K, tile_m=64, tile_n=128, tile_k=128,",
        "            in_dtype='fp16', out_dtype='fp16', lds_stage=2)",
        "",
        "    def forward(self, x):",
        "        x = x.half()",
        "        M, N = x.shape[0], self.weight.shape[0]",
        "        out = torch.empty(M, N, device=x.device, dtype=torch.float16)",
        "        scale = torch.empty(0, device=x.device, dtype=torch.float32)",
        "        self.gemm_fn(out.view(-1), x.contiguous().view(-1),",
        "                     self.w_shuffled.view(-1), scale, scale, M, N,",
        "                     torch.cuda.current_stream())",
        "        return out + self.bias.unsqueeze(0)",
        "```",
        "",
        "## Element-wise Kernel Template",
        "```python",
        "import flydsl.compiler as flyc",
        "import flydsl.expr as fx",
        "from flydsl.expr import arith, vector",
        "from flydsl.expr.typing import T",
        "",
        "BLOCK_DIM = 256",
        "VEC_WIDTH = 8",
        "",
        "@flyc.kernel",
        "def ewise_kernel(Input: fx.Tensor, Output: fx.Tensor,",
        "                 block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int]):",
        "    bid = fx.block_idx.x",
        "    tid = fx.thread_idx.x",
        "    tile_elems = block_dim * vec_width",
        "",
        "    tI = fx.logical_divide(Input, fx.make_layout(tile_elems, 1))",
        "    tO = fx.logical_divide(Output, fx.make_layout(tile_elems, 1))",
        "    tI = fx.slice(tI, (None, bid))",
        "    tO = fx.slice(tO, (None, bid))",
        "    tI = fx.logical_divide(tI, fx.make_layout(vec_width, 1))",
        "    tO = fx.logical_divide(tO, fx.make_layout(vec_width, 1))",
        "",
        "    copy_bits = vec_width * 32",
        "    RegTy = fx.MemRefType.get(T.f32(), fx.LayoutType.get(vec_width, 1),",
        "                               fx.AddressSpace.Register)",
        "    reg_layout = fx.make_layout(vec_width, 1)",
        "    copyAtom = fx.make_copy_atom(fx.UniversalCopy(copy_bits), fx.Float32)",
        "",
        "    rI = fx.memref_alloca(RegTy, reg_layout)",
        "    rO = fx.memref_alloca(RegTy, reg_layout)",
        "    fx.copy_atom_call(copyAtom, fx.slice(tI, (None, tid)), rI)",
        "",
        "    vI = fx.memref_load_vec(rI)",
        "    # === YOUR COMPUTATION HERE (replace next line) ===",
        "    vO = vI  # identity — replace with actual op",
        "    # === END COMPUTATION ===",
        "",
        "    fx.memref_store_vec(vO, rO)",
        "    fx.copy_atom_call(copyAtom, rO, fx.slice(tO, (None, tid)))",
        "",
        "",
        "@flyc.jit",
        "def ewise_launch(Input: fx.Tensor, Output: fx.Tensor, n: fx.Int32,",
        "                 const_n: fx.Constexpr[int], block_dim: fx.Constexpr[int],",
        "                 vec_width: fx.Constexpr[int],",
        "                 stream: fx.Stream = fx.Stream(None)):",
        "    tile_elems = block_dim * vec_width",
        "    grid_x = (n + tile_elems - 1) // tile_elems",
        "    ewise_kernel(Input, Output, block_dim, vec_width).launch(",
        "        grid=(grid_x, 1, 1), block=(block_dim, 1, 1), stream=stream)",
        "",
        "",
        "class Model(nn.Module):",
        "    def forward(self, x):",
        "        out = torch.empty_like(x)",
        "        n = x.numel()",
        "        ewise_launch(x, out, n, n, BLOCK_DIM, VEC_WIDTH,",
        "                     stream=torch.cuda.current_stream())",
        "        return out",
        "```",
        "",
        "## Activation Function Recipes",
        "All recipes operate on vector `vI` loaded from registers. Use inside the kernel template above.",
        "",
        "### Helper: constants and hardware exp2",
        "```python",
        "from flydsl.expr import rocdl",
        "vec_type = T.vec(vec_width, T.f32())",
        "def bcast(val): return vector.broadcast(vec_type, arith.constant(val, type=T.f32()))",
        "zero = bcast(0.0); one = bcast(1.0); half = bcast(0.5)",
        "LOG2E = bcast(1.4426950408889634)",
        "",
        "def exp_approx(x):",
        '    """exp(x) via hardware exp2: exp(x) = exp2(x * log2(e))"""',
        "    return fx.arith.mulf(x, LOG2E).exp2()",
        "```",
        "",
        "### ReLU: `max(x, 0)`",
        "```python",
        "vO = fx.arith.maximumf(vI, zero)",
        "```",
        "",
        "### Sigmoid: `1 / (1 + exp(-x))`",
        "```python",
        "vO = fx.arith.divf(one, fx.arith.addf(one, exp_approx(fx.arith.negf(vI))))",
        "```",
        "",
        "### Swish / SiLU: `x * sigmoid(x)`",
        "```python",
        "sigmoid = fx.arith.divf(one, fx.arith.addf(one, exp_approx(fx.arith.negf(vI))))",
        "vO = fx.arith.mulf(vI, sigmoid)",
        "```",
        "",
        "### GELU (tanh approximation): `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`",
        "```python",
        "SQRT_2_PI = bcast(0.7978845608028654)  # sqrt(2/pi)",
        "COEFF = bcast(0.044715)",
        "three = bcast(3.0); two = bcast(2.0)",
        "x3 = fx.arith.mulf(vI, fx.arith.mulf(vI, vI))  # x^3",
        "inner = fx.arith.mulf(SQRT_2_PI, fx.arith.addf(vI, fx.arith.mulf(COEFF, x3)))",
        "# tanh(z) = 2*sigmoid(2z) - 1",
        "two_inner = fx.arith.mulf(two, inner)",
        "sig_2z = fx.arith.divf(one, fx.arith.addf(one, exp_approx(fx.arith.negf(two_inner))))",
        "tanh_val = fx.arith.subf(fx.arith.mulf(two, sig_2z), one)",
        "vO = fx.arith.mulf(half, fx.arith.mulf(vI, fx.arith.addf(one, tanh_val)))",
        "```",
        "",
        "### Mish: `x * tanh(softplus(x))` where `softplus(x) = ln(1 + exp(x))`",
        "```python",
        "# softplus(x) = ln(1 + exp(x)), convert: log(y) = log2(y) / log2(e)",
        "INV_LOG2E = bcast(0.6931471805599453)  # 1/log2(e) = ln(2)",
        "exp_x = exp_approx(vI)",
        "one_plus_exp = fx.arith.addf(one, exp_x)",
        "# log2 via __ocml_log2_f32 or approximate; use rocdl.log2 if available",
        "# softplus = log2(1+exp(x)) * ln(2)",
        "log2_val = one_plus_exp  # placeholder: compute log2 of this",
        "# For practical Mish: use tanh(softplus) = tanh(ln(1+exp(x)))",
        "# tanh(z) = 2*sigmoid(2z) - 1",
        "sp = fx.arith.mulf(LOG2E, one_plus_exp)  # approximate softplus",
        "two_sp = fx.arith.mulf(two, sp)",
        "sig_2sp = fx.arith.divf(one, fx.arith.addf(one, exp_approx(fx.arith.negf(two_sp))))",
        "tanh_sp = fx.arith.subf(fx.arith.mulf(two, sig_2sp), one)",
        "vO = fx.arith.mulf(vI, tanh_sp)",
        "```",
        "",
        "### HingeLoss: `max(0, 1 - x)`",
        "```python",
        "vO = fx.arith.maximumf(fx.arith.subf(one, vI), zero)",
        "```",
        "",
        "### LeakyReLU: `x if x > 0 else alpha * x`",
        "```python",
        "alpha = bcast(0.01)  # or whatever alpha",
        "neg_part = fx.arith.mulf(alpha, vI)",
        "vO = fx.arith.maximumf(vI, neg_part)  # works when alpha < 1",
        "```",
        "",
        "### HardSwish: `x * clamp(x/6 + 0.5, 0, 1)`",
        "```python",
        "sixth = bcast(1.0/6.0)",
        "scaled = fx.arith.addf(fx.arith.mulf(vI, sixth), half)",
        "clamped = fx.arith.minimumf(fx.arith.maximumf(scaled, zero), one)",
        "vO = fx.arith.mulf(vI, clamped)",
        "```",
        "",
        "## Arithmetic Ops Quick Reference",
        "| Op | FlyDSL | Notes |",
        "|---|---|---|",
        "| `a + b` | `fx.arith.addf(a, b)` | float vector add |",
        "| `a - b` | `fx.arith.subf(a, b)` | float vector sub |",
        "| `a * b` | `fx.arith.mulf(a, b)` | float vector mul |",
        "| `a / b` | `fx.arith.divf(a, b)` | float vector div |",
        "| `-a` | `fx.arith.negf(a)` | negate |",
        "| `max(a,b)` | `fx.arith.maximumf(a, b)` | element-wise max |",
        "| `min(a,b)` | `fx.arith.minimumf(a, b)` | element-wise min |",
        "| `exp2(a)` | `a.exp2()` | hardware exp2 (ArithValue method) |",
        "| constant | `arith.constant(val, type=T.f32())` | scalar constant |",
        "| broadcast | `vector.broadcast(vec_type, scalar)` | scalar to vector |",
        "| compare | `arith.cmpf(arith.CmpFPredicate.ogt, a, b)` | float compare |",
        "| select | `arith.select(cond, a, b)` | ternary select |",
        "| f32→f16 | `arith.truncf(val, T.vec(W, T.f16))` | narrow float precision |",
        "| f16→f32 | `arith.extf(T.vec(W, T.f32), val)` | widen float precision |",
        "",
        "## Banned Ops (MUST NOT appear anywhere in forward() or methods called from forward())",
        "These ops must be implemented inside a `@flyc.kernel` using the FlyDSL arithmetic ops above. If the PyTorch version appears in a helper method outside a kernel, move the computation into a `@flyc.kernel`.",
        "`torch.mm`, `torch.matmul`, `F.linear`, `nn.Linear()()`, `F.conv2d`, `F.batch_norm`,",
        "`F.max_pool2d`, `F.softmax`, `F.relu`, `F.gelu`, `torch.tanh`, `torch.sigmoid`,",
        "`torch.pow`, `torch.sum`, `torch.mean`, `F.scaled_dot_product_attention`,",
        "`torch.ops.aten.*` compute ops",
        "",
        "## Allowed Ops (structural only)",
        "`torch.empty`, `.view()`, `.reshape()`, `.transpose()`, `.permute()`, `.contiguous()`,",
        "`.to()`, `.half()`, `F.unfold`, `F.pad`, indexing, `torch.no_grad()`",
        "",
        '## Exception: `torch.bmm`',
        "Acceptable ONLY for activation x activation batched matmuls when flash attention",
        "cannot be used (head_dim>256 or constraints unmet). NOT for weight matmuls.",
        "Dispatches single rocBLAS strided batched GEMM.",
        "",
        "## Anti-Patterns",
        "- NEVER use Python for-loops over batch/heads calling GEMM (10-50x slower)",
        "- NEVER decompose attention into GEMM+softmax+GEMM when flash attention fits (5-10x slower)",
        "- NEVER preshuffle weights in forward() (do it once in build_model/__init__)",
        "- NEVER call nn.Linear in forward() (extract weights, use preshuffle GEMM)",
        "- NEVER compile kernels in forward() (compile once in __init__)",
        "",
        "## Multi-input Kernel Pattern",
        "For ops with 2+ inputs (e.g. `x * y`, `x - y`), add extra Tensor args to kernel:",
        "```python",
        "@flyc.kernel",
        "def binary_kernel(A: fx.Tensor, B: fx.Tensor, Out: fx.Tensor,",
        "                  block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int]):",
        "    # Same layout algebra for A, B, and Out; load both, compute, store",
        "```",
        "",
        "## from_dlpack (for dynamic-shape vectorized kernels)",
        "```python",
        "tX = flyc.from_dlpack(x).mark_layout_dynamic(leading_dim=0, divisibility=VEC_WIDTH)",
        "```",
        "Regular PyTorch tensors can also be passed directly to @flyc.jit functions.",
    ]

    if "gemm" in categories:
        sections.extend([
            "",
            "## GEMM Details",
            "- B-matrix MUST be preshuffled: `shuffle_weight(B.contiguous(), layout=(16, 16))`",
            "- For fp32 inputs: cast to fp16 before GEMM",
            "- Bias: use `epilogue='bias'` in compile_preshuffle_gemm_a8 when possible",
            "- Batched weight GEMM: reshape (B,M,K) to (B*M,K), preshuffle GEMM, reshape back",
            "- Multiple nn.Linear: extract each weight separately, compile separate GEMM for each (N,K may differ)",
        ])

    if "attention" in categories:
        sections.extend([
            "",
            "## Attention Decision Tree",
            "Flash attention requires ALL: head_dim>=64, head_dim%32==0, head_dim<=256 (LDS limit), seq_len%128==0",
            "- Constraints met -> MUST use `build_flash_attn_func_module(num_heads=H, head_dim=D, causal=True, dtype_str='f16')`",
            "- head_dim not %32 -> pad Q/K/V to next multiple of 32, flash attn, slice back",
            "- seq_len not %128 -> pad along seq dim to next multiple of 128, flash attn, slice back",
            "- head_dim>256 or constraints unmet -> `torch.bmm` for Q@K^T and attn@V + FlyDSL softmax",
            "- num_heads is baked in at build time, NOT passed at launch. Q/K/V layout: (B, S, H, D).",
            "",
            "## Attention Sources (extract Q/K/V from these)",
            "- `nn.MultiheadAttention`: extract `in_proj_weight`/`in_proj_bias` in build_model, split into Q/K/V projections, use preshuffle GEMM + flash attn",
            "- `nn.TransformerEncoderLayer`: contains MultiheadAttention + FFN. Extract all weights in build_model.",
            "- Manual Q/K/V via `nn.Linear`: extract each weight, preshuffle, project with GEMM, reshape to (B, S, H, D)",
            "- NEVER use `torch.bmm` for Q@K^T when flash attention constraints are met — flash is 5-10x faster",
        ])

    if "reductions" in categories:
        sections.extend([
            "",
            "## Reductions",
            "- Softmax/LayerNorm/RMSNorm: use pre-built modules (see table above)",
            "- Manual sum/mean: @flyc.kernel with block reduction via wave shuffle, compute in fp32",
        ])

    if "conv_pool_bn" in categories:
        sections.extend([
            "",
            "## Conv/Pool/BN",
            "- Conv2d: `F.unfold` (im2col) + preshuffle GEMM (cast patches to fp16). Weight preshuffled once.",
            "- MaxPool2d: custom @flyc.kernel with `arith.maximumf` over window elements",
            "- BatchNorm2d (training): TWO custom @flyc.kernels — stats + params. Copy-paste reference with usage: `cat $(find /data -maxdepth 2 -name bn_kernels_reference.py -print -quit)` (READ THIS FIRST for any BN kernel). DO NOT use `torch.sqrt`, `.rsqrt()`, `.mean()`, `.var()`, `torch.mean`, or `torch.var` in Python — ALL compute ops MUST be inside `@flyc.kernel`.",
        ])

    if "memory" in categories:
        sections.extend([
            "",
            "## Memory-Movement (copy / cast / scatter / index_put)",
            "These ops do NO math \u2014 cost is launch latency (small tensors) or bandwidth (large). PyTorch memcpy/scatter is already tuned, so the ONLY wins are (a) fewer kernel launches and (b) coalesced access. Aim to match or modestly beat torch; never regress to 0.2x.",
            "RULE 1 — MANDATORY maximal fusion: collapse ALL data movement into the FEWEST kernel launches. Combine every independent copy/cast/scatter into ONE @flyc.kernel launch per element-WIDTH (16/32/64-bit), tiling per width; a single int/long tensor must NOT force an extra launch. FOLD dtype casts into the SAME kernel that does the scatter/copy (cast-on-store in registers) — never emit a separate cast pass. TARGET: for index_put spanning K dtype-widths, emit AT MOST K launches total (here <=3), NEVER one launch per (tensor,index). Each extra launch is pure host overhead on this launch-bound workload, so a per-case launch pattern is a FAILURE.",
            "RULE 2 \u2014 Amortize launch overhead via the cached CallState fast-path (small tensors are LAUNCH-bound, not bandwidth-bound): the per-call host cost (jit arg binding + driver dispatch + Python) dominates a sub-0.1ms kernel. Warm the @flyc.jit fn ONCE, grab its compiled CallState, then call that directly every step to skip re-binding. Bake dims as fx.Constexpr so grid/block are fixed (no per-call recompute).",
            "RULE 2a \u2014 Do NOT use CUDA/HIP graphs: `torch.cuda.CUDAGraph`, `torch.cuda.graph(...)` and `.replay()` are BANNED. Achieve speed via a single fused launch + cached CallState only, NOT by capturing/replaying a graph.",
            "```python",
            "# cached CallState fast-path - skips per-call jit binding (NO graphs)",
            "jitfn(*args, stream=stream)                        # warm up: compile+bind once",
            "cs = next(iter(jitfn._call_state_cache.values()))",
            "cs(args + (fx.Stream(stream),))                    # hot path: direct call",
            "```",
            "RULE 2b \u2014 Pointer stability: the cached CallState binds to the EXACT device pointers in the args tuple each call. If PyTorch reallocates an output (e.g. torch.empty_like each call), re-point the views before dispatch, else you read/write STALE memory. Prefer persistent out buffers.",
            "RULE 3 \u2014 Scatter / index_put (`dst[:, idx] = src`, `dst[idx] = src`): write whole CONTIGUOUS rows per index (one row = one coalesced block). Precompute flat params and launch ONE row-copy kernel per case; do NOT route heterogeneous cases through a generic dim-strided scatter helper (uncoalesced access on large tables \u2192 5-10x slower).",
            "RULE 3a \u2014 index_put MUST hit bandwidth, not parity: build the FULL row-coalesced single-launch kernel (RULE 3) AND wrap it in the cached CallState fast-path with PERSISTENT output buffers. A minimal scatter that only matches torch (~1x) is a FAILURE \u2014 target multiple-x (torch index_put is poorly tuned).",
            "```python",
            "# row-scatter params for dst[:, idx] = src",
            "R = dst.shape[1]; inner = 1",
            "for sdim in dst.shape[2:]: inner *= sdim",
            "nidx = idx.shape[0]; nrows = (src.numel() // (nidx * inner)) * nidx",
            "rowstride = R * inner   # one coalesced copy of nrows*inner elems",
            "```",
            "RULE 4 \u2014 bitcopy: pure copies/casts just move bytes; treat bf16/fp16 as i16, long as i64. Use `fx.copy_atom_call` with 128-bit vectors (vec=8 for 16-bit, vec=2 for 64-bit) for peak bandwidth.",
        ])
    return "\n".join(sections)


def load_translation_kb(
    pair: TranslationPair,
    categories: list[str],
    flydsl_repo: Path | None = None,
) -> str:
    """Load KB content for translation agent prompt injection.

    Controlled by ``GEAK_KB_MODE`` env var (default: ``condensed``):
    - ``condensed``: compact cheat sheet (~5K)
    - ``medium``: kernel authoring guide with activation recipes (~10K)
    - ``full``: full docs from skill directory (35-80K)

    For backwards compat, ``GEAK_CONDENSED_KB=1`` maps to ``condensed``.

    Full mode loads two tiers:

    1. **FlyDSL reference** (API, patterns, kernels):
       - Default: from ``skills/pytorch2flydsl-translation/docs/``
       - With ``flydsl_repo``: from FlyDSL repo ``docs/`` directory

    2. **Translation content** (always from skill docs):
       - Translation guide (PyTorch op mapping, structural patterns, pitfalls)
       - Category-specific guides (reductions, GEMM, attention)
    """
    if _KB_MODE == "condensed":
        return _build_condensed_kb(categories)
    if _KB_MODE == "medium":
        return _build_medium_kb(categories)

    kb_root = Path(__file__).resolve().parents[3] / "skills" / "pytorch2flydsl-translation" / "docs"
    native_pure_root = kb_root / "native-pure"
    native_root = kb_root / "native"
    sections: list[str] = []

    def _resolve_kb_path(filename: str) -> Path:
        """Prefer native-pure/ or native/ version based on env vars."""
        if _native_pure_mode:
            pure_path = native_pure_root / filename
            if pure_path.exists():
                return pure_path
        if _native_mode:
            native_path = native_root / filename
            if native_path.exists():
                return native_path
        return kb_root / filename

    if flydsl_repo:
        for doc_path in _FLYDSL_REPO_DOCS:
            full_path = flydsl_repo / doc_path
            if full_path.exists():
                sections.append(full_path.read_text())
    else:
        for f in pair.kb_base_files:
            path = _resolve_kb_path(f)
            if path.exists():
                sections.append(_strip_frontmatter(path.read_text()))
            else:
                logger.warning("KB base file not found: %s", path)

    for f in pair.kb_translation_files:
        path = _resolve_kb_path(f)
        if path.exists():
            sections.append(_strip_frontmatter(path.read_text()))
        else:
            logger.warning("KB translation file not found: %s", path)

    for cat in categories:
        if cat in pair.kb_category_files:
            path = _resolve_kb_path(pair.kb_category_files[cat])
            if path.exists():
                sections.append(_strip_frontmatter(path.read_text()))

    return "\n\n---\n\n".join(sections)


# ---------------------------------------------------------------------------
# Registry: built-in pairs
# ---------------------------------------------------------------------------

_native_mode = os.environ.get("GEAK_NATIVE_PATTERN", "") == "1"
_native_pure_mode = os.environ.get("GEAK_NATIVE_PURE", "") == "1"

if _native_pure_mode:
    _config_name = "mini_kernel_pytorch_to_flydsl_native_pure"
elif _native_mode:
    _config_name = "mini_kernel_pytorch_to_flydsl_native"
else:
    _config_name = "mini_kernel_pytorch_to_flydsl"

_PYTORCH_TO_FLYDSL = TranslationPair(
    source="pytorch",
    target="flydsl",
    detect_source=_detect_pytorch_module,
    config_name=_config_name,
    harness_config_name="mini_unit_test_agent_pytorch_translation",
    harness_candidate_flag="--flydsl-kernel",
    candidate_filename_fn=lambda stem: f"{stem}_flydsl.py",
    kb_base_files=["flydsl_translation_api_reference.md"],
    kb_translation_files=(
        ["flydsl_translation_guide.md", "flydsl_translation_self_review.md", "flydsl_translation_im2col_pad.md"]
        if _native_pure_mode
        else ["flydsl_translation_guide.md", "flydsl_translation_self_review.md"]
    ),
    kb_category_files={
        "gemm": "flydsl_translation_gemm.md",
        "reductions": "flydsl_translation_reductions.md",
        "attention": "flydsl_translation_attention.md",
        "conv_pool_bn": "flydsl_translation_conv_pool_bn.md",
    },
    env_setup=_flydsl_env_setup,
    max_attempts=3,
)


class TranslationRegistry:
    """Registry of supported translation pairs."""

    def __init__(self) -> None:
        self._pairs: list[TranslationPair] = [_PYTORCH_TO_FLYDSL]

    def detect(
        self,
        kernel_path: Path,
        target_language: str | None = None,
    ) -> TranslationPair | None:
        """Find matching pair for *kernel_path*.

        If *target_language* is given, only pairs matching that target are
        considered.  Returns ``None`` if no pair matches.
        """
        for pair in self._pairs:
            if not pair.supported:
                continue
            if target_language and pair.target != target_language:
                continue
            if pair.detect_source(kernel_path):
                return pair
        return None

    def get_pair(self, source: str, target: str) -> TranslationPair | None:
        """Direct lookup by source/target names."""
        for pair in self._pairs:
            if pair.source == source and pair.target == target:
                return pair
        return None

    def register(self, pair: TranslationPair) -> None:
        """Register a new translation pair."""
        self._pairs.append(pair)


REGISTRY = TranslationRegistry()
