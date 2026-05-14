---
name: flash-mla-optimization
description: Use when optimizing FlashMLA sparse attention Triton kernels (prefill and decode) for MLA (Multi-head Latent Attention) on AMD MI355X GPUs. Covers autotuning, kernel fusion, FP8 dequantization, split-K, BF16 mixed precision, and in-kernel gather optimizations.
---

# FlashMLA Sparse Attention Triton Kernel Optimization

This skill provides step-by-step optimization roadmaps for MLA (Multi-head Latent Attention) sparse attention Triton kernels targeting AMD MI355X (CDNA4, 256 CUs, 8 TB/s bandwidth).

## Scope

Two kernel families are covered:

| Kernel | File to Optimize | Original (reference) | Description |
|--------|-----------------|---------------------|-------------|
| **Prefill** | `tests/triton_mla_kernels_optimized.py` | `tests/triton_mla_kernels.py` → `triton_sparse_attn_fwd` | Forward pass attention for prefill phase |
| **Decode** | `tests/triton_mla_kernels.py` → `triton_sparse_attn_decode` | same file | Token-by-token attention for decode phase |

Both kernels support two model configurations:

| | MODEL1 (d_qk=512) | V3.2 (d_qk=576) |
|---|---|---|
| d_nope | 448 | 512 |
| d_rope | 64 | 64 |
| d_v | 512 | 512 |
| h_q | 64 or 128 | 128 |

## Optimization Guides

Detailed phase-by-phase optimization roadmaps are in the `docs/` subdirectory:

- `docs/optimize-prefill.md` -- 9-phase prefill kernel optimization (in-kernel gather with InvalidMask elimination, d_qk/d_v constexpr, BF16 mixed precision, fused attn_sink, Python-side topk_length, single-accumulator chunked d_qk, stride-based access, fixed optimal config)
- `docs/optimize-decode.md` -- 17-phase decode kernel optimization (autotuning, fused post-processing, BF16/FP8, fused gather+dequant+attention, split-K, grid swap, buffer pool, AMD buffer_ops safety)

## Design Principles

1. **Python handles preprocessing, kernel handles compute** — do one-time masking (e.g., topk_length → set indices to -1) in Python, not in the kernel
2. **Compile-time over runtime** — declare `d_qk`, `d_v` as `tl.constexpr` for constant folding and loop unrolling
3. **Eliminate intermediate tensors** — no InvalidMask, no GatheredKV; derive validity from indices, load KV directly
4. **Eliminate data copies** — use `tensor.select()` views, pass strides to kernel, never call `.contiguous()` on large tensors
5. **Autotune is a dev tool** — use it to find optimal block sizes, then remove it and hardcode the config for production

## Key Optimization Strategies

### Tier 1: Structural (highest impact)
- **In-kernel gather + eliminate InvalidMask**: Replace Python-side `index_select` with scatter-gather in kernel. Compute validity from raw index values (`idx >= 0 & idx < s_kv`) — do NOT pass a separate InvalidMask tensor
- **Kernel fusion**: Fuse gather + dequantize + attention into a single kernel to eliminate intermediate buffers
- **Split-K parallelism**: Partition topk dimension for large topk values, merge partial results via online softmax
- **Dual-scope fusion**: Process main and extra KV scopes sequentially with shared softmax state

### Tier 2: Precision & Constexpr (high impact)
- **BF16 compute**: Cast P to bf16 before P*V dot product for 2x tensor core throughput
- **d_qk/d_v as tl.constexpr**: Enables compiler constant folding, eliminates dynamic boundary masks, allows single `[BLOCK_M, d_v]` accumulator instead of 4 split accumulators
- **FP8 KV cache**: Gather from FP8 quantized KV cache and dequantize in-kernel, halving memory bandwidth
- **E8M0 scale dequantization**: `scale = exp2(uint8_value - 127.0)`

### Tier 3: Dispatch & Tuning (medium impact)
- **Fixed optimal config**: After benchmarking with autotune, remove autotune and hardcode the winning config (e.g., BLOCK_M=64, BLOCK_N=128, BLOCK_D=128, num_warps=4, num_stages=1)
- **Grid swap**: Reorder thread block assignment for L2 cache locality

### Tier 4: Safety & Robustness
- **AMD buffer_ops guard**: Disable buffer_ops optimization when KV cache > 2GB to prevent int32 overflow
- **int64 pointer arithmetic**: Prevent pointer overflow for large tensors
- **NaN clamping**: Handle NaN in FP8 dequantization path
- **Robust wrapper**: Support 2D/3D KV input, guard attn_sink dtype, dynamic BLOCK_M for small h_q

## Verification

After each optimization phase, run the test suites:

```bash
# Prefill
cd tests
python test_flash_mla_sparse_prefill_triton_v1.py correctness
python test_flash_mla_sparse_prefill_triton_v1.py perf

# Decode
python test_flash_mla_sparse_decoding.py correctness
python test_flash_mla_sparse_decoding.py perf
```

## Key Constants

| Constant | Value | Usage |
|----------|-------|-------|
| `LOG2E` | 1.4426950408889634 | `exp2(x * LOG2E)` replaces `exp(x)` |
| `MODEL1_D_QK` | 512 | MODEL1 dispatch trigger |
| `V32_D_QK` | 576 | V3.2 dispatch trigger |
| `BF16_MAX` | 65504.0 | Dequant clamp range |
| `BUFFER_OPS_DISABLE_THRESHOLD` | 2GB | AMD buffer_ops guard |

## Key Files

- Prefill kernel (to optimize): `tests/triton_mla_kernels_optimized.py` → `triton_sparse_attn_fwd_optimized()`
- Original kernels (prefill+decode): `tests/triton_mla_kernels.py` → `triton_sparse_attn_fwd()`, `triton_sparse_attn_decode()`
- Reference implementations: `tests/ref.py` → `ref_sparse_attn_fwd()`, `ref_sparse_attn_decode()`
- Prefill test: `tests/test_flash_mla_sparse_prefill_triton_v1.py`
- Decode test: `tests/test_flash_mla_sparse_decoding.py`
- Test library: `tests/lib.py`
