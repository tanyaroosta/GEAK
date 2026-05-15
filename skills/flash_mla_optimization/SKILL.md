---
name: flash-mla-optimization
description: Use when optimizing FlashMLA sparse attention Triton kernels (prefill and decode) for MLA (Multi-head Latent Attention) on AMD MI355X GPUs. Covers autotuning, kernel fusion, FP8 dequantization, split-K, BF16 mixed precision, and in-kernel gather optimizations.
---

# FlashMLA Sparse Attention Triton Kernel Optimization

This skill provides optimization roadmaps for MLA (Multi-head Latent Attention) sparse attention Triton kernels targeting AMD MI355X (CDNA4, 256 CUs, 8 TB/s bandwidth).

## Scope

Two kernel families are covered:

| Kernel | Description |
|--------|-------------|
| **Prefill** | Forward pass attention for prefill phase |
| **Decode** | Token-by-token attention for decode phase |

Both kernels support two model configurations:

| | MODEL1 (d_qk=512) | V3.2 (d_qk=576) |
|---|---|---|
| d_nope | 448 | 512 |
| d_rope | 64 | 64 |
| d_v | 512 | 512 |
| h_q | 64 or 128 | 128 |

## Optimization Guides

**Before implementing any optimization, read the corresponding doc for the detailed phase-by-phase roadmap:**

- **Prefill**: `docs/optimize-prefill.md` -- 9-phase optimization roadmap
- **Decode**: `docs/optimize-decode.md` -- 17-phase optimization roadmap

These docs contain the exact implementation steps, code patterns, and phase ordering for each kernel. Always refer to them for specifics.

## Design Principles

1. **Python handles preprocessing, kernel handles compute** -- do one-time masking (e.g., topk_length -> set indices to -1) in Python, not in the kernel
2. **Compile-time over runtime** -- declare `d_qk`, `d_v` as `tl.constexpr` for constant folding and loop unrolling
3. **Eliminate intermediate tensors** -- no InvalidMask, no GatheredKV; derive validity from indices, load KV directly
4. **Eliminate data copies** -- use views and strides, never call `.contiguous()` on large tensors
5. **Autotune is a dev tool** -- use it to find optimal block sizes, then remove it and hardcode the config for production

## Key Optimization Strategies

### Tier 1: Structural (highest impact)
- **In-kernel gather + eliminate InvalidMask**: Replace Python-side `index_select` with scatter-gather in kernel; compute validity from raw index values instead of passing a separate mask tensor
- **Kernel fusion**: Fuse gather + dequantize + attention into a single kernel to eliminate intermediate buffers
- **Split-K parallelism**: Partition topk dimension for large topk values, merge partial results via online softmax
- **Dual-scope fusion**: Process main and extra KV scopes sequentially with shared softmax state

### Tier 2: Precision & Constexpr (high impact)
- **BF16 compute**: Cast P to bf16 before P*V dot product for 2x tensor core throughput
- **d_qk/d_v as tl.constexpr**: Enables constant folding, eliminates dynamic boundary masks
- **FP8 KV cache**: Gather from FP8 quantized KV cache and dequantize in-kernel, halving memory bandwidth

### Tier 3: Dispatch & Tuning (medium impact)
- **Fixed optimal config**: After benchmarking with autotune, hardcode the winning config
- **Grid swap**: Reorder thread block assignment for L2 cache locality

### Tier 4: Safety & Robustness
- **AMD buffer_ops guard**: Disable buffer_ops optimization when KV cache > 2GB to prevent int32 overflow
- **int64 pointer arithmetic**: Prevent pointer overflow for large tensors
- **NaN clamping**: Handle NaN in FP8 dequantization path
