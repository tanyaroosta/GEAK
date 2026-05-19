---
name: pytorch2flydsl-translation
description: Use when translating PyTorch GPU kernels to FlyDSL. Provides API reference, translation guides, and strategy for mapping PyTorch ops to FlyDSL equivalents.
---

# PyTorch to FlyDSL Translation Skill

Translate PyTorch GPU kernels to FlyDSL for AMD GPUs. Your goal: **maximize performance by using FlyDSL primitives wherever they outperform PyTorch**, while keeping the code correct.

## Core Principle

FlyDSL primitives beat PyTorch when they avoid overhead (kernel launch, memory allocation) or fuse operations. Use FlyDSL for:
- **Weight matmuls** — preshuffle GEMM avoids cuBLAS dispatch and enables data-layout optimization
- **Softmax, LayerNorm, RMSNorm** — pre-built FlyDSL modules are faster than PyTorch
- **Element-wise + fused ops** — custom `@flyc.kernel` avoids multiple kernel launches
- **Flash attention** — fused SDPA kernel is 5-10x faster than decomposed

Keep PyTorch for operations where FlyDSL has no advantage or no primitive:
- **Batched activation×activation matmul** (`torch.bmm`) — FlyDSL has no batched GEMM; `torch.bmm` dispatches a single rocBLAS strided batched call, which is efficient
- **Structural ops** — reshaping, indexing, tensor creation, type casting

## Available FlyDSL Primitives

### Weight Matmul: preshuffle GEMM

For any `nn.Linear`, `F.linear`, or `x @ weight` where one operand is a fixed weight:

1. Extract weight in `build_model()` / `__init__()`
2. Preshuffle: `W_ps = shuffle_weight(W.contiguous(), layout=(16, 16))`
3. Compile: `compile_preshuffle_gemm_a8(M=0, N=out, K=inp, tile_m=64, tile_n=128, tile_k=128, in_dtype="fp16", out_dtype="fp16", lds_stage=2)`
4. In forward: `fn(out.view(-1), x.view(-1), W_ps.view(-1), empty_scale, empty_scale, M, N, stream=stream)`

Scales for fp16: `torch.empty(0, device=dev, dtype=torch.float32)`. All tensor args must be `.view(-1)`.

### Attention / SDPA

**First choice: flash attention** — when head_dim ≤ 256, head_dim ≥ 64, head_dim % 32 == 0, seq_len % 128 == 0:
```python
fn = build_flash_attn_func_module(num_heads=H, head_dim=D, causal=True, dtype_str="f16")
fn(Q.view(-1), K.view(-1), V.view(-1), O.view(-1), batch_size, seq_len, stream=stream)
```
Layout: BSHD (batch, seq, heads, head_dim). num_heads baked in at build time.

**Fallback: torch.bmm + FlyDSL softmax** — when flash attention can't be used (e.g., head_dim > 256 overflows LDS):
```python
scores = torch.bmm(Q_r, K_r.transpose(1, 2)) * scale
softmax_fn(scores_2d, attn_2d, BH * S, stream=stream)
out = torch.bmm(attn, V_r)
```
This is correct and fast. Do NOT try per-head GEMM loops — they are 10-50x slower.

### Pre-built Modules

| Op | Builder | Call signature |
|---|---|---|
| Softmax | `build_softmax_module(M, N, dtype_str)` | `fn(input, output, M, stream=stream)` |
| LayerNorm | `build_layernorm_module(M, N, dtype_str)` | `fn(input, gamma, beta, output, M, stream=stream)` |
| RMSNorm | `build_rmsnorm_module(M, N, dtype_str)` | `fn(input, gamma, output, M, stream=stream)` |

### Custom Kernels: @flyc.kernel

For element-wise ops (relu, sigmoid, tanh, gelu, silu, clamp, add, mul, etc.) and reductions (sum, mean), write custom FlyDSL kernels. These avoid separate PyTorch kernel launches and can fuse multiple ops.

Pattern: use layout algebra with BLOCK_DIM=256, VEC_WIDTH=8 for vectorized element-wise ops. See docs for full template.

**Fuse when possible**: if the model does `relu(x + bias)`, write one kernel that does both add and relu, not two separate kernels.

### Conv2d, BatchNorm2d, MaxPool2d

These require more involved translations:
- **Conv2d** → im2col via `F.unfold` (acceptable as data layout) + preshuffle GEMM
- **BatchNorm2d** → custom `@flyc.kernel` computing mean/var in fp32
- **MaxPool2d** → custom `@flyc.kernel` with sliding window

These are worth translating — they avoid PyTorch's kernel launch overhead and enable fusion with adjacent ops.

## Performance Tips

- **Fuse adjacent element-wise ops** into a single `@flyc.kernel` instead of separate kernels
- **Preshuffle weights in build_model()**, not in forward() — amortize the cost
- **Use FlyDSL softmax** even when using `torch.bmm` for matmuls — it's faster than `F.softmax`
- **Avoid Python for-loops** over batch or head dimensions calling kernels — restructure as batched operations
- **Tile sizes**: tile_m=64, tile_n=128, tile_k=128 is a solid default for preshuffle GEMM. For small dimensions (< 128), reduce the corresponding tile size to match.

## Reference Documentation

The `docs/` subdirectory contains detailed API references and translation guides:

- `flydsl_translation_api_reference.md` — FlyDSL compiler API, expression types, kernel patterns
- `flydsl_translation_guide.md` — PyTorch op mapping, structural patterns, common pitfalls
- `flydsl_translation_gemm.md` — GEMM/Linear translation with preshuffle_gemm
- `flydsl_translation_attention.md` — Attention/SDPA translation with flash_attn
- `flydsl_translation_reductions.md` — Reduction ops (sum, mean, softmax, layernorm)
- `flydsl_translation_performance.md` — Performance anti-patterns and optimization checklist
