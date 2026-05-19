---
name: pytorch2flydsl-translation
description: Use when translating PyTorch GPU kernels to FlyDSL. Provides API reference, translation guides, and strategy for mapping PyTorch ops to FlyDSL equivalents.
---

# PyTorch to FlyDSL Translation Skill

This skill provides knowledge and strategy for translating PyTorch GPU kernels to FlyDSL, a domain-specific language for AMD GPU kernel programming.

## Weight Extraction Pattern (CRITICAL — do this first)

Every model with `nn.Linear` or `nn.Conv2d` requires weight extraction in `build_model()`:

1. Extract `weight.data` and `bias.data` from each PyTorch module
2. Preshuffle weight matrices: `W_ps = shuffle_weight(W.contiguous(), layout=(16, 16))`
3. Store preshuffled weights as instance attributes (e.g. `self.W_ps`)
4. Delete the original PyTorch module (`del self.linear1`)
5. In `forward()`, use FlyDSL GEMM with the preshuffled weights — never call the original module

This is the #1 most important structural pattern. Without it, the agent falls back to `F.linear` or `nn.Linear(...)` in `forward()`.

## Translation Recipes

Use these exact patterns. Each recipe is a complete solution — follow it verbatim.

### Recipe 1: Weight Matmul (nn.Linear, F.linear, x @ weight)

One operand is a **fixed weight**. Always use preshuffle GEMM.

```python
# In build_model() or __init__:
from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8
from tests.utils import shuffle_weight

W = original_module.weight.data.contiguous()    # (out_features, in_features)
b = original_module.bias.data if original_module.bias is not None else None
self.W_ps = shuffle_weight(W, layout=(16, 16))
self.bias = b
del self.original_module

# Tile sizes: tile_m=64, tile_n=128, tile_k=128 works for most shapes.
# For small N (<128): tile_n=64. For small K (<128): tile_k=64.
self.gemm_fn = compile_preshuffle_gemm_a8(
    M=0, N=out_features, K=in_features,
    tile_m=64, tile_n=128, tile_k=128,
    in_dtype="fp16", out_dtype="fp16", lds_stage=2,
)

# In forward():
stream = torch.cuda.current_stream()
empty_scale = torch.empty(0, device=x.device, dtype=torch.float32)
x_flat = x.view(-1)  # all tensor args MUST be .view(-1)
out = torch.empty(batch, out_features, device=x.device, dtype=torch.float16)
self.gemm_fn(out.view(-1), x_flat, self.W_ps.view(-1),
             empty_scale, empty_scale, batch, out_features, stream=stream)
```

### Recipe 2: Attention / SDPA — Decision Tree

**Step 1: Check if flash attention fits.**

Flash attention requires: head_dim ≥ 64, head_dim % 32 == 0, seq_len % 128 == 0.
**LDS constraint**: head_dim must be ≤ 256 (head_dim=1024 needs 128KB K-tile, MI300X LDS = 64KB).

If ALL constraints are met → use flash attention:

```python
# In __init__:
from kernels.flash_attn_func import build_flash_attn_func_module

self.flash_fn = build_flash_attn_func_module(
    num_heads=H, head_dim=D, causal=True, dtype_str="f16")

# In forward() — Q/K/V must be BSHD layout (batch, seq, heads, head_dim):
O = torch.empty_like(Q)
self.flash_fn(Q.view(-1), K.view(-1), V.view(-1), O.view(-1),
              batch_size, seq_len, stream=stream)
```

**Step 2: If flash attention does NOT fit** (head_dim > 256 or constraints unmet):

Use `torch.bmm` for the batched activation×activation matmuls + FlyDSL softmax.
This is acceptable — FlyDSL has no batched GEMM primitive.

```python
from kernels.softmax_kernel import build_softmax_module

# In __init__:
BH = batch_size * num_heads
self.softmax_fn = build_softmax_module(BH * S, S, dtype_str="f16")
self.scale = 1.0 / math.sqrt(D)

# In forward():
Q_r = Q.reshape(BH, S, D)
K_r = K.reshape(BH, S, D)
V_r = V.reshape(BH, S, D)

scores = torch.bmm(Q_r, K_r.transpose(1, 2)) * self.scale

scores_2d = scores.reshape(BH * S, S)
attn_2d = torch.empty_like(scores_2d)
self.softmax_fn(scores_2d, attn_2d, BH * S, stream=stream)

out = torch.bmm(attn_2d.reshape(BH, S, S), V_r)
```

**NEVER** use Python for-loops over batch×heads calling GEMM one-at-a-time. This is 10-50x slower.

### Recipe 3: Softmax
```python
from kernels.softmax_kernel import build_softmax_module
fn = build_softmax_module(M, N, dtype_str="f16")
fn(input_2d, output_2d, M, stream=stream)
```

### Recipe 4: LayerNorm
```python
from kernels.layernorm_kernel import build_layernorm_module
fn = build_layernorm_module(M, N, dtype_str="f16")
fn(input, gamma, beta, output, M, stream=stream)
```

### Recipe 5: RMSNorm
```python
from kernels.rmsnorm_kernel import build_rmsnorm_module
fn = build_rmsnorm_module(M, N, dtype_str="f16")
fn(input, gamma, output, M, stream=stream)
```

### Recipe 6: Element-wise Ops (relu, sigmoid, tanh, gelu, etc.)

Write a custom `@flyc.kernel`. Follow this template:

```python
@flyc.kernel
def my_kernel(Input: fx.Tensor, Output: fx.Tensor,
              block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int]):
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    tile_elems = block_dim * vec_width
    tI = fx.logical_divide(Input, fx.make_layout(tile_elems, 1))
    tO = fx.logical_divide(Output, fx.make_layout(tile_elems, 1))
    tI = fx.slice(tI, (None, bid))
    tO = fx.slice(tO, (None, bid))
    tI = fx.logical_divide(tI, fx.make_layout(vec_width, 1))
    tO = fx.logical_divide(tO, fx.make_layout(vec_width, 1))
    copy_bits = vec_width * 16
    RegTy = fx.MemRefType.get(T.f16, fx.LayoutType.get(vec_width, 1), fx.AddressSpace.Register)
    copyAtom = fx.make_copy_atom(fx.UniversalCopy(copy_bits), fx.Float16)
    rI = fx.memref_alloca(RegTy, fx.make_layout(vec_width, 1))
    rO = fx.memref_alloca(RegTy, fx.make_layout(vec_width, 1))
    fx.copy_atom_call(copyAtom, fx.slice(tI, (None, tid)), rI)
    vI = fx.memref_load_vec(rI)
    # === YOUR OP HERE (e.g. relu): ===
    zero = vector.broadcast(T.vec(vec_width, T.f16), arith.constant(0.0, type=T.f16))
    vO = fx.arith.maximumf(vI, zero)
    # =================================
    fx.memref_store_vec(vO, rO)
    fx.copy_atom_call(copyAtom, rO, fx.slice(tO, (None, tid)))
```

Use BLOCK_DIM=256, VEC_WIDTH=8. Grid: `((n + tile_elems - 1) // tile_elems, 1, 1)`.

### Recipe 7: Conv2d → im2col + GEMM
Use `F.unfold` for im2col, then preshuffle GEMM (Recipe 1). `F.unfold` is acceptable as data layout.

### Recipe 8: BatchNorm2d → custom kernel
Write `@flyc.kernel` computing channel mean/var in fp32, then normalize. Extract running_mean/var/weight/bias in `build_model()`.

### Recipe 9: MaxPool2d → custom kernel
Write `@flyc.kernel` with sliding window max. Track indices if needed.

## What's Allowed vs. Banned in forward()

**Goal: zero PyTorch compute ops.** Exception: `torch.bmm` for activation×activation batched matmul when no FlyDSL primitive exists (see Recipe 2, Step 2).

**Always acceptable** (structural, not compute):
`torch.empty`, `.view()`, `.reshape()`, `.transpose()`, `.permute()`, `.contiguous()`, `.to()`, `.half()`, `.float()`, `F.unfold`, `F.pad`, indexing, `torch.no_grad()`

**Always banned** (use Recipes above):
`nn.Linear(...)()`, `F.linear`, `torch.matmul`, `torch.mm`, `torch.addmm`, `F.softmax`, `F.relu`, `torch.sigmoid`, `F.scaled_dot_product_attention`, `F.conv2d`, `F.batch_norm`, `F.max_pool2d`

## MANDATORY: Pre-Submission Self-Review

**Before submitting, use the `flydsl-translation-self-review` skill.** It contains the
full banned-op-to-replacement table and a step-by-step review procedure. Do NOT submit
until you have completed that review.

## Reference Documentation

The `docs/` subdirectory contains detailed API references and translation guides:

- `flydsl_translation_api_reference.md` — FlyDSL compiler API, expression types, kernel patterns
- `flydsl_translation_guide.md` — PyTorch op mapping, structural patterns, common pitfalls
- `flydsl_translation_gemm.md` — GEMM/Linear translation with preshuffle_gemm
- `flydsl_translation_attention.md` — Attention/SDPA translation with flash_attn
- `flydsl_translation_reductions.md` — Reduction ops (sum, mean, softmax, layernorm)
- `flydsl_translation_self_review.md` — **MANDATORY** pre-submission checklist: banned ops, replacements, self-review procedure
- `flydsl_translation_performance.md` — Performance anti-patterns and optimization checklist
