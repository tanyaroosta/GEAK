---
layer: "flydsl"
category: "translation"
tags: ["flydsl", "pytorch", "translation", "guide", "op-mapping"]
last_updated: 2026-04-08
---

# PyTorch to FlyDSL Translation Guide

## Overview

Translate PyTorch `nn.Module` kernels to FlyDSL using the real `flydsl.compiler`
and `flydsl.expr` API. The translated code must use `@flyc.kernel` / `@flyc.jit`
and export bare functions: `build_model()` and `forward()`.

Do NOT use `class Model(nn.Module)` — use the bare function pattern instead.

## Translation Output Format

The translated output must export these four functions:

- `build_model(*init_args)` → dict of compiled launchers + preprocessed weights
- `forward(model_state, *inputs)` → output tensor(s)
- `get_inputs()` → list of runtime input tensors
- `get_init_inputs()` → list of build-time arguments

`build_model()` is called once. `forward()` is called repeatedly.

## Key Principle: FlyDSL Uses Layout Algebra

Unlike CUDA/Triton where you use `input[idx]`, FlyDSL uses layout algebra:
1. **Partition** tensors with `fx.logical_divide(tensor, layout)`
2. **Select** tiles with `fx.slice(tensor, (None, index))`
3. **Copy** data through copy atoms between global memory and registers
4. **Compute** on register-resident vector values
5. **Store** results back through copy atoms

## Step 1: Analyze the PyTorch Kernel

Identify the computational pattern:
1. **Element-wise**: Each output depends only on corresponding input(s) → custom `@flyc.kernel`
2. **Reduction**: Output has fewer elements (sum, mean, softmax) → manual reduction or pre-built kernel
3. **GEMM/Linear**: Matrix multiplication → `compile_preshuffle_gemm_a8` + `shuffle_weight`
4. **Normalization**: LayerNorm, RMSNorm → `build_layernorm_module` / `build_rmsnorm_module`
5. **Convolution**: Conv2d → im2col (`F.unfold`) + `compile_preshuffle_gemm_a8` (fp16 cast)

## Step 2: Choose Translation Strategy

**Always prefer FlyDSL over PyTorch.** Replace ALL PyTorch compute modules
with FlyDSL-native patterns using raw tensors and pre-built FlyDSL kernels.

### Replacing nn.Linear with FlyDSL GEMM

1. Create weight and bias tensors in `build_model()`
2. Preshuffle weight once with `shuffle_weight(w, layout=(16, 16))`
3. Compile GEMM with `compile_preshuffle_gemm_a8(...)`
4. Optionally pre-compile with `flyc.compile(launch_fn, *sample_args)`
5. Store compiled launcher and weights in state dict
6. Call the compiled launcher in `forward()`

### Replacing nn.Conv2d with im2col + FlyDSL GEMM

1. Create conv weight tensor in `build_model()`, reshape to `(out_ch, in_ch * kH * kW)`
2. Preshuffle and compile GEMM once
3. In `forward()`: custom im2col `@flyc.kernel` (NOT F.unfold) produces columns matrix, fold batch into M, call GEMM
4. Reshape output back to `[N, out_ch, H_out, W_out]`

See `flydsl_translation_im2col_pad.md` for the custom im2col kernel and
`flydsl_translation_conv_pool_bn.md` for the full Conv2d pattern.

### Pre-built FlyDSL kernels

- **GEMM**: `compile_preshuffle_gemm_a8` — replaces `nn.Linear`, `torch.matmul`, `F.linear`
- **Flash Attention**: `build_flash_attn_func_module` — replaces `F.scaled_dot_product_attention`
- **Softmax**: `build_softmax_module`
- **LayerNorm/RMSNorm**: `build_layernorm_module` / `build_rmsnorm_module`

### Custom FlyDSL kernels

Write `@flyc.kernel` + `@flyc.jit` with layout algebra for element-wise ops
and simple reductions.

### Acceptable PyTorch usage (minimal structural only)

- Tensor creation: `torch.randn`, `torch.empty`, `torch.zeros` with `device="cuda"`
- Tensor manipulation: `.reshape()`, `.view()`, `.permute()`, `.contiguous()`, `.half()`

Do NOT use `F.unfold` or `F.pad` — write custom `@flyc.kernel` replacements instead
(see `flydsl_translation_im2col_pad.md`).

ALL computation must use FlyDSL. No `torch.mm`, `torch.bmm`, `F.batch_norm`,
`F.conv2d`, `F.scaled_dot_product_attention`, `F.max_pool2d`, `F.unfold`, `F.pad`,
or any other PyTorch op.

## Step 3: Element-wise Translation (Complete Example)

### ReLU Translation

**PyTorch:**
```python
class Model(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x)

def get_inputs():
    return [torch.randn(16, 16384).cuda()]

def get_init_inputs():
    return []
```

**FlyDSL (bare function pattern):**
```python
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, vector
from flydsl.expr.typing import T, Int32

BLOCK_DIM = 256
VEC_WIDTH = 4

@flyc.kernel
def relu_kernel(
    Input: fx.Tensor,
    Output: fx.Tensor,
    block_dim: fx.Constexpr[int],
    vec_width: fx.Constexpr[int],
):
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    tile_elems = block_dim * vec_width

    tI = fx.logical_divide(Input, fx.make_layout(tile_elems, 1))
    tO = fx.logical_divide(Output, fx.make_layout(tile_elems, 1))
    tI = fx.slice(tI, (None, bid))
    tO = fx.slice(tO, (None, bid))

    tI = fx.logical_divide(tI, fx.make_layout(vec_width, 1))
    tO = fx.logical_divide(tO, fx.make_layout(vec_width, 1))

    copy_bits = vec_width * 32
    RegTy = fx.MemRefType.get(T.f32(), fx.LayoutType.get(vec_width, 1),
                               fx.AddressSpace.Register)
    reg_layout = fx.make_layout(vec_width, 1)
    copyAtom = fx.make_copy_atom(fx.UniversalCopy(copy_bits), fx.Float32)

    rI = fx.memref_alloca(RegTy, reg_layout)
    rO = fx.memref_alloca(RegTy, reg_layout)

    fx.copy_atom_call(copyAtom, fx.slice(tI, (None, tid)), rI)

    vI = fx.memref_load_vec(rI)
    zero_vec = vector.broadcast(T.vec(vec_width, T.f32()), arith.constant(0.0, type=T.f32()))
    vO = fx.arith.maximumf(vI, zero_vec)

    fx.memref_store_vec(vO, rO)
    fx.copy_atom_call(copyAtom, rO, fx.slice(tO, (None, tid)))


@flyc.jit
def relu_launch(
    Input: fx.Tensor,
    Output: fx.Tensor,
    n: fx.Int32,
    const_n: fx.Constexpr[int],
    block_dim: fx.Constexpr[int],
    vec_width: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    tile_elems = block_dim * vec_width
    grid_x = (n + tile_elems - 1) // tile_elems
    relu_kernel(Input, Output, block_dim, vec_width).launch(
        grid=(grid_x, 1, 1), block=(block_dim, 1, 1), stream=stream,
    )


def build_model():
    return {}

def forward(state, x):
    output = torch.empty_like(x)
    n = x.numel()
    tX = flyc.from_dlpack(x).mark_layout_dynamic(leading_dim=0, divisibility=VEC_WIDTH)
    relu_launch(tX, output, n, n, BLOCK_DIM, VEC_WIDTH,
                stream=torch.cuda.current_stream())
    return output


def get_inputs():
    return [torch.randn(16, 16384).cuda()]

def get_init_inputs():
    return []
```

### Swish (x * sigmoid(x)) Translation

For sigmoid, use: `1 / (1 + exp2(-x * log2(e)))`.
FlyDSL provides `rocdl.exp2` for fast hardware exp2.

```python
from flydsl.expr import rocdl

# Inside kernel, after loading vI:
LOG2E = 1.4426950408889634
c_log2e = arith.constant(LOG2E, type=T.f32())
c_one = arith.constant(1.0, type=T.f32())

# For vector operations, broadcast constants:
log2e_vec = vector.broadcast(vec_type, c_log2e)
one_vec = vector.broadcast(vec_type, c_one)

neg_x = fx.arith.negf(vI)
neg_x_log2e = fx.arith.mulf(neg_x, log2e_vec)
# exp2 operates element-wise on vectors via ArithValue.exp2
exp_neg_x = neg_x_log2e.exp2()
denom = fx.arith.addf(one_vec, exp_neg_x)
sigmoid = fx.arith.divf(one_vec, denom)
swish = fx.arith.mulf(vI, sigmoid)
```

## Step 4: Using Pre-built Kernels

For operations with pre-built FlyDSL kernels, use the builder API:

### Softmax Example

```python
from kernels.softmax_kernel import build_softmax_module

def build_model(dim):
    return {"dim": dim, "_softmax": None}

def forward(state, x):
    M, N = x.shape[0], x.shape[1]
    if state["_softmax"] is None:
        state["_softmax"] = build_softmax_module(M, N, dtype_str="f32")
    output = torch.empty_like(x)
    state["_softmax"](x, output, M, stream=torch.cuda.current_stream())
    return output
```

### GEMM / Linear Layer

```python
from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8
from tests.utils import shuffle_weight

def build_model(in_features, out_features):
    weight = torch.randn(out_features, in_features, dtype=torch.float16, device="cuda")
    bias = torch.randn(out_features, dtype=torch.float16, device="cuda")
    w_shuffled = shuffle_weight(weight.contiguous(), layout=(16, 16))
    gemm_fn = compile_preshuffle_gemm_a8(
        M=0, N=out_features, K=in_features,
        tile_m=64, tile_n=128, tile_k=128,
        in_dtype="fp16", out_dtype="fp16", lds_stage=2,
    )
    return {"gemm_fn": gemm_fn, "w_shuffled": w_shuffled, "bias": bias,
            "out_features": out_features}

def forward(state, x):
    x = x.half()
    M = x.shape[0]
    N = state["out_features"]
    output = torch.empty(M, N, device=x.device, dtype=torch.float16)
    scale = torch.empty(0, device=x.device, dtype=torch.float32)
    state["gemm_fn"](
        output.view(-1), x.contiguous().view(-1),
        state["w_shuffled"].view(-1), scale, scale, state["bias"], M, N,
        torch.cuda.current_stream(),
    )
    return output
```

### Flash Attention

```python
from kernels.flash_attn_func import build_flash_attn_func_module

def build_model(num_heads, head_dim):
    flash_fn = build_flash_attn_func_module(
        num_heads=num_heads, head_dim=head_dim,
        causal=True, dtype_str="f16",
    )
    return {"flash_fn": flash_fn}

def forward(state, q, k, v):
    B, S, H, D = q.shape
    output = torch.empty_like(q)
    state["flash_fn"](
        q.contiguous().view(-1), k.contiguous().view(-1),
        v.contiguous().view(-1), output.view(-1),
        B, S,
        stream=torch.cuda.current_stream(),
    )
    return output
```

## Step 5: Hybrid Translation for Complex Models

For L2/L3 kernels with multiple operation types, compose FlyDSL kernels:

```python
import torch
from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8
from tests.utils import shuffle_weight

def build_model(in_ch, out_ch, kernel_size):
    K = in_ch * kernel_size * kernel_size
    conv_weight = torch.randn(out_ch, K, dtype=torch.float16, device="cuda")
    conv_bias = torch.randn(out_ch, dtype=torch.float16, device="cuda")
    w_shuffled = shuffle_weight(conv_weight.contiguous(), layout=(16, 16))
    conv_gemm = compile_preshuffle_gemm_a8(
        M=0, N=out_ch, K=K, tile_m=64, tile_n=128, tile_k=128,
        in_dtype="fp16", out_dtype="fp16", lds_stage=2)
    return {"conv_gemm": conv_gemm, "w_shuffled": w_shuffled,
            "conv_bias": conv_bias, "kernel_size": kernel_size}

def forward(state, x):
    # Use custom im2col @flyc.kernel instead of F.unfold
    # See flydsl_translation_im2col_pad.md for im2col_launch
    # ... im2col_launch to get cols, then GEMM, reshape to NCHW ...
    return out
```

## Common Pitfalls

1. **Wrong import**: Use `import flydsl.compiler as flyc` NOT `import flycompute as flyc`
2. **Missing layout algebra**: FlyDSL doesn't support `tensor[idx]` — use `fx.logical_divide` + `fx.slice` + copy atoms
3. **Forgetting `fx.Constexpr`**: Tile sizes and vec widths must be `fx.Constexpr[int]`
4. **Wrong copy atom size**: `fx.UniversalCopy(bits)` where bits = vec_width * element_bits (e.g., 4 * 32 = 128 for 4 float32)
5. **Missing `from_dlpack`**: For vectorized kernels, wrap input with `flyc.from_dlpack(x).mark_layout_dynamic(leading_dim=0, divisibility=vec_width)`
6. **N not aligned to tile**: If tensor size isn't a multiple of `block_dim * vec_width`, either pad or use the scalar path
7. **Forgetting stream**: Always pass `stream=torch.cuda.current_stream()` to `@flyc.jit` launchers
8. **No Triton/CUDA**: Do NOT use Triton or CUDA. Only use `flydsl.compiler` and `flydsl.expr`.
9. **Using nn.Module**: Do NOT wrap in `class Model(nn.Module)` — use `build_model()` + `forward()` functions

## Decision Tree

```
What operation type?
├── Element-wise (relu, sigmoid, tanh, swish, clamp, ...)
│   └── Write custom @flyc.kernel with layout algebra pattern
├── Reduction (sum, mean, max, ...)
│   └── Write custom kernel with wave/block reduce pattern
├── Softmax
│   └── Use build_softmax_module() from kernels.softmax_kernel
├── LayerNorm / RMSNorm
│   └── Use build_layernorm_module() / build_rmsnorm_module()
├── GEMM / Linear / torch.matmul
│   └── Use compile_preshuffle_gemm_a8() — cast to fp16 if needed [NOT torch.matmul / torch.mm]
├── Attention (self-attention, SDPA, Flash)
│   └── Use build_flash_attn_func_module() from kernels.flash_attn_func
│       (fallback to decomposed GEMM+softmax if constraints not met)
├── Conv2d
│   ├── Custom im2col @flyc.kernel (NOT F.unfold) to get patches (B, K_patch, L)
│   ├── Transpose+reshape to (B*L, K_patch) = A matrix
│   ├── Weight (C_out, K_patch) → preshuffle once (fp16 cast)
│   ├── compile_preshuffle_gemm_a8(fp16) → reshape output to NCHW
│   └── Do NOT fall back to torch.mm, F.conv2d, or F.unfold
├── MaxPool2d
│   └── Custom @flyc.kernel with arith.maximumf over window elements
├── BatchNorm2d
│   └── Custom @flyc.kernel (pre-compute scale/shift in build_model, per-channel affine)
└── Complex model (L2/L3)
    └── FlyDSL for ALL ops; Conv2d via im2col+GEMM, MaxPool via custom kernel
```

**IMPORTANT**: Do NOT use ANY PyTorch ops besides tensor creation/reshaping.
No `nn.Linear`, `nn.Conv2d`, `torch.matmul`, `F.linear`, `F.scaled_dot_product_attention`,
`F.batch_norm`, `torch.mm`, `torch.bmm`, `F.conv2d`, `F.max_pool2d`, `F.unfold`, `F.pad`.
Replace ALL with FlyDSL kernels. Do NOT use `nn.Module`. Write custom `@flyc.kernel`
for im2col and padding (see `flydsl_translation_im2col_pad.md`).
