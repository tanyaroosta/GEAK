---
layer: "flydsl"
category: "translation"
tags: ["flydsl", "translation", "conv2d", "maxpool", "batchnorm"]
last_updated: 2026-04-23
---

# FlyDSL Translation: Conv2d, MaxPool2d, BatchNorm2d

## Conv2d via im2col + Preshuffle GEMM (Full Replacement)

Do NOT keep `nn.Conv2d` — replace it entirely with raw tensors, a custom
im2col `@flyc.kernel` (NOT `F.unfold`), and `compile_preshuffle_gemm_a8` for
the GEMM. Use `build_model()` and `forward()` functions — no `nn.Module` wrapper.
See `flydsl_translation_im2col_pad.md` for the im2col kernel.

### Step-by-step Conv2d translation

1. Create conv weight tensor in `build_model()`, reshape to `(out_ch, in_ch * kH * kW)`
2. Preshuffle weight once with `shuffle_weight(w, layout=(16, 16))`
3. Compile GEMM once with `compile_preshuffle_gemm_a8(...)`
4. In `forward()`: custom im2col `@flyc.kernel` (NOT F.unfold) produces `[N, C*kH*kW, L]` columns matrix
5. Fold batch into M dimension: `(B*L, K)` = A matrix for GEMM
6. Call the pre-compiled GEMM launcher
7. Reshape output back to `[N, out_ch, H_out, W_out]`

**Do NOT use `torch.bmm`** — the weight matrix is shared across the batch.
Fold B into M and use a single preshuffle GEMM call.

### Complete Conv2d Example

```python
import torch
from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8
from tests.utils import shuffle_weight

# Import custom im2col kernel (see flydsl_translation_im2col_pad.md for definition)
# im2col_launch, BLOCK_DIM defined there

def build_model(in_channels, out_channels, kernel_size, stride=1, padding=0):
    kH = kW = kernel_size
    K = in_channels * kH * kW

    conv_weight = torch.randn(out_channels, K, dtype=torch.float16, device="cuda")
    conv_bias = torch.randn(out_channels, dtype=torch.float16, device="cuda")

    w_shuffled = shuffle_weight(conv_weight.contiguous(), layout=(16, 16))

    gemm_fn = compile_preshuffle_gemm_a8(
        M=0, N=out_channels, K=K,
        tile_m=64, tile_n=128, tile_k=128,
        in_dtype="fp16", out_dtype="fp16", lds_stage=2,
    )

    return {
        "gemm_fn": gemm_fn, "w_shuffled": w_shuffled,
        "conv_bias": conv_bias, "conv_weight": conv_weight,
        "out_channels": out_channels, "kernel_size": (kH, kW),
        "stride": stride, "padding": padding, "in_channels": in_channels,
    }

def forward(state, x):
    B, C_in, H_in, W_in = x.shape
    kH, kW = state["kernel_size"]
    C_out = state["out_channels"]
    K = state["conv_weight"].shape[1]
    stride = state["stride"]
    padding = state["padding"]

    H_out = (H_in + 2 * padding - kH) // stride + 1
    W_out = (W_in + 2 * padding - kW) // stride + 1
    L = H_out * W_out

    # Step 1: custom im2col @flyc.kernel (NOT F.unfold)
    cols = torch.empty(B, K, L, device=x.device, dtype=x.dtype)
    for b in range(B):
        total = K * L
        im2col_launch(
            x[b].contiguous().view(-1),
            cols[b].contiguous().view(-1),
            total, C_in, H_in, W_in, kH, kW,
            stride, padding, H_out, W_out, BLOCK_DIM,
            stream=torch.cuda.current_stream())

    # Step 2: fold batch into M → (B*L, K)
    patches_2d = cols.transpose(1, 2).reshape(B * L, K).half().contiguous()
    M = B * L

    # Step 3: GEMM
    output = torch.empty(M, C_out, device=x.device, dtype=torch.float16)
    scale = torch.empty(0, device=x.device, dtype=torch.float32)
    state["gemm_fn"](
        output.view(-1), patches_2d.view(-1),
        state["w_shuffled"].view(-1), scale, scale,
        state["conv_bias"], M, C_out, torch.cuda.current_stream(),
    )

    # Step 4: reshape back to NCHW
    return output.reshape(B, H_out, W_out, C_out).permute(0, 3, 1, 2).contiguous()

def get_inputs():
    return [torch.randn(8, 3, 32, 32, device="cuda")]

def get_init_inputs():
    return [3, 64, 3, 1, 1]
```

## MaxPool2d via Custom FlyDSL Kernel

MaxPool2d computes the maximum over a sliding window. Each output element
reads `kernel_size * kernel_size` input elements and takes the max.

Flatten the batch dimension into channels (`B*C` channels) to process the
entire batch in a single kernel launch without Python loops.

```python
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, vector, gpu
from flydsl.expr.typing import T

BLOCK_DIM = 256

@flyc.kernel
def maxpool2d_kernel(
    Input: fx.Tensor,
    Output: fx.Tensor,
    C: fx.Constexpr[int],
    H_in: fx.Constexpr[int],
    W_in: fx.Constexpr[int],
    H_out: fx.Constexpr[int],
    W_out: fx.Constexpr[int],
    kernel_size: fx.Constexpr[int],
    stride: fx.Constexpr[int],
    block_dim: fx.Constexpr[int],
):
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    global_idx = bid * block_dim + tid
    total_out = C * H_out * W_out

    copy_atom = fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32)
    reg_ty = fx.MemRefType.get(T.f32, fx.LayoutType.get(1, 1), fx.AddressSpace.Register)
    reg_layout = fx.make_layout(1, 1)

    in_div = fx.logical_divide(Input, fx.make_layout(1, 1))
    out_div = fx.logical_divide(Output, fx.make_layout(1, 1))

    if arith.cmpi(arith.CmpIPredicate.ult, global_idx, fx.Int32(total_out)):
        c = global_idx // fx.Int32(H_out * W_out)
        rem = global_idx % fx.Int32(H_out * W_out)
        oh = rem // fx.Int32(W_out)
        ow = rem % fx.Int32(W_out)

        ih_start = oh * fx.Int32(stride)
        iw_start = ow * fx.Int32(stride)

        neg_inf = arith.constant(-1e30, type=T.f32)
        max_val = neg_inf

        for kh in fx.range_constexpr(kernel_size):
            for kw in fx.range_constexpr(kernel_size):
                ih = ih_start + fx.Int32(kh)
                iw = iw_start + fx.Int32(kw)
                in_idx = c * fx.Int32(H_in * W_in) + ih * fx.Int32(W_in) + iw
                r_in = fx.memref_alloca(reg_ty, reg_layout)
                fx.copy_atom_call(copy_atom, fx.slice(in_div, (None, in_idx)), r_in)
                val = vector.extract(fx.memref_load_vec(r_in), static_position=[0])
                max_val = arith.maximumf(max_val, val)

        r_out = fx.memref_alloca(reg_ty, reg_layout)
        vec_ty = T.vec(1, T.f32)
        fx.memref_store_vec(vector.from_elements(vec_ty, [max_val]), r_out)
        fx.copy_atom_call(copy_atom, r_out, fx.slice(out_div, (None, global_idx)))


@flyc.jit
def maxpool2d_launch(
    Input: fx.Tensor, Output: fx.Tensor,
    total: fx.Int32,
    C: fx.Constexpr[int], H_in: fx.Constexpr[int], W_in: fx.Constexpr[int],
    H_out: fx.Constexpr[int], W_out: fx.Constexpr[int],
    kernel_size: fx.Constexpr[int], stride: fx.Constexpr[int],
    block_dim: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    grid_x = (total + block_dim - 1) // block_dim
    maxpool2d_kernel(Input, Output, C, H_in, W_in, H_out, W_out,
                     kernel_size, stride, block_dim).launch(
        grid=(grid_x, 1, 1), block=(block_dim, 1, 1), stream=stream,
    )


def build_model():
    return {}

def forward(state, x):
    B, C, H, W = x.shape
    kernel_size = 2
    stride = 2
    H_out = H // stride
    W_out = W // stride

    x_flat = x.reshape(1, B * C, H, W)
    output = torch.empty(1, B * C, H_out, W_out, device=x.device, dtype=x.dtype)
    total = B * C * H_out * W_out
    inp = x_flat.contiguous().view(-1)
    out = output.contiguous().view(-1)
    maxpool2d_launch(
        inp, out, total,
        B * C, H, W, H_out, W_out, kernel_size, stride, BLOCK_DIM,
        stream=torch.cuda.current_stream(),
    )
    return output.reshape(B, C, H_out, W_out)
```

## BatchNorm2d via Custom FlyDSL Kernel

In inference mode, BatchNorm2d is a simple per-channel affine transform:
`y = (x - mean) / sqrt(var + eps) * weight + bias`

Optimize by pre-computing `scale = weight / sqrt(var + eps)` and
`shift = bias - mean * scale` in `build_model()`. The kernel reduces to
`y = x * scale[c] + shift[c]` — a per-channel multiply-add.

Do NOT use `F.batch_norm` — write a custom `@flyc.kernel` instead.

```python
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, vector
from flydsl.expr.typing import T, Int32

BLOCK_DIM = 256

@flyc.kernel
def batchnorm_kernel(
    Input: fx.Tensor, Output: fx.Tensor,
    Scale: fx.Tensor, Shift: fx.Tensor,
    C: fx.Constexpr[int], HW: fx.Constexpr[int],
    block_dim: fx.Constexpr[int],
):
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    global_idx = bid * block_dim + tid
    total = C * HW

    copy_atom = fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32)
    reg_ty = fx.MemRefType.get(T.f32, fx.LayoutType.get(1, 1), fx.AddressSpace.Register)
    reg_layout = fx.make_layout(1, 1)

    in_div = fx.logical_divide(Input, fx.make_layout(1, 1))
    out_div = fx.logical_divide(Output, fx.make_layout(1, 1))
    scale_div = fx.logical_divide(Scale, fx.make_layout(1, 1))
    shift_div = fx.logical_divide(Shift, fx.make_layout(1, 1))

    if arith.cmpi(arith.CmpIPredicate.ult, global_idx, fx.Int32(total)):
        c_idx = global_idx // fx.Int32(HW)

        r_in = fx.memref_alloca(reg_ty, reg_layout)
        fx.copy_atom_call(copy_atom, fx.slice(in_div, (None, global_idx)), r_in)
        val = vector.extract(fx.memref_load_vec(r_in), static_position=[0])

        r_s = fx.memref_alloca(reg_ty, reg_layout)
        fx.copy_atom_call(copy_atom, fx.slice(scale_div, (None, c_idx)), r_s)
        scale_val = vector.extract(fx.memref_load_vec(r_s), static_position=[0])

        r_sh = fx.memref_alloca(reg_ty, reg_layout)
        fx.copy_atom_call(copy_atom, fx.slice(shift_div, (None, c_idx)), r_sh)
        shift_val = vector.extract(fx.memref_load_vec(r_sh), static_position=[0])

        result = arith.addf(arith.mulf(val, scale_val), shift_val)

        r_out = fx.memref_alloca(reg_ty, reg_layout)
        vec_ty = T.vec(1, T.f32)
        fx.memref_store_vec(vector.from_elements(vec_ty, [result]), r_out)
        fx.copy_atom_call(copy_atom, r_out, fx.slice(out_div, (None, global_idx)))


@flyc.jit
def batchnorm_launch(
    Input: fx.Tensor, Output: fx.Tensor,
    Scale: fx.Tensor, Shift: fx.Tensor,
    total: fx.Int32,
    C: fx.Constexpr[int], HW: fx.Constexpr[int],
    block_dim: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    grid_x = (total + block_dim - 1) // block_dim
    batchnorm_kernel(Input, Output, Scale, Shift, C, HW, block_dim).launch(
        grid=(grid_x, 1, 1), block=(block_dim, 1, 1), stream=stream,
    )


def build_model(num_features):
    running_mean = torch.zeros(num_features, dtype=torch.float32, device="cuda")
    running_var = torch.ones(num_features, dtype=torch.float32, device="cuda")
    weight = torch.ones(num_features, dtype=torch.float32, device="cuda")
    bias = torch.zeros(num_features, dtype=torch.float32, device="cuda")
    eps = 1e-5

    inv_std = 1.0 / torch.sqrt(running_var + eps)
    scale = weight * inv_std
    shift = bias - running_mean * scale

    return {"scale": scale.contiguous(), "shift": shift.contiguous(),
            "num_features": num_features}

def forward(state, x):
    B, C, H, W = x.shape
    HW = H * W
    x_flat = x.reshape(B * C, HW).contiguous()
    output = torch.empty_like(x_flat)
    total = B * C * HW

    batchnorm_launch(
        x_flat.view(-1), output.view(-1),
        state["scale"].view(-1), state["shift"].view(-1),
        total, C, HW, BLOCK_DIM,
        stream=torch.cuda.current_stream(),
    )
    return output.reshape(B, C, H, W)
```

## Conv2d Optimization: 1x1 Convolutions Skip im2col

For **1x1 stride-1** convolutions (e.g., ResNet skip connections, channel projections),
im2col is unnecessary -- the patch matrix is just a reshape:

```python
if kernel_size == 1 and stride == 1 and padding == 0:
    patches_2d = x.permute(0, 2, 3, 1).reshape(B * H * W, C_in).half().contiguous()
else:
    # Use custom im2col @flyc.kernel (see flydsl_translation_im2col_pad.md)
    # ... im2col_launch call ...
    patches_2d = cols.transpose(1, 2).reshape(B * L, K).half().contiguous()
```

## Conv2d Optimization: Small-K GEMM Guidance

For K < 64 (e.g., 3x3 conv on 3-channel input, K=27), use smaller tile configs:
```python
gemm_fn = compile_preshuffle_gemm_a8(
    M=0, N=out_ch, K=K,
    tile_m=32, tile_n=64, tile_k=32,  # smaller tiles for small K
    in_dtype="fp16", out_dtype="fp16", lds_stage=2,
)
```

## BatchNorm2d: Train vs Eval Mode

The pre-computed `scale`/`shift` pattern **only works in eval mode**.

**IMPORTANT:** The translation harness does NOT call `.eval()`. Models run in
their default mode (training). Check the source kernel: if it does not call
`.eval()`, assume training mode.

**Eval mode** (source kernel calls `.eval()` or sets `self.eval()` in `__init__`):
- Use the pre-computed scale/shift pattern above

**Training mode** (default -- no `.eval()` call in source kernel):
- Do NOT fuse BN into conv weights (batch stats change each forward pass)
- Compute per-channel mean and variance from the current batch:
  `mean = x.mean(dim=(0, 2, 3))` and `var = x.var(dim=(0, 2, 3), unbiased=False)`
  (`.mean()` and `.var()` are basic tensor reductions, not forbidden compute ops)
- Compute dynamic scale/shift: `scale = weight / sqrt(var + eps)`,
  `shift = bias - mean * scale`
- Apply element-wise: `out = x * scale + shift` via a custom `@flyc.kernel`
- Perform the mean/var computation in fp32 for numerical stability, then cast
  scale/shift back to fp16 before passing to the FlyDSL kernel

## Composing Multiple Ops (ResNet Pattern)

For Conv2d + BatchNorm + ReLU chains, the preferred approach is:
- Use GEMM for Conv, then a fused BN+ReLU `@flyc.kernel` that applies `max(0, x * scale + shift)`
- This keeps the GEMM clean and handles bias/activation in a single element-wise kernel

## Summary

| PyTorch op | FlyDSL translation | Approach |
|-----------|-------------------|----------|
| `nn.Conv2d` | im2col + preshuffle GEMM | Custom im2col `@flyc.kernel` + `compile_preshuffle_gemm_a8` + reshape NCHW. Skip im2col for 1x1. |
| `F.max_pool2d` | Custom `@flyc.kernel` | `arith.maximumf` over window elements, batch flattened into channels |
| `nn.BatchNorm2d` | Custom `@flyc.kernel` (eval) | Pre-compute scale/shift in `build_model()`, per-channel affine in kernel |
| Conv+BN+ReLU | GEMM + fused BN+ReLU kernel | GEMM for conv, then `@flyc.kernel` applying `max(0, x * scale + shift)`. |
