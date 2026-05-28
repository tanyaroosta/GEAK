---
layer: "flydsl"
category: "translation"
tags: ["flydsl", "translation", "conv2d", "maxpool", "batchnorm"]
last_updated: 2026-04-23
---

# FlyDSL Translation: Conv2d, MaxPool2d, BatchNorm2d

## Conv2d via im2col + Preshuffle GEMM (Full Replacement)

Do NOT keep `nn.Conv2d` — replace it entirely with `nn.Parameter` for weights,
`F.unfold` for im2col, and `compile_preshuffle_gemm_a8` for the GEMM. The
`nn.Module` wrapper is required by the translation harness for `.cuda()` / `.to()`
parameter management — only the internals must be FlyDSL-native.

### Step-by-step Conv2d translation

1. Extract conv weights from the original model, reshape to `(out_ch, in_ch * kH * kW)`
2. Store as `nn.Parameter` (raw tensors, not `nn.Conv2d`)
3. Preshuffle weight once with `shuffle_weight(w, layout=(16, 16))`
4. Compile GEMM once with `compile_preshuffle_gemm_a8(...)`
5. In `forward()`: `F.unfold(x, ...)` produces `[N, C*kH*kW, L]` columns matrix
6. Fold batch into M dimension: `(B*L, K)` = A matrix for GEMM
7. Call the pre-compiled GEMM launcher
8. Reshape output back to `[N, out_ch, H_out, W_out]`

**Do NOT use `torch.bmm`** — the weight matrix is shared across the batch.
Fold B into M and use a single preshuffle GEMM call.

### Complete Conv2d Example

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8
from tests.utils import shuffle_weight

class Model(nn.Module):  # nn.Module required by translation harness
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        kH = kW = kernel_size
        K = in_channels * kH * kW

        # Store conv weights as raw nn.Parameter (NOT nn.Conv2d)
        self.conv_weight = nn.Parameter(
            torch.randn(out_channels, K, dtype=torch.float16))

        # Preshuffle weight ONCE — register_buffer so .cuda() moves it
        self.register_buffer("w_shuffled",
            shuffle_weight(self.conv_weight.data.contiguous(), layout=(16, 16)))

        # Compile GEMM ONCE
        self.gemm_fn = compile_preshuffle_gemm_a8(
            M=0, N=out_channels, K=K,
            tile_m=64, tile_n=128, tile_k=128,
            in_dtype="fp16", out_dtype="fp16", lds_stage=2,
        )

        self.stride = stride
        self.padding = padding
        self.kernel_size = (kH, kW)

    def forward(self, x):
        B, C_in, H_in, W_in = x.shape
        kH, kW = self.kernel_size
        C_out = self.conv_weight.shape[0]
        K = self.conv_weight.shape[1]

        # Step 1: im2col via F.unfold → (B, C_in*kH*kW, L)
        patches = F.unfold(x, kernel_size=self.kernel_size,
                           stride=self.stride, padding=self.padding)
        L = patches.shape[2]

        # Step 2: fold batch into M → (B*L, K)
        patches_2d = patches.transpose(1, 2).reshape(B * L, K).half().contiguous()
        M = B * L

        # Step 3: GEMM
        output = torch.empty(M, C_out, device=x.device, dtype=torch.float16)
        scale = torch.empty(0, device=x.device, dtype=torch.float32)
        self.gemm_fn(
            output.view(-1), patches_2d.view(-1),
            self.w_shuffled.view(-1), scale, scale,
            M, C_out, torch.cuda.current_stream(),
        )

        # Step 4: reshape back to NCHW
        H_out = (H_in + 2 * self.padding - kH) // self.stride + 1
        W_out = (W_in + 2 * self.padding - kW) // self.stride + 1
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
import torch.nn as nn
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


class Model(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        kernel_size = 2
        stride = 2
        H_out = H // stride
        W_out = W // stride

        # Flatten batch into channel dim for single kernel launch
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

## BatchNorm2d via Custom @flyc.kernel

In inference mode, BatchNorm2d is a per-channel affine transform:
`output = input * scale + shift` where `scale = weight * rsqrt(var + eps)`
and `shift = bias - mean * scale`. Pre-compute scale/shift once in `__init__`
using `fx.math.rsqrt` inside a `@flyc.kernel` (do NOT use `torch.sqrt` or `.rsqrt()` in Python).

Do NOT use `F.batch_norm` or `nn.BatchNorm2d` — use a custom `@flyc.kernel`.

```python
import torch
import torch.nn as nn
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, vector
from flydsl.expr.typing import T

BLOCK_DIM = 256

@flyc.kernel
def batchnorm_kernel(
    Input: fx.Tensor,
    Scale: fx.Tensor,
    Shift: fx.Tensor,
    Output: fx.Tensor,
    C: fx.Constexpr[int],
    HW: fx.Constexpr[int],
    block_dim: fx.Constexpr[int],
):
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    global_idx = bid * block_dim + tid

    copy_atom = fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32)
    reg_ty = fx.MemRefType.get(T.f32, fx.LayoutType.get(1, 1), fx.AddressSpace.Register)
    reg_layout = fx.make_layout(1, 1)

    in_div = fx.logical_divide(Input, fx.make_layout(1, 1))
    out_div = fx.logical_divide(Output, fx.make_layout(1, 1))
    sc_div = fx.logical_divide(Scale, fx.make_layout(1, 1))
    sh_div = fx.logical_divide(Shift, fx.make_layout(1, 1))

    total = fx.Int32(C * HW)
    if arith.cmpi(arith.CmpIPredicate.ult, global_idx, total):
        c_idx = global_idx // fx.Int32(HW)

        r_in = fx.memref_alloca(reg_ty, reg_layout)
        fx.copy_atom_call(copy_atom, fx.slice(in_div, (None, global_idx)), r_in)
        val = vector.extract(fx.memref_load_vec(r_in), static_position=[0])

        r_sc = fx.memref_alloca(reg_ty, reg_layout)
        fx.copy_atom_call(copy_atom, fx.slice(sc_div, (None, c_idx)), r_sc)
        sc = vector.extract(fx.memref_load_vec(r_sc), static_position=[0])

        r_sh = fx.memref_alloca(reg_ty, reg_layout)
        fx.copy_atom_call(copy_atom, fx.slice(sh_div, (None, c_idx)), r_sh)
        sh = vector.extract(fx.memref_load_vec(r_sh), static_position=[0])

        result = arith.addf(arith.mulf(val, sc), sh)

        r_out = fx.memref_alloca(reg_ty, reg_layout)
        vec_ty = T.vec(1, T.f32)
        fx.memref_store_vec(vector.from_elements(vec_ty, [result]), r_out)
        fx.copy_atom_call(copy_atom, r_out, fx.slice(out_div, (None, global_idx)))


@flyc.jit
def batchnorm_launch(
    Input: fx.Tensor, Scale: fx.Tensor, Shift: fx.Tensor, Output: fx.Tensor,
    total: fx.Int32,
    C: fx.Constexpr[int], HW: fx.Constexpr[int], block_dim: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    grid_x = (total + block_dim - 1) // block_dim
    batchnorm_kernel(Input, Scale, Shift, Output, C, HW, block_dim).launch(
        grid=(grid_x, 1, 1), block=(block_dim, 1, 1), stream=stream)


class Model(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self._scale = None
        self._shift = None

    def _precompute(self):
        # For eval mode only: pre-compute on CPU/init is acceptable
        # In forward-path code, use fx.math.rsqrt inside @flyc.kernel instead
        inv_std = 1.0 / (self.running_var + self.eps).float().sqrt()
        scale = self.weight.float() * inv_std
        shift = self.bias.float() - self.running_mean.float() * scale
        self._scale = scale.contiguous()
        self._shift = shift.contiguous()

    def forward(self, x):
        if self._scale is None:
            self._precompute()
        B, C, H, W = x.shape
        HW = H * W
        x_flat = x.reshape(B * C, HW).contiguous().view(-1)
        output = torch.empty_like(x_flat)
        total = B * C * HW
        # Expand scale/shift to match batch: repeat B times
        scale_expanded = self._scale.repeat(B).contiguous().view(-1)
        shift_expanded = self._shift.repeat(B).contiguous().view(-1)
        batchnorm_launch(
            x_flat, scale_expanded, shift_expanded, output,
            total, B * C, HW, BLOCK_DIM,
            stream=torch.cuda.current_stream())
        return output.reshape(B, C, H, W)
```

## Conv2d Optimization: 1x1 Convolutions Skip F.unfold

For **1x1 stride-1** convolutions (e.g., ResNet skip connections, channel projections),
`F.unfold` is unnecessary overhead -- the patch matrix is just a reshape of the input:

```python
if kernel_size == 1 and stride == 1 and padding == 0:
    # No im2col needed: (B, C_in, H, W) -> (B*H*W, C_in)
    patches_2d = x.permute(0, 2, 3, 1).reshape(B * H * W, C_in).half().contiguous()
else:
    patches = F.unfold(x, kernel_size=kernel_size, stride=stride, padding=padding)
    L = patches.shape[2]
    patches_2d = patches.transpose(1, 2).reshape(B * L, K).half().contiguous()
```

This avoids materializing the patch matrix and saves memory for large feature maps.

## Conv2d Optimization: Small-K GEMM Guidance

Preshuffle GEMM with very small K (e.g., K=27 for a 3x3 conv on 3-channel input,
padded to 32) is **overhead-dominated** because:
- `tile_k=128` means the K-loop runs once with most elements zeroed
- GEMM launch overhead exceeds useful compute

For K < 64, use `tile_k=32` (minimum) and consider smaller tile configs:
```python
gemm_fn = compile_preshuffle_gemm_a8(
    M=0, N=out_ch, K=K,
    tile_m=32, tile_n=64, tile_k=32,  # smaller tiles for small K
    in_dtype="fp16", out_dtype="fp16", lds_stage=2,
)
```

The GEMM is still correct (K is padded internally) but the agent should be aware
that small-K GEMMs may not outperform cuDNN's fused conv kernel. The goal is
FlyDSL-native code, not necessarily faster than cuDNN for every individual op.

## BatchNorm2d: Train vs Eval Mode

The pre-computed `scale`/`shift` pattern above **only works in eval mode** where
`running_mean` and `running_var` are fixed. In training mode, BN computes batch
statistics dynamically.

**IMPORTANT:** The translation harness does NOT call `.eval()`. Models run in
their default mode (training). Check the source kernel: if it does not call
`.eval()`, assume training mode.

**Eval mode** (source kernel calls `.eval()` or sets `self.eval()` in `__init__`):
- Use the pre-computed scale/shift pattern above

**Training mode** (default -- no `.eval()` call in source kernel):
- Do NOT fuse BN into conv weights (batch stats change each forward pass)
- Compute per-channel mean and variance using a custom `@flyc.kernel` (see
  `bn_compute_stats_kernel` below). Reshape input to `(C, N*H*W)` fp32,
  one block per channel, accumulate sum + sum_sq, block-reduce, compute
  `mean = sum / count`, `var = sum_sq / count - mean * mean`
- Pass weight, bias, mean, var, eps into a second `@flyc.kernel` which computes
  scale and shift internally using `fx.math.rsqrt`:
  `scale = arith.mulf(w, fx.math.rsqrt(arith.addf(v, eps)))`,
  `shift = arith.subf(b, arith.mulf(m, scale))`
  then applies `out = arith.addf(arith.mulf(x, scale), shift)` in the same kernel
- Do NOT use `torch.sqrt`, `torch.rsqrt`, `.sqrt()`, `.rsqrt()`, `.mean()`,
  `.var()`, `torch.mean`, or `torch.var` in Python — ALL compute ops MUST be
  inside a `@flyc.kernel`
- Perform all reductions in fp32 for numerical stability
- Use `arith.truncf` to convert fp32 scale/shift to fp16 for the BN apply kernel

### Training-mode BN: batch statistics kernel

Complete example of a `@flyc.kernel` that computes per-channel mean and variance
from the input tensor. Uses row-wise sum + sum_sq reduction with block-level
wave-shuffle reduction (same pattern as `build_row_reduce_module`). Input is
reshaped to `(C, N*H*W)` fp32. One block per channel.

```python
BLOCK_THREADS = 256
WARP_SIZE = 64

def build_bn_stats(NHW: int):
    """Build a BN batch-statistics kernel: per-channel mean and var.

    Input: 2D tensor (C, NHW) fp32 — reshaped from NHWC
    Output: 1D tensors mean(C,) and var(C,), both fp32
    One block per channel (row), BLOCK_THREADS threads per block.
    """
    from flydsl.runtime.device import get_rocm_arch as get_hip_arch
    arch = get_hip_arch()
    RED_SLOTS = max(1, (BLOCK_THREADS + WARP_SIZE - 1) // WARP_SIZE)

    allocator = SmemAllocator(None, arch=arch)
    f32_bytes = 4
    # Two independent reduction buffers (sum and sum_sq)
    red_offset_sum = allocator._align(allocator.ptr, 16)
    allocator.ptr = red_offset_sum + RED_SLOTS * f32_bytes
    red_offset_sq = allocator._align(allocator.ptr, 16)
    allocator.ptr = red_offset_sq + RED_SLOTS * f32_bytes

    inv_nhw = 1.0 / NHW

    @flyc.kernel
    def bn_stats_kernel(
        Input: fx.Tensor,      # (C, NHW) fp32
        MeanOut: fx.Tensor,    # (C,) fp32
        VarOut: fx.Tensor,     # (C,) fp32
    ):
        bid = fx.block_idx.x   # channel index
        tid = fx.thread_idx.x

        fm_fast = arith.FastMathFlags.fast
        c_zero_f = arith.constant(0.0, type=T.f32)

        base_ptr = allocator.get_base()
        s_sum = SmemPtr(base_ptr, red_offset_sum, T.f32, shape=(RED_SLOTS,))
        s_sq = SmemPtr(base_ptr, red_offset_sq, T.f32, shape=(RED_SLOTS,))
        s_sum.get()
        s_sq.get()

        def wave_reduce_add(x):
            width_i32 = fx.Int32(WARP_SIZE)
            w = x
            for _sh_exp in range_constexpr(int(math.log2(WARP_SIZE))):
                off = fx.Int32(WARP_SIZE // (2 << _sh_exp))
                peer = w.shuffle_xor(off, width_i32)
                w = w.addf(peer, fastmath=fm_fast)
            return w

        def block_reduce_add(val, smem):
            if RED_SLOTS == 1:
                return wave_reduce_add(val)
            lane = tid % WARP_SIZE
            wave = tid // WARP_SIZE
            w = wave_reduce_add(val)
            if lane == fx.Int32(0):
                smem.store(w, [arith.index_cast(T.index, wave)])
            gpu.barrier()
            if wave == fx.Int32(0):
                in_range = lane < RED_SLOTS
                lane_safe = in_range.select(lane, fx.Int32(0))
                v = smem.load([arith.index_cast(T.index, lane_safe)])
                ww = in_range.select(v, c_zero_f)
                ww = wave_reduce_add(ww)
                if lane == fx.Int32(0):
                    smem.store(ww, [fx.Index(0)])
            gpu.barrier()
            return smem.load([fx.Index(0)])

        # Row view for this channel
        row_in = fx.slice(Input, (bid, None))
        copy_atom_s = fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32)
        scalar_reg_ty = fx.MemRefType.get(
            T.f32, fx.LayoutType.get(1, 1), fx.AddressSpace.Register)
        scalar_reg_lay = fx.make_layout(1, 1)
        row_div = fx.logical_divide(row_in, fx.make_layout(1, 1))

        thread_sum = c_zero_f
        thread_sq = c_zero_f

        for base_idx_int in range_constexpr(0, NHW, BLOCK_THREADS):
            idx = tid + base_idx_int
            is_valid = idx < Int32(NHW)
            idx_safe = is_valid.select(idx, Int32(0))

            view = fx.slice(row_div, (None, idx_safe))
            r = fx.memref_alloca(scalar_reg_ty, scalar_reg_lay)
            fx.copy_atom_call(copy_atom_s, view, r)
            v = fx.memref_load_vec(r)
            val = vector.extract(v, static_position=[0])
            safe_val = is_valid.select(val, c_zero_f)

            thread_sum = ArithValue(thread_sum) + safe_val
            thread_sq = ArithValue(thread_sq) + (ArithValue(safe_val) * safe_val)

        total_sum = block_reduce_add(thread_sum, s_sum)
        total_sq = block_reduce_add(thread_sq, s_sq)

        if tid == fx.Int32(0):
            c_inv = arith.constant(inv_nhw, type=T.f32)
            mean_val = ArithValue(total_sum) * c_inv
            var_val = ArithValue(total_sq) * c_inv - (mean_val * mean_val)

            vec_ty_1 = T.vec(1, T.f32)
            out_div_m = fx.logical_divide(MeanOut, fx.make_layout(1, 1))
            out_div_v = fx.logical_divide(VarOut, fx.make_layout(1, 1))
            r_out = fx.memref_alloca(scalar_reg_ty, scalar_reg_lay)

            fx.memref_store_vec(vector.from_elements(vec_ty_1, [mean_val]), r_out)
            fx.copy_atom_call(copy_atom_s, r_out, fx.slice(out_div_m, (None, bid)))
            fx.memref_store_vec(vector.from_elements(vec_ty_1, [var_val]), r_out)
            fx.copy_atom_call(copy_atom_s, r_out, fx.slice(out_div_v, (None, bid)))

    @flyc.jit
    def launch_bn_stats(
        Input: fx.Tensor, MeanOut: fx.Tensor, VarOut: fx.Tensor,
        c_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()
        launcher = bn_stats_kernel(Input, MeanOut, VarOut)
        launcher.launch(
            grid=(arith.index_cast(T.index, c_in), 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_bn_stats
```

Python-side usage for computing BN batch statistics:

```python
def _compute_bn_stats(self, x_nhwc, device):
    """Compute per-channel mean/var using FlyDSL kernel (no PyTorch compute ops)."""
    N, H, W, C = x_nhwc.shape
    NHW = N * H * W
    # Reshape to (C, NHW) for row-wise reduction — structural ops only
    x_2d = x_nhwc.float().reshape(-1, C).T.contiguous()  # (C, NHW) fp32

    if self._bn_stats_fn is None:
        self._bn_stats_fn = build_bn_stats(NHW)

    mean_out = torch.empty(C, dtype=torch.float32, device=device)
    var_out = torch.empty(C, dtype=torch.float32, device=device)
    self._bn_stats_fn(x_2d, mean_out, var_out, C,
                      stream=torch.cuda.current_stream())
    return mean_out, var_out
```

### Training-mode BN: scale/shift computation kernel

Complete example of a `@flyc.kernel` that computes BN scale and shift from
mean, var, weight, bias (all fp32) and outputs fp16 scale/shift via `arith.truncf`:

```python
BN_VEC_WIDTH = 4  # 4 × 32-bit = 128-bit loads for fp32

@flyc.kernel
def bn_compute_params_kernel(
    Mean: fx.Tensor, Var: fx.Tensor, Weight: fx.Tensor, Bias: fx.Tensor,
    ScaleOut: fx.Tensor, ShiftOut: fx.Tensor,
    block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int],
):
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    tile_elems = block_dim * vec_width

    # Load mean, var, weight, bias (all fp32)
    tM = fx.logical_divide(Mean, fx.make_layout(tile_elems, 1))
    tV = fx.logical_divide(Var, fx.make_layout(tile_elems, 1))
    tW = fx.logical_divide(Weight, fx.make_layout(tile_elems, 1))
    tB = fx.logical_divide(Bias, fx.make_layout(tile_elems, 1))
    tM = fx.slice(tM, (None, bid))
    tV = fx.slice(tV, (None, bid))
    tW = fx.slice(tW, (None, bid))
    tB = fx.slice(tB, (None, bid))
    tM = fx.logical_divide(tM, fx.make_layout(vec_width, 1))
    tV = fx.logical_divide(tV, fx.make_layout(vec_width, 1))
    tW = fx.logical_divide(tW, fx.make_layout(vec_width, 1))
    tB = fx.logical_divide(tB, fx.make_layout(vec_width, 1))

    copy_bits_f32 = vec_width * 32
    RegTyF32 = fx.MemRefType.get(T.f32, fx.LayoutType.get(vec_width, 1), fx.AddressSpace.Register)
    reg_layout = fx.make_layout(vec_width, 1)
    copyAtomF32 = fx.make_copy_atom(fx.UniversalCopy(copy_bits_f32), fx.Float32)

    rM = fx.memref_alloca(RegTyF32, reg_layout)
    rV = fx.memref_alloca(RegTyF32, reg_layout)
    rW = fx.memref_alloca(RegTyF32, reg_layout)
    rB = fx.memref_alloca(RegTyF32, reg_layout)
    fx.copy_atom_call(copyAtomF32, fx.slice(tM, (None, tid)), rM)
    fx.copy_atom_call(copyAtomF32, fx.slice(tV, (None, tid)), rV)
    fx.copy_atom_call(copyAtomF32, fx.slice(tW, (None, tid)), rW)
    fx.copy_atom_call(copyAtomF32, fx.slice(tB, (None, tid)), rB)

    vM = fx.memref_load_vec(rM)
    vV = fx.memref_load_vec(rV)
    vW = fx.memref_load_vec(rW)
    vB = fx.memref_load_vec(rB)

    # scale = weight * rsqrt(var + eps), shift = bias - mean * scale
    vec_ty_f32 = T.vec(vec_width, T.f32)
    eps_vec = vector.broadcast(vec_ty_f32, arith.constant(1e-5, type=T.f32))
    inv_std = fx.math.rsqrt(arith.addf(vV, eps_vec))
    vScale = arith.mulf(vW, inv_std)
    vShift = arith.subf(vB, arith.mulf(vM, vScale))

    # Truncate fp32 -> fp16 for output
    vec_ty_f16 = T.vec(vec_width, T.f16)
    vScale_f16 = arith.truncf(vScale, vec_ty_f16)
    vShift_f16 = arith.truncf(vShift, vec_ty_f16)

    # Store fp16 scale/shift
    tSO = fx.logical_divide(ScaleOut, fx.make_layout(tile_elems, 1))
    tShO = fx.logical_divide(ShiftOut, fx.make_layout(tile_elems, 1))
    tSO = fx.slice(tSO, (None, bid))
    tShO = fx.slice(tShO, (None, bid))
    tSO = fx.logical_divide(tSO, fx.make_layout(vec_width, 1))
    tShO = fx.logical_divide(tShO, fx.make_layout(vec_width, 1))

    copy_bits_f16 = vec_width * 16
    RegTyF16 = fx.MemRefType.get(T.f16, fx.LayoutType.get(vec_width, 1), fx.AddressSpace.Register)
    copyAtomF16 = fx.make_copy_atom(fx.UniversalCopy(copy_bits_f16), fx.Float16)
    rSO = fx.memref_alloca(RegTyF16, reg_layout)
    rShO = fx.memref_alloca(RegTyF16, reg_layout)
    fx.memref_store_vec(vScale_f16, rSO)
    fx.memref_store_vec(vShift_f16, rShO)
    fx.copy_atom_call(copyAtomF16, rSO, fx.slice(tSO, (None, tid)))
    fx.copy_atom_call(copyAtomF16, rShO, fx.slice(tShO, (None, tid)))
```

Python-side usage (uses `_compute_bn_stats` from above for mean/var):

```python
def _compute_bn_params(self, x_nhwc, weight, bias, device):
    mean_f32, var_f32 = self._compute_bn_stats(x_nhwc, device)
    C = mean_f32.shape[0]

    scale_out = torch.empty(C, dtype=torch.float16, device=device)
    shift_out = torch.empty(C, dtype=torch.float16, device=device)

    bn_compute_params_launch(
        mean_f32.contiguous(), var_f32.contiguous(),
        weight.float().contiguous(), bias.float().contiguous(),
        scale_out, shift_out, C, 256, BN_VEC_WIDTH,
        stream=torch.cuda.current_stream())
    return scale_out, shift_out
```

Then pass fp16 `scale`/`shift` to the existing BN apply kernel (same as eval mode).

## Composing Multiple Ops (ResNet Pattern)

For models like ResNet with `Conv2d + BatchNorm + ReLU + Conv2d + BatchNorm + skip + ReLU`:

1. **Each Conv2d** gets its own preshuffle GEMM (compiled once in `__init__`)
2. **Each BatchNorm** uses pre-computed scale/shift from its running stats
3. **ReLU** should be applied via a separate `@flyc.kernel` (or fused into the BN kernel as `bn_relu_kernel`)
4. **Residual add + ReLU** as a final element-wise `@flyc.kernel`

When the pattern is Conv+BN+ReLU, the preferred approach is:
- Use GEMM for Conv, then a fused BN+ReLU `@flyc.kernel` that applies `max(0, x * scale + shift)`
- This keeps the GEMM clean and handles bias/activation in a single element-wise kernel

## Summary

| PyTorch op | FlyDSL translation | Approach |
|-----------|-------------------|----------|
| `nn.Conv2d` | im2col + preshuffle GEMM (fp16) | `F.unfold` + `compile_preshuffle_gemm_a8` + reshape NCHW. Skip unfold for 1x1 convs. |
| `F.max_pool2d` | Custom `@flyc.kernel` | `arith.maximumf` over window elements, batch flattened into channels. |
| `nn.BatchNorm2d` (eval) | Custom `@flyc.kernel` | Pre-compute scale/shift in `__init__`, element-wise apply in forward. |
| `nn.BatchNorm2d` (train) | Two custom `@flyc.kernel`s | `bn_compute_stats_kernel` for mean/var + `bn_compute_params_kernel` for scale/shift. |
| Conv+BN+ReLU | GEMM + fused BN+ReLU kernel | GEMM for conv, then `@flyc.kernel` applying `max(0, x * scale + shift)`. |
