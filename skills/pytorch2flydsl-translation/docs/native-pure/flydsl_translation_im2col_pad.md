---
layer: "flydsl"
category: "translation"
tags: ["flydsl", "translation", "im2col", "pad", "native-pure"]
last_updated: 2026-04-27
---

# FlyDSL Native-Pure: Custom im2col and Padding Kernels

In native-pure mode, `F.unfold` and `F.pad` are **banned**. Use these custom
`@flyc.kernel` replacements instead.

## Custom im2col Kernel (Replaces F.unfold)

Extracts sliding window patches from NCHW input into a 2D columns matrix,
identical to `F.unfold(x, kernel_size, stride=stride, padding=padding)`.

```python
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, vector
from flydsl.expr.typing import T

BLOCK_DIM = 256

@flyc.kernel
def im2col_kernel(
    Input: fx.Tensor,
    Output: fx.Tensor,
    C_in: fx.Constexpr[int],
    H_in: fx.Constexpr[int],
    W_in: fx.Constexpr[int],
    kH: fx.Constexpr[int],
    kW: fx.Constexpr[int],
    stride: fx.Constexpr[int],
    padding: fx.Constexpr[int],
    H_out: fx.Constexpr[int],
    W_out: fx.Constexpr[int],
    block_dim: fx.Constexpr[int],
):
    """Each thread writes one element of the output columns matrix.
    Output layout: (K, L) where K = C_in * kH * kW, L = H_out * W_out.
    Flattened: output[k * L + l] = input[c * H_in * W_in + ih * W_in + iw] or 0 if padded.
    """
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    global_idx = bid * block_dim + tid

    K = C_in * kH * kW
    L = H_out * W_out
    total = K * L

    copy_atom = fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32)
    reg_ty = fx.MemRefType.get(T.f32, fx.LayoutType.get(1, 1), fx.AddressSpace.Register)
    reg_layout = fx.make_layout(1, 1)

    in_div = fx.logical_divide(Input, fx.make_layout(1, 1))
    out_div = fx.logical_divide(Output, fx.make_layout(1, 1))

    if arith.cmpi(arith.CmpIPredicate.ult, global_idx, fx.Int32(total)):
        k = global_idx // fx.Int32(L)
        l = global_idx % fx.Int32(L)

        c = k // fx.Int32(kH * kW)
        rem = k % fx.Int32(kH * kW)
        kh = rem // fx.Int32(kW)
        kw = rem % fx.Int32(kW)

        oh = l // fx.Int32(W_out)
        ow = l % fx.Int32(W_out)

        ih = oh * fx.Int32(stride) + kh - fx.Int32(padding)
        iw = ow * fx.Int32(stride) + kw - fx.Int32(padding)

        in_bounds_h = arith.cmpi(arith.CmpIPredicate.sge, ih, fx.Int32(0))
        in_bounds_h = in_bounds_h & arith.cmpi(arith.CmpIPredicate.slt, ih, fx.Int32(H_in))
        in_bounds_w = arith.cmpi(arith.CmpIPredicate.sge, iw, fx.Int32(0))
        in_bounds_w = in_bounds_w & arith.cmpi(arith.CmpIPredicate.slt, iw, fx.Int32(W_in))
        in_bounds = in_bounds_h & in_bounds_w

        c_zero = arith.constant(0.0, type=T.f32)
        in_idx = c * fx.Int32(H_in * W_in) + ih * fx.Int32(W_in) + iw

        # Load from input if in bounds, else zero (padding)
        safe_idx = in_bounds.select(in_idx, fx.Int32(0))
        r_in = fx.memref_alloca(reg_ty, reg_layout)
        fx.copy_atom_call(copy_atom, fx.slice(in_div, (None, safe_idx)), r_in)
        val = vector.extract(fx.memref_load_vec(r_in), static_position=[0])
        val = in_bounds.select(val, c_zero)

        # Store to output
        r_out = fx.memref_alloca(reg_ty, reg_layout)
        vec_ty = T.vec(1, T.f32)
        fx.memref_store_vec(vector.from_elements(vec_ty, [val]), r_out)
        fx.copy_atom_call(copy_atom, r_out, fx.slice(out_div, (None, global_idx)))


@flyc.jit
def im2col_launch(
    Input: fx.Tensor, Output: fx.Tensor,
    total: fx.Int32,
    C_in: fx.Constexpr[int], H_in: fx.Constexpr[int], W_in: fx.Constexpr[int],
    kH: fx.Constexpr[int], kW: fx.Constexpr[int],
    stride: fx.Constexpr[int], padding: fx.Constexpr[int],
    H_out: fx.Constexpr[int], W_out: fx.Constexpr[int],
    block_dim: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    grid_x = (total + block_dim - 1) // block_dim
    im2col_kernel(Input, Output, C_in, H_in, W_in, kH, kW,
                  stride, padding, H_out, W_out, block_dim).launch(
        grid=(grid_x, 1, 1), block=(block_dim, 1, 1), stream=stream,
    )
```

### Usage in Conv2d Translation

```python
def forward(state, x):
    B, C_in, H_in, W_in = x.shape
    kH, kW = state["kernel_size"]
    stride, padding = state["stride"], state["padding"]
    H_out = (H_in + 2 * padding - kH) // stride + 1
    W_out = (W_in + 2 * padding - kW) // stride + 1
    K = C_in * kH * kW
    L = H_out * W_out

    # Process each batch element (im2col is per-sample)
    # For single-batch or when B is folded, process as one call:
    x_flat = x.reshape(B * C_in, H_in * W_in).contiguous().view(-1)
    cols = torch.empty(B, K, L, device=x.device, dtype=x.dtype)

    for b in range(B):
        total = K * L
        im2col_launch(
            x_flat[b * C_in * H_in * W_in:],
            cols[b].contiguous().view(-1),
            total, C_in, H_in, W_in, kH, kW,
            stride, padding, H_out, W_out, BLOCK_DIM,
            stream=torch.cuda.current_stream())

    # Fold to GEMM input: (B*L, K)
    patches_2d = cols.transpose(1, 2).reshape(B * L, K).half().contiguous()
    # ... call preshuffle GEMM as usual ...
```

**Note**: The per-batch loop is acceptable here because it launches GPU kernels
(not CPU compute). For better performance, the batch dimension can be folded
into the im2col kernel grid.

## Custom Padding Kernel (Replaces F.pad)

Zero-pad an NCHW tensor along H and W dimensions.

```python
@flyc.kernel
def pad2d_kernel(
    Input: fx.Tensor,
    Output: fx.Tensor,
    C: fx.Constexpr[int],
    H_in: fx.Constexpr[int],
    W_in: fx.Constexpr[int],
    H_out: fx.Constexpr[int],
    W_out: fx.Constexpr[int],
    pad_h: fx.Constexpr[int],
    pad_w: fx.Constexpr[int],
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

        ih = oh - fx.Int32(pad_h)
        iw = ow - fx.Int32(pad_w)

        in_bounds_h = arith.cmpi(arith.CmpIPredicate.sge, ih, fx.Int32(0))
        in_bounds_h = in_bounds_h & arith.cmpi(arith.CmpIPredicate.slt, ih, fx.Int32(H_in))
        in_bounds_w = arith.cmpi(arith.CmpIPredicate.sge, iw, fx.Int32(0))
        in_bounds_w = in_bounds_w & arith.cmpi(arith.CmpIPredicate.slt, iw, fx.Int32(W_in))
        in_bounds = in_bounds_h & in_bounds_w

        c_zero = arith.constant(0.0, type=T.f32)
        in_idx = c * fx.Int32(H_in * W_in) + ih * fx.Int32(W_in) + iw
        safe_idx = in_bounds.select(in_idx, fx.Int32(0))

        r_in = fx.memref_alloca(reg_ty, reg_layout)
        fx.copy_atom_call(copy_atom, fx.slice(in_div, (None, safe_idx)), r_in)
        val = vector.extract(fx.memref_load_vec(r_in), static_position=[0])
        val = in_bounds.select(val, c_zero)

        r_out = fx.memref_alloca(reg_ty, reg_layout)
        vec_ty = T.vec(1, T.f32)
        fx.memref_store_vec(vector.from_elements(vec_ty, [val]), r_out)
        fx.copy_atom_call(copy_atom, r_out, fx.slice(out_div, (None, global_idx)))
```

## Summary

| PyTorch op | Native-pure replacement |
|-----------|------------------------|
| `F.unfold` | Custom `im2col_kernel` with bounds checking for padding |
| `F.pad` | Custom `pad2d_kernel` with boundary-conditioned load |
