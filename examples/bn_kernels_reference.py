"""BatchNorm FlyDSL kernel reference — copy-paste ready.

Contains three kernels for training-mode BatchNorm2d on NHWC data:

1. build_bn_stats_kernel_fp16(M_val)
   Row-wise sum + sum_sq reduction on (C, M) fp16 data.
   Outputs per-channel mean and var in fp32.
   Uses buffer_ops + wave-shuffle + shared-memory block reduction.

2. bn_params_kernel / bn_params_launch
   Element-wise: scale = w * rsqrt(var+eps), shift = b - mean*scale.
   Inputs: mean(C,) fp32, var(C,) fp32, weight(C,) fp16, bias(C,) fp16.
   Outputs: scale(C,) fp16, shift(C,) fp16.

3. nhwc_bn_relu_kernel / nhwc_bn_kernel + launchers
   Apply BN scale/shift on flattened NHWC data: out = x*scale + shift.
   nhwc_bn_relu variant fuses ReLU (maximumf with zero).

Usage in Model:
    def _compute_bn_stats_and_params(self, x_nhwc, weight, bias, device, stream):
        M, C = x_nhwc.shape
        x_cm = x_nhwc.transpose(0, 1).contiguous()        # (C, M) fp16
        if self._bn_stats_fn is None or self._bn_stats_M != M:
            self._bn_stats_fn = build_bn_stats_kernel_fp16(M)
            self._bn_stats_M = M
        mean_out = torch.empty(C, dtype=torch.float32, device=device)
        var_out  = torch.empty(C, dtype=torch.float32, device=device)
        self._bn_stats_fn(x_cm.view(-1), mean_out, var_out, C, stream=stream)

        scale_out = torch.empty(C, dtype=torch.float16, device=device)
        shift_out = torch.empty(C, dtype=torch.float16, device=device)
        bn_block_dim = C // VEC_WIDTH
        bn_params_launch(mean_out, var_out, weight, bias,
                         scale_out, shift_out, bn_block_dim, VEC_WIDTH, stream=stream)
        return scale_out, shift_out

    def _apply_nhwc_bn(self, x_nhwc, weight, bias, relu=False):
        C = x_nhwc.shape[1]
        total = x_nhwc.numel()
        stream = torch.cuda.current_stream()
        scale, shift = self._compute_bn_stats_and_params(x_nhwc, weight, bias, x_nhwc.device, stream)
        x_flat = x_nhwc.contiguous().view(-1)
        output = torch.empty_like(x_flat)
        C_div_vec = C // VEC_WIDTH
        if relu:
            nhwc_bn_relu_launch(x_flat, scale, shift, output, total, C_div_vec, BLOCK_DIM, VEC_WIDTH, stream=stream)
        else:
            nhwc_bn_launch(x_flat, scale, shift, output, total, C_div_vec, BLOCK_DIM, VEC_WIDTH, stream=stream)
        return output.view(x_nhwc.shape)
"""

import math
import torch
import torch.nn.functional as F

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, vector, gpu, range_constexpr, buffer_ops
from flydsl.expr.typing import T
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.utils.smem_allocator import SmemAllocator, SmemPtr
from flydsl.runtime.device import get_rocm_arch
from flydsl.expr.arith import ArithValue

BLOCK_DIM = 256
VEC_WIDTH = 8
WARP_SIZE = 64

# ============================================================================
# 1. BN Stats Kernel — row-wise sum & sum_sq on (C, M) fp16
# ============================================================================

def build_bn_stats_kernel_fp16(M_val):
    """Build a BN stats kernel for fp16 (C, M) row data.

    Each block processes one row (one channel).
    Loads vec<4xi16>, bitcasts to vec<4xf16>, extends to fp32 for accumulation.
    Uses wave-shuffle + shared-memory block reduction for sum and sum_sq.
    Final: mean = sum/M, var = sum_sq/M - mean*mean.

    Returns a launcher function:
        bn_stats_launch(A, MeanOut, VarOut, C_dim, stream=stream)
    where A is (C*M,) fp16 flattened row-major, MeanOut/VarOut are (C,) fp32.
    """
    arch = get_rocm_arch()
    LOAD_VW = 4
    tile_cols = BLOCK_DIM * LOAD_VW
    num_full_tiles = M_val // tile_cols
    remainder = M_val % tile_cols

    RED_SLOTS = max(1, (BLOCK_DIM + WARP_SIZE - 1) // WARP_SIZE)

    allocator = SmemAllocator(None, arch=arch, global_sym_name=f"smem_bn_stats_fp16_{M_val}")
    f32_bytes = 4
    red_offset_sum = allocator._align(allocator.ptr, 16)
    allocator.ptr = red_offset_sum + RED_SLOTS * f32_bytes
    red_offset_sq = allocator._align(allocator.ptr, 16)
    allocator.ptr = red_offset_sq + RED_SLOTS * f32_bytes

    inv_m = 1.0 / float(M_val)

    @flyc.kernel
    def bn_stats_kernel(
        A: fx.Tensor,
        MeanOut: fx.Tensor,
        VarOut: fx.Tensor,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        fm_fast = arith.FastMathFlags.fast
        compute_type = T.f32
        c_zero_f = arith.constant(0.0, type=compute_type)

        base_ptr = allocator.get_base()
        s_sum = SmemPtr(base_ptr, red_offset_sum, T.f32, shape=(RED_SLOTS,))
        s_sq = SmemPtr(base_ptr, red_offset_sq, T.f32, shape=(RED_SLOTS,))
        s_sum.get()
        s_sq.get()

        def wave_reduce_sum(x):
            width_i32 = fx.Int32(WARP_SIZE)
            w = x
            for _sh_exp in range_constexpr(int(math.log2(WARP_SIZE))):
                off = fx.Int32(WARP_SIZE // (2 << _sh_exp))
                peer = w.shuffle_xor(off, width_i32)
                w = w.addf(peer, fastmath=fm_fast)
            return w

        def block_reduce_sum(val, s_buf):
            if RED_SLOTS == 1:
                return wave_reduce_sum(val)

            lane = tid % WARP_SIZE
            wave = tid // WARP_SIZE

            w = wave_reduce_sum(val)

            if lane == fx.Int32(0):
                wave_idx = arith.index_cast(T.index, wave)
                s_buf.store(w, [wave_idx])
            gpu.barrier()

            if wave == fx.Int32(0):
                in_range = lane < RED_SLOTS
                lane_safe = in_range.select(lane, fx.Int32(0))
                lane_safe_idx = arith.index_cast(T.index, lane_safe)
                v = s_buf.load([lane_safe_idx])
                z = c_zero_f
                ww = in_range.select(v, z)
                ww = wave_reduce_sum(ww)

                if lane == fx.Int32(0):
                    c0_idx = fx.Index(0)
                    s_buf.store(ww, [c0_idx])
            gpu.barrier()

            c0_idx = fx.Index(0)
            return s_buf.load([c0_idx])

        vec_type_f16_4 = T.vec(LOAD_VW, T.f16)
        vec_type_f32_4 = T.vec(LOAD_VW, T.f32)

        a_rsrc = buffer_ops.create_buffer_resource(A, max_size=True)
        mean_rsrc = buffer_ops.create_buffer_resource(MeanOut, max_size=True)
        var_rsrc = buffer_ops.create_buffer_resource(VarOut, max_size=True)

        row_soffset = ArithValue(bid) * (M_val * 2)
        thr_col_elem = ArithValue(tid) * LOAD_VW

        thread_sum = c_zero_f
        thread_sq = c_zero_f

        for tile_i in range_constexpr(num_full_tiles):
            col_elem = thr_col_elem + (tile_i * tile_cols)
            raw = buffer_ops.buffer_load(a_rsrc, col_elem, vec_width=LOAD_VW,
                                         dtype=T.i16, soffset_bytes=row_soffset)
            x_f16 = raw.bitcast(vec_type_f16_4)
            x_f32 = arith.extf(vec_type_f32_4, x_f16)
            red_sum = vector.reduction(compute_type, vector.CombiningKind.ADD,
                                       x_f32, fastmath=fm_fast)
            x_sq = ArithValue(x_f32) * x_f32
            red_sq = vector.reduction(compute_type, vector.CombiningKind.ADD,
                                      x_sq, fastmath=fm_fast)
            thread_sum = thread_sum + red_sum
            thread_sq = thread_sq + red_sq

        if remainder > 0:
            thread_start = num_full_tiles * tile_cols + ArithValue(tid) * LOAD_VW
            in_bounds = thread_start < fx.Int32(M_val)
            if in_bounds:
                col_elem = thr_col_elem + (num_full_tiles * tile_cols)
                raw = buffer_ops.buffer_load(a_rsrc, col_elem, vec_width=LOAD_VW,
                                             dtype=T.i16, soffset_bytes=row_soffset)
                x_f16 = raw.bitcast(vec_type_f16_4)
                x_f32 = arith.extf(vec_type_f32_4, x_f16)
                red_sum = vector.reduction(compute_type, vector.CombiningKind.ADD,
                                           x_f32, fastmath=fm_fast)
                x_sq = ArithValue(x_f32) * x_f32
                red_sq = vector.reduction(compute_type, vector.CombiningKind.ADD,
                                          x_sq, fastmath=fm_fast)
                thread_sum = thread_sum + red_sum
                thread_sq = thread_sq + red_sq

        global_sum = block_reduce_sum(thread_sum, s_sum)
        global_sq = block_reduce_sum(thread_sq, s_sq)

        if tid == fx.Int32(0):
            c_inv_m = arith.constant(inv_m, type=compute_type)
            mean_val = ArithValue(global_sum) * c_inv_m
            var_val = ArithValue(global_sq) * c_inv_m - ArithValue(mean_val) * mean_val
            buffer_ops.buffer_store(mean_val, mean_rsrc, ArithValue(bid))
            buffer_ops.buffer_store(var_val, var_rsrc, ArithValue(bid))

    @flyc.jit
    def bn_stats_launch(
        A: fx.Tensor, MeanOut: fx.Tensor, VarOut: fx.Tensor,
        C_dim: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()
        idx_c = arith.index_cast(T.index, C_dim)
        bn_stats_kernel(A, MeanOut, VarOut).launch(
            grid=(idx_c, 1, 1), block=(BLOCK_DIM, 1, 1), stream=stream)

    return bn_stats_launch


# ============================================================================
# 2. BN Params Kernel — scale = w*rsqrt(var+eps), shift = b - mean*scale
# ============================================================================

@flyc.kernel
def bn_params_kernel(
    Mean: fx.Tensor, Var: fx.Tensor,
    Weight: fx.Tensor, Bias: fx.Tensor,
    Scale: fx.Tensor, Shift: fx.Tensor,
    block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int],
):
    tid = fx.thread_idx.x

    copy_bits_f32 = vec_width * 32
    RegTyF32 = fx.MemRefType.get(T.f32, fx.LayoutType.get(vec_width, 1), fx.AddressSpace.Register)
    reg_layout = fx.make_layout(vec_width, 1)
    copyAtomF32 = fx.make_copy_atom(fx.UniversalCopy(copy_bits_f32), fx.Float32)

    tM = fx.logical_divide(Mean, fx.make_layout(vec_width, 1))
    tV = fx.logical_divide(Var, fx.make_layout(vec_width, 1))

    rM = fx.memref_alloca(RegTyF32, reg_layout)
    rV = fx.memref_alloca(RegTyF32, reg_layout)
    fx.copy_atom_call(copyAtomF32, fx.slice(tM, (None, tid)), rM)
    fx.copy_atom_call(copyAtomF32, fx.slice(tV, (None, tid)), rV)
    vM = fx.memref_load_vec(rM)
    vV = fx.memref_load_vec(rV)

    copy_bits_f16 = vec_width * 16
    RegTyF16 = fx.MemRefType.get(T.f16, fx.LayoutType.get(vec_width, 1), fx.AddressSpace.Register)
    copyAtomF16 = fx.make_copy_atom(fx.UniversalCopy(copy_bits_f16), fx.Float16)

    tW = fx.logical_divide(Weight, fx.make_layout(vec_width, 1))
    tB = fx.logical_divide(Bias, fx.make_layout(vec_width, 1))

    rW = fx.memref_alloca(RegTyF16, reg_layout)
    rB = fx.memref_alloca(RegTyF16, reg_layout)
    fx.copy_atom_call(copyAtomF16, fx.slice(tW, (None, tid)), rW)
    fx.copy_atom_call(copyAtomF16, fx.slice(tB, (None, tid)), rB)
    vW_f16 = fx.memref_load_vec(rW)
    vB_f16 = fx.memref_load_vec(rB)

    vec_ty_f32 = T.vec(vec_width, T.f32)
    vW = arith.extf(vec_ty_f32, vW_f16)
    vB = arith.extf(vec_ty_f32, vB_f16)

    eps_vec = vector.broadcast(vec_ty_f32, arith.constant(1e-5, type=T.f32))
    var_eps = arith.addf(vV, eps_vec)
    rsqrt_var = fx.math.rsqrt(var_eps)
    scale_f32 = arith.mulf(vW, rsqrt_var)
    shift_f32 = arith.subf(vB, arith.mulf(vM, scale_f32))

    vec_ty_f16 = T.vec(vec_width, T.f16)
    scale_f16 = ArithValue(scale_f32).truncf(vec_ty_f16)
    shift_f16 = ArithValue(shift_f32).truncf(vec_ty_f16)

    tS = fx.logical_divide(Scale, fx.make_layout(vec_width, 1))
    tSh = fx.logical_divide(Shift, fx.make_layout(vec_width, 1))

    rS = fx.memref_alloca(RegTyF16, reg_layout)
    rSh = fx.memref_alloca(RegTyF16, reg_layout)
    fx.memref_store_vec(scale_f16, rS)
    fx.memref_store_vec(shift_f16, rSh)
    fx.copy_atom_call(copyAtomF16, rS, fx.slice(tS, (None, tid)))
    fx.copy_atom_call(copyAtomF16, rSh, fx.slice(tSh, (None, tid)))


@flyc.jit
def bn_params_launch(
    Mean: fx.Tensor, Var: fx.Tensor,
    Weight: fx.Tensor, Bias: fx.Tensor,
    Scale: fx.Tensor, Shift: fx.Tensor,
    block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    bn_params_kernel(Mean, Var, Weight, Bias, Scale, Shift, block_dim, vec_width).launch(
        grid=(1, 1, 1), block=(block_dim, 1, 1), stream=stream)


# ============================================================================
# 3. NHWC BN Apply kernels — out = x*scale + shift (± ReLU)
# ============================================================================

@flyc.kernel
def nhwc_bn_relu_kernel(
    Input: fx.Tensor, Scale: fx.Tensor, Shift: fx.Tensor, Output: fx.Tensor,
    C_div_vec: fx.Constexpr[int],
    block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int],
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

    copy_bits = vec_width * 16
    RegTy = fx.MemRefType.get(T.f16, fx.LayoutType.get(vec_width, 1), fx.AddressSpace.Register)
    reg_layout = fx.make_layout(vec_width, 1)
    copyAtom = fx.make_copy_atom(fx.UniversalCopy(copy_bits), fx.Float16)

    rI = fx.memref_alloca(RegTy, reg_layout)
    fx.copy_atom_call(copyAtom, fx.slice(tI, (None, tid)), rI)
    vI = fx.memref_load_vec(rI)

    global_vec_idx = bid * fx.Int32(block_dim) + tid
    sc_idx = global_vec_idx % fx.Int32(C_div_vec)

    tS = fx.logical_divide(Scale, fx.make_layout(vec_width, 1))
    tSh = fx.logical_divide(Shift, fx.make_layout(vec_width, 1))

    rS = fx.memref_alloca(RegTy, reg_layout)
    rSh = fx.memref_alloca(RegTy, reg_layout)
    fx.copy_atom_call(copyAtom, fx.slice(tS, (None, sc_idx)), rS)
    fx.copy_atom_call(copyAtom, fx.slice(tSh, (None, sc_idx)), rSh)

    vS = fx.memref_load_vec(rS)
    vSh = fx.memref_load_vec(rSh)

    vO = arith.addf(arith.mulf(vI, vS), vSh)
    vec_ty = T.vec(vec_width, T.f16)
    zero_vec = vector.broadcast(vec_ty, arith.constant(0.0, type=T.f16))
    vO = arith.maximumf(vO, zero_vec)

    rO = fx.memref_alloca(RegTy, reg_layout)
    fx.memref_store_vec(vO, rO)
    fx.copy_atom_call(copyAtom, rO, fx.slice(tO, (None, tid)))


@flyc.jit
def nhwc_bn_relu_launch(
    Input: fx.Tensor, Scale: fx.Tensor, Shift: fx.Tensor, Output: fx.Tensor,
    total: fx.Int32, C_div_vec: fx.Constexpr[int],
    block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    tile_elems = block_dim * vec_width
    grid_x = (total + tile_elems - 1) // tile_elems
    nhwc_bn_relu_kernel(Input, Scale, Shift, Output, C_div_vec, block_dim, vec_width).launch(
        grid=(grid_x, 1, 1), block=(block_dim, 1, 1), stream=stream)


@flyc.kernel
def nhwc_bn_kernel(
    Input: fx.Tensor, Scale: fx.Tensor, Shift: fx.Tensor, Output: fx.Tensor,
    C_div_vec: fx.Constexpr[int],
    block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int],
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

    copy_bits = vec_width * 16
    RegTy = fx.MemRefType.get(T.f16, fx.LayoutType.get(vec_width, 1), fx.AddressSpace.Register)
    reg_layout = fx.make_layout(vec_width, 1)
    copyAtom = fx.make_copy_atom(fx.UniversalCopy(copy_bits), fx.Float16)

    rI = fx.memref_alloca(RegTy, reg_layout)
    fx.copy_atom_call(copyAtom, fx.slice(tI, (None, tid)), rI)
    vI = fx.memref_load_vec(rI)

    global_vec_idx = bid * fx.Int32(block_dim) + tid
    sc_idx = global_vec_idx % fx.Int32(C_div_vec)

    tS = fx.logical_divide(Scale, fx.make_layout(vec_width, 1))
    tSh = fx.logical_divide(Shift, fx.make_layout(vec_width, 1))

    rS = fx.memref_alloca(RegTy, reg_layout)
    rSh = fx.memref_alloca(RegTy, reg_layout)
    fx.copy_atom_call(copyAtom, fx.slice(tS, (None, sc_idx)), rS)
    fx.copy_atom_call(copyAtom, fx.slice(tSh, (None, sc_idx)), rSh)

    vS = fx.memref_load_vec(rS)
    vSh = fx.memref_load_vec(rSh)

    vO = arith.addf(arith.mulf(vI, vS), vSh)

    rO = fx.memref_alloca(RegTy, reg_layout)
    fx.memref_store_vec(vO, rO)
    fx.copy_atom_call(copyAtom, rO, fx.slice(tO, (None, tid)))


@flyc.jit
def nhwc_bn_launch(
    Input: fx.Tensor, Scale: fx.Tensor, Shift: fx.Tensor, Output: fx.Tensor,
    total: fx.Int32, C_div_vec: fx.Constexpr[int],
    block_dim: fx.Constexpr[int], vec_width: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    tile_elems = block_dim * vec_width
    grid_x = (total + tile_elems - 1) // tile_elems
    nhwc_bn_kernel(Input, Scale, Shift, Output, C_div_vec, block_dim, vec_width).launch(
        grid=(grid_x, 1, 1), block=(block_dim, 1, 1), stream=stream)
