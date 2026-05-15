# Optimize Sparse Attention Decode Triton Kernel

You are an expert GPU kernel optimization engineer. Your task is to optimize the MLA (Multi-head Latent Attention) sparse attention **decode** Triton kernel step by step, starting from the initial naive implementation in `tests/triton_mla_kernels_decode_optimized.py`.

## Starting Point

At this point `tests/triton_mla_kernels_decode_optimized.py` (320 lines) contains:

- A Triton kernel `_sparse_decode_attn_kernel` with:
  - Fixed block sizes: BLOCK_H=64, BLOCK_N=128, BLOCK_D=128
  - Grid: `(total_tokens, cdiv(h_q, BLOCK_H))`
  - Online softmax using `exp2` with `LOG2E = 1.4426950408889634`
  - d_qk chunked via inner loop over BLOCK_D=128
  - d_v uses **4 explicit accumulators** (`acc_0..acc_3` each `[BLOCK_H, BLOCK_D]`)
  - All computation in float32
  - Reads from pre-gathered float32 `KV` and bool `InvalidMask` tensors

- A Python wrapper `triton_sparse_attn_decode()` that:
  - Calls `process_kv_scope()` per scope using `index_select` to pre-gather KV into `[b*s_q, topk, d_qk]`
  - If `extra_kv_scope` exists, `torch.cat` main and extra gathered KV together
  - Converts to float32, replaces NaN with `gathered_kv[gathered_kv != gathered_kv] = 0.0`
  - Calls `.contiguous()` on all inputs
  - Routes to Triton (topk <= 8192) or PyTorch fallback (topk > 8192)
  - Does attn_sink and lonely-query post-processing in Python

- The pure-Python reference decode also exists in `tests/triton_mla_kernels.py` (`triton_sparse_attn_decode`) which uses `torch.logsumexp` + `torch.exp` matmul -- no Triton kernel at all.

Available for validation:
- **Reference**: `tests/ref.py` -> `ref_sparse_attn_decode()`
- **Unit test**: `tests/test_flash_mla_sparse_decoding_triton_v1.py` (286 lines, unchanged throughout all optimizations)
- **Target GPU**: AMD MI355X (CDNA4, 256 CUs, 8 TB/s bandwidth)

## Architecture Context

MLA (Multi-head Latent Attention) stores K and V concatenated: `kv[..., :d_v]` is V, the full `kv[..., :d_qk]` is used for QK score. Two model configurations:

| | MODEL1 (d_qk=512) | V3.2 (d_qk=576) |
|---|---|---|
| d_nope | 448 | 512 |
| d_rope | 64 | 64 |
| d_v | 512 | 512 |
| h_q | 64 or 128 | 128 |
| Dual scope | Yes (main + extra KV cache) | No (single scope only) |

Decode supports **dual KV scopes**: a main scope and an optional extra scope with independent KV caches, block sizes, topk values, and topk_lengths. Results must be combined via online softmax.

## Design Philosophy

1. **Fuse everything possible into one kernel.** Decode is memory-bandwidth-bound. Every intermediate buffer materialized in global memory costs a full read+write pass. The ideal is: read FP8 from KV cache -> produce bf16 output in one kernel launch.

2. **Separate MODEL1 and V3.2 code paths.** The two models have fundamentally different data layouts (E8M0 scales vs float32 scales, different byte packing). Trying to handle both in one kernel adds constexpr branches and register pressure for no benefit.

3. **Adaptive dispatch over fixed configs.** Decode workloads vary by 100x (batch 2 vs 256, topk 128 vs 16384). Use autotuning during development to find optimal configs, and benchmark-driven heuristics to route workloads to the right kernel variant.

4. **Split-K for parallelism on large topk.** When topk is large, a single kernel CTA must iterate over all KV tokens sequentially, leaving most SMs idle. Splitting along the K dimension exposes inter-SM parallelism at the cost of a cheap combine step.

5. **Minimize Python overhead for small batches.** For batch=2, kernel launch overhead and `torch.empty()` allocator cost can dominate. Use buffer pools, pre-computed strides, and fixed (non-autotuned) configs to keep Python-side overhead minimal.

## Optimization Roadmap

Follow these phases **in order**. Each phase is independently verifiable. Run correctness tests after each step.

Large-topk workloads can trigger GPU OOM and wedge the device — see [OOM Avoidance Strategies](#oom-avoidance-strategies) for the three defense layers (token chunking, BF16 buffers, Split-K) that must be applied throughout.

---

### Stage 1: Foundation (Phases 1-3)

Establish the kernel infrastructure: autotuning, in-kernel post-processing, and BF16 compute.

---

#### Phase 1: Autotuning + Fixed Configs

**Goal**: Let Triton search for optimal tile sizes, but skip autotune overhead for tiny workloads.

**What to do**:
1. Add `@triton.autotune` with configs covering:
   - BLOCK_H: [16, 32, 64], BLOCK_N: [64, 128], num_warps: [4, 8], num_stages: [1]
   - Key: `['total_tokens', 'h_q', 'total_topk', 'd_qk']`
   - Grid: `lambda meta: (total_tokens, triton.cdiv(h_q, meta['BLOCK_H']))`

2. After benchmarking, create a **non-autotuned kernel copy** with the winning fixed config: `BLOCK_H=16, BLOCK_N=64, num_warps=4, num_stages=1`.

3. Define workload size categories and route:
```python
def _get_workload_size_category(total_tokens, topk):
    total_elements = total_tokens * topk
    if total_elements < 10_000:     return 0   # tiny -> fixed config
    elif total_elements < 100_000:  return 1   # small -> autotuned
    elif total_elements < 1_000_000: return 2  # medium
    else:                           return 3   # large
```
   Include `workload_size_cat` in autotune key to prevent cross-contamination.

**Why**: Decode workloads vary 100x (batch 2 vs 256, topk 128 vs 16384). One fixed config can't serve all, but autotuning has multi-second first-run compilation overhead that dominates for tiny workloads.

---

#### Phase 2: Fuse Post-processing into Kernel

**Goal**: Move attn_sink scaling and lonely-query handling from Python into the Triton kernel.

**What to do**:
1. Add `HAS_ATTN_SINK: tl.constexpr` and `AttnSink` pointer to kernel signature.
2. At kernel end, after computing output and LSE via online softmax:
```python
if HAS_ATTN_SINK:
    attn_sink_val = tl.load(AttnSink + offs_h, mask=mask_h, other=0.0)
    # Decode uses multiplicative sigmoid-like correction (NOT logsumexp merge):
    #   output *= 1 / (1 + exp(attn_sink - lse))
    # Which is: output *= l_i / (l_i + exp2((attn_sink - m_i) * LOG2E))
    exp_sink = tl.math.exp2((attn_sink_val - m_i) * LOG2E)
    denominator = l_i + exp_sink
    output_scale = tl.where(l_i == 0.0, 0.0, l_i / denominator)
    acc_0 *= output_scale[:, None]
    acc_1 *= output_scale[:, None]
    acc_2 *= output_scale[:, None]
    acc_3 *= output_scale[:, None]
```

3. Handle lonely queries (l_i == 0): zero output, set LSE to +inf.
4. Delete the Python-side post-processing code (attn_sink scaling + lonely_q_mask).

**Important**: Decode uses `output *= 1/(1 + exp(attn_sink - lse))` which is a sigmoid-like multiplicative correction. This differs from prefill's logsumexp merge.

**Why**: Eliminates two Python-side full-tensor passes (attn_sink scaling + lonely query masking) and their associated kernel launches.

---

#### Phase 3: BF16 Compute

**Goal**: Use bfloat16 for dot products to leverage tensor core throughput.

**What to do**:
1. Cast Q and K loads to `tl.bfloat16` before `tl.dot`:
```python
# Before: q_chunk = tl.load(...).to(tl.float32)
# After:  q_chunk = tl.load(...).to(tl.bfloat16)
```
2. Cast `p` to `tl.bfloat16` before `tl.dot(p, v)`
3. Accept bf16 inputs directly (remove Python-side `.float()` conversion)
4. Keep online softmax state (`m_i`, `l_i`, `qk`) in float32 for precision
5. Store output as bf16

**Why**: BF16 tensor core throughput is 2x float32 on CDNA4. The QK dot product and P*V accumulation are the compute-bound parts.

---

### Stage 2: FP8 & Gather Optimization (Phases 4-5)

Replace Python-side gather with Triton kernels that read directly from the FP8 quantized KV cache.

---

#### Phase 4: FP8 KV Cache with Triton Gather+Dequantize

**Goal**: Replace Python-side `index_select` on bf16 KV with a Triton kernel that gathers from FP8 quantized KV cache and dequantizes to bf16.

**What to do**:

The KV cache is stored as FP8 (float8_e4m3fn) with per-tile scales. Two data formats:

**MODEL1 layout (d_qk=512)**:
- Per-token data: 576 bytes = 448 bytes FP8 nope (7 tiles x 64) + 128 bytes RoPE (64 x bf16 stored as byte pairs)
- Per-token scales: 8 bytes = 7 x uint8 (E8M0 format) + 1 padding byte
- Scales stored at offset `block_size * 576` within each block
- E8M0 dequantization: `scale = exp2(uint8_value - 127.0)` (power-of-2 exponent)
- tile_size=64, num_tiles=7

**V3.2 layout (d_qk=576)**:
- Per-token data: 656 bytes = 512 bytes FP8 nope (4 tiles x 128) + 16 bytes scales (4 x float32) + 128 bytes RoPE
- tile_size=128, num_tiles=4
- Scales are float32, inline with data

**RoPE byte reconstruction** (both models):
```python
rope_lo = tl.load(ptr, ...)      # low byte
rope_hi = tl.load(ptr + 1, ...)  # high byte
rope_uint16 = rope_lo.to(tl.uint16) | (rope_hi.to(tl.uint16) << 8)
rope_bf16 = rope_uint16.to(tl.bfloat16, bitcast=True)
```

1. Write a Triton gather+dequant kernel for each model:
   - Grid: 1D `(cdiv(total_tokens * topk, BLOCK_TK),)` -- each program handles BLOCK_TK (token, topk) pairs
   - For each index: compute `block_idx = index // block_size`, `offset = index % block_size`
   - Load FP8 data from the block, load scale, dequantize, write bf16 to output buffer
   - Use int64 pointer arithmetic to avoid overflow for large KV caches
2. Add `@triton.autotune` on BLOCK_TK, keyed on `['total_tokens', 'topk', 'workload_size_cat']`
3. Add NaN clamping inline: `tl.where(val != val, 0.0, val)` + `tl.maximum(tl.minimum(val, 65504.0), -65504.0)`

**Why**: FP8 KV cache halves memory bandwidth (1 byte vs 2 bytes per element). Decode is memory-bandwidth-bound, so this directly translates to significant speedup. Moving gather+dequant into Triton replaces ~5-10 separate PyTorch CUDA kernels with one.

---

#### Phase 5: Eliminate Python-side Gather Operations

**Goal**: Remove all remaining Python tensor operations before kernel launch.

**What to do**:
1. **Online softmax across scopes**: Instead of `torch.cat([main_kv, extra_kv])`, process main and extra KV scopes sequentially sharing the same online softmax state (m_i, l_i, acc_0..3). Create `_fused_sparse_decode_kernel_dual_scope` with two sequential inner loops -- first over topk_main, then topk_extra.

2. **Unified buffer**: Pre-allocate a single `gathered_kv[total_tokens, topk_main + topk_extra, d_qk]` and pass `k_offset` to the gather kernels so main writes at `[:, 0:topk_main, :]` and extra at `[:, topk_main:, :]`.

3. **Fuse topk_length masking into gather kernel**: Add `HAS_TOPK_LENGTH: tl.constexpr`. Inside the kernel, load `topk_length[batch_idx]` and compute `is_invalid |= (k_idx >= topk_len)`. Also fuse writing the invalid_mask alongside gathered KV data.

4. **Fuse NaN handling into gather kernel**: Replace the Python-side `gathered_kv[gathered_kv != gathered_kv] = 0.0` with inline `tl.where(val != val, 0.0, val)` inside the gather kernel. This eliminates a full read+write pass over the KV buffer.

5. **Eliminate contiguity copies**: Remove `gathered_kv.contiguous()` calls (gather kernels always write contiguous output). Replace with assertions.

6. **Reuse tensors for unused kernel arguments**: When `extra_kv_scope` is None, pass `kv_main` as a dummy placeholder (never accessed when `HAS_EXTRA_KV=False`). Avoid `torch.empty(1, ...)` allocations.

**Why**: Each eliminated Python operation removes a kernel launch + memory allocation + global memory pass. The `torch.cat` for dual scope is especially expensive for large topk.

---

### Stage 3: Scaling to Large TopK (Phases 6-7)

Handle topk > 8192 safely (no OOM, no PyTorch fallback) and split the codebase by model variant.

---

#### Phase 6: Chunked Attention for Large TopK

**Goal**: Handle topk > 8192 without falling back to PyTorch.

**What to do**:
1. Fix int32 pointer overflow: cast `pid_t.to(tl.int64)` and `stride.to(tl.int64)` for all pointer arithmetic in the attention kernel. This makes the kernel safe for arbitrary topk sizes.

2. For `buffer > 2GB`: chunk along the token dimension using actual memory constraints (not arbitrary thresholds):
```python
def compute_token_ranges(total_tokens, total_topk, d_qk):
    max_buffer_bytes = 2 * 1024 * 1024 * 1024  # 2 GB
    bytes_per_token = total_topk * d_qk * 2  # bf16
    max_tokens_per_chunk = max(1, max_buffer_bytes // bytes_per_token)
    # Return list of (start, end) token ranges
```

3. For very large topk within a single chunk: use chunked KV processing with online softmax combination:
```python
max_lse = max(lse_a, lse_b)
out = out_a * exp(lse_a - max_lse) + out_b * exp(lse_b - max_lse)
out /= exp(lse_a - max_lse) + exp(lse_b - max_lse)
```

4. Delete the PyTorch fallback path entirely.

**Why**: The v1 kernel falls back to pure PyTorch `logsumexp + matmul` for topk > 8192. Chunked Triton is 5-10x faster and doesn't require materializing the full attention weight matrix.

---

#### Phase 7: Separate MODEL1 and V3.2 Code Paths

**Goal**: Split the monolithic kernel file into model-specific modules for independent optimization.

**What to do**:
1. Create module structure:
   - `triton_mla_kernels_decode_common.py` (~400 lines): shared attention kernel (`_unified_sparse_decode_kernel`), autotune helpers, `compute_token_ranges()`, workload categorization
   - `triton_mla_kernels_decode_model1.py` (~600 lines): MODEL1 (d_qk=512) specific gather+dequant kernels with 7x64 FP8 tiles and E8M0 uint8 scales
   - `triton_mla_kernels_decode_v32.py` (~400 lines): V3.2 (d_qk=576) specific gather+dequant kernels with 4x128 tiles and float32 scales
   - `triton_mla_kernels_decode_optimized.py` becomes a thin dispatcher (~60 lines) that routes by d_qk

2. The dispatcher:
```python
def triton_sparse_attn_decode(q, kv_scope, extra_kv_scope, sm_scale, d_v=512, attn_sink=None):
    d_qk = q.shape[-1]
    if d_qk == 512:   return _triton_sparse_attn_decode_model1(...)
    elif d_qk == 576:  return _triton_sparse_attn_decode_v32(...)
    else: raise ValueError(f"Unsupported d_qk: {d_qk}")
```

3. Simplify to FP8-only: remove BF16 KV cache branches. Assume `blocked_k_quantized is not None` unconditionally.

**Why**: MODEL1 and V3.2 have fundamentally different data layouts. Separating them enables model-specific optimizations (autotune configs, tile sizes, scale loading patterns) without cross-contamination. It also reduces compilation overhead (fewer constexpr branches = fewer kernel variants compiled).

---

### Stage 4: Kernel Fusion (Phases 8-11)

Fuse gather+dequant+attention into a single kernel to eliminate intermediate buffers -- the most impactful optimization stage.

---

#### Phase 8: Attention Kernel Enhancement

**Goal**: Expand autotune configs and improve the attention kernel.

**What to do**:
1. Add larger BLOCK_N options (256, 512) for high-topk workloads
2. Add BLOCK_H options spanning 8 to 128
3. Add CDNA4-targeted configs: 8 warps with large BLOCK_N
4. Add fixed-config kernel variant for small workloads (bypass autotune)
5. Batched scale loading: in gather+dequant kernels, load ALL 7 E8M0 scales upfront before the tile loop (instruction-level parallelism):
```python
scale_0 = tl.load(scale_ptr + 0, ...)
scale_1 = tl.load(scale_ptr + 1, ...)
...
scale_6 = tl.load(scale_ptr + 6, ...)
# Then process each tile with its pre-loaded scale
```
6. Pre-compute base pointers outside the tile loop to reduce redundant pointer arithmetic

**Why**: Large topk benefits from larger BLOCK_N (fewer loop iterations, better coalescing). Batched scale loading exposes all loads to the compiler for ILP. Pre-computed pointers reduce per-tile instruction count.

---

#### Phase 9: 1D Fused Gather Kernel for Dual Scope

**Goal**: Replace two separate kernel launches (main + extra gather) with a single 1D fused kernel.

**What to do**:
1. Create `_gather_dequant_model1_1d_fused_kernel`:
   - Compute work items: `num_main_pids = cdiv(total_tokens * topk_main, BLOCK_TK)`, `num_extra_pids = cdiv(total_tokens * topk_extra, BLOCK_TK)`
   - Launch 1D grid: `(num_main_pids + num_extra_pids,)`
   - Inside kernel, branch on `pid < num_main_pids` to select scope

2. Output to a unified buffer: main writes to `[:, 0:topk_main, :]`, extra writes to `[:, topk_main:, :]`

3. Dispatch threshold: use 1D fused when `total_elements < 150,000`. Larger workloads use two separate launches (autotuner works better per-scope).

4. Handle the edge case where `HAS_TOPK_LENGTH_MAIN != HAS_TOPK_LENGTH_EXTRA`: fall back to two separate launches (the constexpr branching gets confused when the two scopes differ).

**Why**: The 2D grid `(max_work, 2)` alternative wastes thread blocks when main and extra topk differ greatly (e.g., topk_main=128, topk_extra=1024 pads main to 1024 with empty blocks). The 1D layout ensures every thread block does useful work.

---

#### Phase 10: Fused Gather+Dequant+Attention Kernel

**Goal**: Fuse gather, dequantization, and attention into a single kernel -- eliminate the intermediate KV buffer entirely. This is the most impactful optimization.

**What to do**:

1. Create `_fused_gather_attn_model1_kernel` in `triton_mla_kernels_decode_fused.py`:
   - Inside the BLOCK_N loop over topk:
     a. Load block indices from `indices_in_kvcache`
     b. Compute `block_idx = index // block_size`, `offset = index % block_size`
     c. Load FP8 KV data directly from the block cache
     d. Load and apply dequantization scales (all 7 scales pre-loaded)
     e. Reconstruct RoPE from byte pairs
     f. Compute QK dot product chunk by chunk
     g. Update online softmax accumulators
     h. Accumulate P*V

2. **Tile the d_qk dimension** with 8 explicit tile accumulators:
   - 7 tiles for nope (each 64 elements with FP8 data + E8M0 scale)
   - 1 tile for rope (64 elements from byte-pair bf16 reconstruction)
   - Q is loaded once per head block, KV is streamed in blocks of BLOCK_N

3. Create shared helper function `_process_kv_block_and_update_acc` (as `@triton.jit`) to avoid duplicating the tile-processing code between single and dual scope kernels.

4. **NaN/overflow clamping** after dequantization:
```python
dequant = tl.where(dequant != dequant, 0.0, dequant)  # NaN -> 0
dequant = tl.maximum(tl.minimum(dequant, 65504.0), -65504.0)  # BF16 range
```

5. Create **dual-scope variant** `_fused_gather_attn_model1_dual_scope_kernel`:
   - Process main scope first (loop over topk_main), then extra scope (loop over topk_extra)
   - Both loops share the same online softmax state (m_i, l_i, acc)
   - Accepts separate KV caches, indices, block sizes for each scope

6. Add `@triton.autotune` with configs:
   - Single-scope: BLOCK_H=[16,32,64,128], BLOCK_N=[64,128,256], num_warps=4, num_stages=1
   - Dual-scope: similar, with key including `[total_tokens, h_q, topk_main, topk_extra]`

7. **Batch-load KV tiles**: Load ALL 7 nope tiles and the rope tile first, THEN dequantize and compute. This separates the load phase from compute phase, allowing the GPU memory subsystem to pipeline loads while dot-product units are being set up.

**Dispatch rules** (from benchmarking):
```python
def _should_use_fused_single_scope(topk, h_q, total_tokens):
    return topk < 8192  # 2-phase wins for very large topk

def _should_use_fused_dual_scope(total_tokens, h_q, total_topk):
    if total_tokens <= 4:                              return True
    if h_q <= 64 and total_topk <= 800:                return total_tokens <= 256
    if h_q <= 64 and total_topk >= 1024:               return total_tokens <= 128
    return False
```

**Why**: The separate gather+attend path materializes a `[total_tokens, topk, d_qk]` bf16 buffer in global memory. The fused kernel reads FP8 data once from cache and produces output directly -- cutting global memory traffic by ~3x.

---

#### Phase 11: Grid Swap for Cache Locality

**Goal**: Improve L1/L2 cache hit rate by reordering thread block dispatch.

**What to do**:
1. Swap grid dimensions in ALL fused kernels from `(total_tokens, cdiv(h_q, BLOCK_H))` to `(cdiv(h_q, BLOCK_H), total_tokens)`:
```python
# Before: pid_t = tl.program_id(0), pid_h = tl.program_id(1)
# After:  pid_h = tl.program_id(0), pid_t = tl.program_id(1)
grid = lambda meta: (triton.cdiv(h_q, meta["BLOCK_H"]), total_tokens)
```

2. Apply to both single-scope and dual-scope fused kernels.

**Why**: On AMD CDNA GPUs, `tl.program_id(0)` is the fastest-varying dimension in SM dispatch. Making `pid_h` fast-varying means consecutive CTAs process the **same token** with different head blocks. Since they all read the same KV data, L1 cache hit rate improves. With the old layout (pid_t fast), adjacent blocks read different tokens' KV data, thrashing the cache.

---

### Stage 5: Split-K & Peak Performance (Phases 12-15)

Parallelize the topk dimension via Split-K, then apply hardware-specific tuning for the final performance push.

---

#### Phase 12: Split-K for Large TopK

**Goal**: Parallelize the topk dimension when topk is too large for a single CTA to handle efficiently.

This is the final major algorithmic change. It comes in two variants:

##### 12a: Fused Split-K (for fused gather+attention path)

1. Create `_fused_gather_attn_model1_splitk_kernel`:
   - 3D grid: `(cdiv(h_q, BLOCK_H), total_tokens, split_k)`
   - `pid_k = tl.program_id(2)` determines topk chunk: `topk_start = pid_k * topk_per_split`
   - Each CTA computes partial `(output, lse)` into `partial_out[split_k, total_tokens, h_q, d_v]`
   - Trigger: single-scope with `topk >= 8192`

2. Create dedicated **combine kernels** (avoid loop overhead):
   - `_combine_splitk_kernel_2`: hardcoded for split_k=2, no loop, max throughput
   - `_combine_splitk_kernel`: hardcoded for split_k=4
   - `_combine_splitk_kernel_8`: for split_k=8
   - Each variant fuses attn_sink computation into the combine step

3. **Adaptive split_k selection**:
```python
def _select_split_k(topk, h_q, total_tokens):
    if topk >= 16384: return 4  # or 8 for very large
    elif topk >= 8192: return 2
    else: return 1  # no split
```

4. Create dual-scope Split-K variant: `_fused_gather_attn_model1_dual_scope_splitk_kernel`
   - Trigger: `total_tokens > 64 AND total_topk >= 2048`, or `total_tokens <= 8 AND (h_q >= 128 OR total_topk >= 1024)`

##### 12b: Split-K for 2-Phase Attention (separate gather + attention)

For cases that don't use the fused kernel:
1. Create `triton_mla_kernels_decode_splitk.py` with `_splitk_attention_kernel`:
   - Operates on pre-gathered (dense) KV, not on sparse cache
   - 3D grid: `(cdiv(h_q, BLOCK_H), total_tokens, split_k)`
   - Each CTA processes `topk / split_k` KV tokens
2. Route large-topk 2-phase path through `run_splitk_unified_attention(split_k=2)` instead of sequential attention
3. For `topk >= 16384`, increase to `split_k=3`

**Why**: For topk=16384, a single kernel CTA must iterate over 16K tokens sequentially, leaving most SMs idle. Split-K=4 gives 4x parallelism. The combine step is cheap (only over d_v, not topk). Dedicated combine kernels for common split_k values avoid loop overhead.

---

#### Phase 13: SplitKBufferPool

**Goal**: Cache intermediate split-K buffers to avoid repeated allocation overhead.

**What to do**:
1. Create a buffer pool class:
```python
class SplitKBufferPool:
    _cache = {}

    @classmethod
    def get(cls, split_k, total_tokens, h_q, d_v, device):
        key = (split_k, total_tokens, h_q, d_v, device)
        if key not in cls._cache:
            cls._cache[key] = (
                torch.empty(split_k, total_tokens, h_q, d_v, dtype=torch.float32, device=device),
                torch.empty(split_k, total_tokens, h_q, dtype=torch.float32, device=device),
                # ... pre-computed strides
            )
        return cls._cache[key]
```
2. Use it in the split-K dispatch path instead of `torch.empty()` on every call.
3. Pre-compute and cache stride values alongside the buffers.
4. Wrap the dual-scope split-K path in `fused_gather_attn_decode_model1_dual_scope_low_overhead()` using the pool.

**Why**: For small batch sizes (batch=2), `torch.empty()` allocator overhead is significant relative to short kernel execution time. Caching buffers and strides eliminates this. Reports ~15% speedup for batch=2.

---

#### Phase 14: AMD Buffer Ops Safety Guard

**Goal**: Prevent int32 overflow in AMD's buffer_ops optimization for large KV caches.

**What to do**:
1. Define threshold: `BUFFER_OPS_DISABLE_THRESHOLD = 2 * 1024 * 1024 * 1024` (2 GB)
2. Before kernel launch, check KV cache size:
```python
kv_cache_bytes = stride_kv_block * num_blocks
if kv_cache_bytes > BUFFER_OPS_DISABLE_THRESHOLD:
    with triton.knobs.amd.scope():
        triton.knobs.amd.use_buffer_ops = False
        kernel[grid](...)  # launch inside scope
else:
    kernel[grid](...)
```
3. For dual-scope: check both caches with OR.
4. Inside the kernel, cast `stride_kv_block` to `tl.int64` before block-pointer multiplication.

**Why**: AMD's buffer_ops uses int32 for address calculations. When the KV cache exceeds ~2GB, int32 overflows and causes silent data corruption. Runtime detection + selective disable keeps the fast path for common cases.

---

#### Phase 15: Hardware-Specific Tuning (Peak Performance)

**Goal**: Final 5-10% through hardware-specific knobs.

**What to do**:
1. **MFMA instruction size**: Add `matrix_instr_nonkdim=16` to split-K kernel launch kwargs. This tells CDNA hardware to use 16x16 matrix instructions (instead of 32x32) for better occupancy in split scenarios.

2. **Combine kernel tile size**: Reduce `COMBINE_BLOCK_D` from 128 to 32 for the LSE-weighted combine step. Smaller tiles fit better in L1 cache lines during the reduce.

3. **Triton cache persistence**: Set `TRITON_CACHE_DIR = '.triton_cache/'` to persist compiled kernels across runs.

4. **Pre-compute loop-invariant arrays**: Move all index/stride computations out of inner loops.

5. **Remove redundant NaN checks**: Only check in gather kernel (dequant output), not in attention kernel (already cleaned data).

6. **Batch-load optimization**: In fused kernels, load ALL KV tiles first, THEN compute. Separates the memory-bound load phase from compute-bound dot-product phase.

**Why**: These are individually small but compound to meaningful gains. The MFMA hint is AMD-specific and can improve occupancy for split-K scenarios. Compile caching eliminates multi-second cold-start overhead.

---

## OOM Avoidance Strategies

Decode kernels operate on large intermediate buffers (`[total_tokens, topk, d_qk]`) that can easily exceed GPU memory. A single careless allocation can trigger a GPU memory access fault, which on AMD MI355X **wedges the GPU** -- all subsequent kernel launches will timeout until the GPU is reset. This section documents the three layered strategies that prevent OOM.

### Anti-pattern: Float32 Fallback

The most dangerous pattern is falling back to PyTorch float32 matmul for large topk:

```python
# DANGEROUS -- this doubles memory and can trigger GPU memory fault
gathered_kv_f32 = gathered_kv.float()  # bf16 -> float32, 2x memory
q_f32 = q_reshaped.float()
attn_weight = q_f32 @ gathered_kv_f32.transpose(-1, -2)
```

For b=148, topk=16384, d_qk=576: the float32 buffer alone is **~9.66 GB**, which exceeds GPU memory and causes a memory access fault. Once this fault occurs, the GPU enters an unrecoverable bad state -- every subsequent CUDA/HIP operation will hang until the node is rebooted or the GPU is reset. **Never fall back to float32 PyTorch matmul for large topk. Always use a Triton kernel path.**

### Strategy 1: Token-Level Chunking (`compute_token_ranges`)

Limit the `gathered_kv` buffer size by splitting along the token dimension when the total buffer exceeds a fixed threshold (2 GB):

```python
def compute_token_ranges(total_tokens, total_topk, d_qk,
                         max_buffer_bytes=2 * 1024 * 1024 * 1024):  # 2 GB
    buffer_size_bytes = total_tokens * total_topk * d_qk * 2  # bf16 = 2 bytes
    if buffer_size_bytes <= max_buffer_bytes:
        return [(0, total_tokens)]
    max_tokens_per_chunk = max_buffer_bytes // (total_topk * d_qk * 2)
    chunk_size = max(1, max_tokens_per_chunk)
    token_ranges = []
    start_t = 0
    while start_t < total_tokens:
        end_t = min(start_t + chunk_size, total_tokens)
        token_ranges.append((start_t, end_t))
        start_t = end_t
    return token_ranges
```

Each chunk processes a subset of tokens with its own `gathered_kv` buffer, then results are written to the output tensor at the corresponding token offsets. The KV scope must also be sliced per chunk (`SlicedKVScope` + `slice_kv_scope_for_tokens`). This is implemented in Phase 6 and used by both MODEL1 and V3.2 entry points.

### Strategy 2: BF16-Only Intermediates

**Never** convert intermediate buffers to float32. All `gathered_kv` buffers are allocated as `torch.bfloat16`:

```python
gathered_kv = torch.empty(total_tokens, total_topk, d_qk,
                          dtype=torch.bfloat16, device=device)
```

For the OOM case (b=148, topk=16384, d_qk=576):
- BF16: `148 × 16384 × 576 × 2 bytes` = **2.61 GB** (fits)
- Float32: `148 × 16384 × 576 × 4 bytes` = **5.22 GB** (may not fit alongside other allocations)

With token chunking (Strategy 1), the actual allocation per chunk is capped at ~2 GB. Keep online softmax state (`m_i`, `l_i`) in float32 for numerical stability -- these are tiny (`[h_q]` per token) and don't affect memory pressure.

### Strategy 3: Split-K Triton Kernel for All TopK Sizes

Instead of falling back to PyTorch for large topk, use a Split-K Triton kernel that processes data in BF16 chunks:

- `split_k=2` for `topk >= 8192`
- `split_k=3` for `topk >= 16384`

Each split processes `topk / split_k` tokens, producing partial `(output, lse, max)` results. A lightweight combine kernel merges partials via online softmax. The partial buffers are float32 but small: `[split_k, total_tokens, h_q, d_v]` -- for split_k=3, b=148, h_q=128, d_v=512 this is only **~116 MB**. See Phase 12 for implementation details.

### Summary: OOM Defense Layers

| Layer | Mechanism | Threshold | Effect |
|-------|-----------|-----------|--------|
| Token chunking | `compute_token_ranges()` | buffer > 2 GB | Splits tokens into chunks, each ≤ 2 GB |
| BF16 buffers | `dtype=torch.bfloat16` | Always | 2x less memory than float32 |
| Split-K attention | `_splitk_attention_kernel` | topk ≥ 8192 | Avoids PyTorch fallback entirely |
| No float32 fallback | Delete PyTorch matmul path | Always | Prevents the OOM anti-pattern |

These strategies are layered: token chunking bounds the buffer, BF16 halves it, and Split-K eliminates the need for any fallback path. Together they ensure the kernel can handle any (batch, topk, d_qk) combination without OOM.

---

## Final Dispatch Architecture

```
triton_sparse_attn_decode(q, kv_scope, extra_kv_scope, ...)
  |
  +-- d_qk == 512 (MODEL1)
  |     +-- single scope:
  |     |     +-- topk < 8192: fused gather+attn kernel
  |     |     +-- topk >= 8192: fused gather+attn + split-K + combine
  |     |
  |     +-- dual scope:
  |           +-- buffer > 2GB: chunk by tokens, fallback to 2-phase path
  |           +-- _should_use_fused_dual_scope() == True:
  |           |     +-- small topk: fused dual-scope kernel (buffer-pool-backed)
  |           |     +-- large topk: fused dual-scope + split-K
  |           +-- else: separate gather + unified attention (+ split-K if topk large)
  |
  +-- d_qk == 576 (V3.2)
        +-- single scope: separate gather + attention (+ split-K if topk large)
        +-- dual scope: separate gather + attention
```

## Final File Structure

| File | Lines | Purpose |
|------|-------|---------|
| `triton_mla_kernels_decode_optimized.py` | ~236 | Thin dispatcher: routes by d_qk to MODEL1/V3.2 |
| `triton_mla_kernels_decode_common.py` | ~413 | Shared attention kernel, autotune helpers, `compute_token_ranges()` |
| `triton_mla_kernels_decode_model1.py` | ~1115 | MODEL1 gather+dequant, 2-phase decode path |
| `triton_mla_kernels_decode_v32.py` | ~1132 | V3.2 gather+dequant, decode path |
| `triton_mla_kernels_decode_fused.py` | ~2055 | Fused gather+attn kernels (single/dual scope, split-K), SplitKBufferPool |
| `triton_mla_kernels_decode_splitk.py` | ~374 | Split-K attention for 2-phase path |

## Verification

After each phase, run the full test suite:
```bash
cd tests
python test_flash_mla_sparse_decoding_triton_v1.py
```

The test file (286 lines, unchanged throughout all optimizations) runs all cases: correctness cases with various (batch, h_q, s_q, topk, block_size, d_qk) combinations including dual-scope cases, corner cases, and performance cases. There are no command-line flags -- all cases always run.

## Key Constants

| Constant | Value | Usage |
|----------|-------|-------|
| `LOG2E` | 1.4426950408889634 | `exp2(x * LOG2E)` replaces `exp(x)` |
| `MODEL1_D_QK` | 512 | MODEL1 dispatch trigger |
| `V32_D_QK` | 576 | V3.2 dispatch trigger |
| `MODEL1_D_NOPE` | 448 | 7 tiles of 64 |
| `MODEL1_D_ROPE` | 64 | 1 tile of 64 |
| `MODEL1_TILE_SIZE` | 64 | Per-tile granularity |
| `MODEL1_NUM_TILES` | 7 | Nope tile count |
| `MODEL1_BYTES_PER_TOKEN_DATA` | 576 | 448 + 128 bytes |
| `MODEL1_BYTES_PER_TOKEN_SCALE` | 8 | 7 scales + 1 pad |
| `SPLITK_TOPK_THRESHOLD` | 8192 | Single-scope split-K trigger |
| `BUFFER_OPS_DISABLE_THRESHOLD` | 2GB | AMD buffer_ops guard |
| `BF16_MAX` | 65504.0 | Dequant clamp range |

## Key Files

- Initial kernel: `tests/triton_mla_kernels_decode_optimized.py` (320 lines at starting point)
- Initial reference: `tests/triton_mla_kernels.py` -> `triton_sparse_attn_decode()` (pure PyTorch)
- Test: `tests/test_flash_mla_sparse_decoding_triton_v1.py` (never changes)
- Reference: `tests/ref.py` -> `ref_sparse_attn_decode()`
- Lib: `tests/lib.py` (test param definitions, testcase generation)
