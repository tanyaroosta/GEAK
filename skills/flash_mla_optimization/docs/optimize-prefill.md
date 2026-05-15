# Optimize Sparse Attention Prefill Triton Kernel

High-level optimization roadmap and debugging strategies for the MLA sparse attention prefill kernel on AMD MI355X (CDNA4, 256 CUs, 8 TB/s bandwidth).

## Starting Point

The initial naive implementation has these characteristics:
- Python wrapper uses `kv.index_select()` to pre-gather all topk KV entries into a dense tensor, calls `.contiguous()` on inputs, then launches a Triton kernel, followed by Python-side attn_sink post-processing via `torch.logsumexp` + `torch.exp`
- Triton kernel uses fixed block sizes (BLOCK_H=64, BLOCK_N=32, BLOCK_D=512), all float32 computation
- Reads from pre-gathered `GatheredKV` and a separate `InvalidMask` tensor
- Uses a single `[BLOCK_H, BLOCK_D]` accumulator where V reuses the same pointers as K
- `pid_sq` is int32 (overflows for large s_q like 70000)
- Uses `tl.exp` instead of `tl.math.exp2` (slower on AMD)
- `alpha = 1.0` when `m_i == -inf` (semantically wrong, only works because acc is zero-initialized)

## Design Philosophy

1. **Python handles preprocessing, kernel handles compute.** One-time vectorized Python ops (e.g., setting invalid indices to -1) are cheaper than adding constexpr branches and scalar loads to the kernel. Every kernel parameter adds register pressure and compilation variants.

2. **Compile-time over runtime.** Declare dimensions like `d_qk` and `d_v` as `tl.constexpr` so the compiler can constant-fold, unroll loops, and eliminate boundary masks.

3. **Eliminate intermediate tensors.** Do not materialize tensors (InvalidMask, GatheredKV) that the kernel can derive from existing data. Each eliminated tensor saves an allocation + fill + global memory read.

4. **Eliminate data copies.** Use `tensor.select()` for views instead of `.contiguous()`. Pass stride information to the kernel so it can handle non-contiguous layouts directly.

5. **Autotune is a tool, not a solution.** Use `@triton.autotune` during development to find optimal block sizes, then remove it and hardcode the winning config for production.

---

## Optimization Roadmap

Follow these phases in order. Each phase is independently verifiable -- run correctness tests after each step.

---

### Phase 1: Add Autotuning

**Goal**: Let Triton search for optimal tile sizes per workload shape.

- Add `@triton.autotune` with configs covering various BLOCK_H, BLOCK_N, BLOCK_D combinations, bucketed by BLOCK_D (512, 1024, 2048 map to different tile size ranges)
- Key on workload-defining dimensions: s_q, h_q, topk, d_qk, d_v
- Use lambda grid so BLOCK_H can vary across configs

**Why**: A single fixed config cannot be optimal across different (h_q, topk, d_qk) shapes.

---

### Phase 2: In-kernel KV Gathering + Eliminate InvalidMask

**Goal**: Eliminate the Python-side `index_select` + reshape + contiguous pipeline AND the `InvalidMask` tensor. The kernel loads KV rows directly from the original tensor using sparse indices and computes validity from raw index values.

- **Remove InvalidMask entirely.** Derive validity from the raw indices inside the kernel: `valid = (raw_idx >= 0) & (raw_idx < s_kv)`. Clamp invalid indices to 0 for safe loading.
- Change kernel to accept raw KV tensor + Indices tensor instead of pre-gathered GatheredKV
- In the Python wrapper, pass `kv.select(1, 0)` (view, no copy) instead of gathered KV
- Remove all `index_select`, `reshape`, `contiguous` calls
- **Declare `d_qk` and `d_v` as `tl.constexpr`** for constant folding and loop unrolling

**Why**: Eliminates a full `[s_q, topk, d_qk]` intermediate tensor from global memory (~9% less memory, ~9% faster). The index values already encode validity (negative = invalid), so a separate mask tensor is redundant.

---

### Phase 3: BF16 Mixed-Precision Compute

**Goal**: Use bfloat16 for the P*V dot product to leverage tensor core throughput.

- Cast attention weights P to bf16 before the P*V dot product
- Keep QK accumulation and online softmax state in float32 for precision
- Write both bf16 and fp32 outputs simultaneously from the kernel to avoid a separate dtype-conversion kernel

**Why**: BF16 tensor core throughput is 2x float32 on CDNA4.

---

### Phase 4: Fuse Attention Sink into Kernel

**Goal**: Eliminate the Python-side attn_sink post-processing by computing it in-kernel where LSE values are already in registers.

- Add `HAS_ATTN_SINK: tl.constexpr` so the block is dead-code-eliminated when not needed
- After the main online softmax loop, implement fused logsumexp combination of the kernel's LSE with the attn_sink value
- Handle edge cases carefully: attn_sink or kernel LSE being +inf or -inf
- Use `exp2(x * LOG2E)` throughout instead of `exp(x)` (faster on AMD)
- Delete the Python-side `torch.logsumexp` + `torch.exp` + `torch.where` post-processing

**Why**: The kernel already has LSE in registers. Computing the combination in-kernel avoids a full extra pass over the output tensor.

---

### Phase 5: Python-side topk_length Preprocessing

**Goal**: Handle `topk_length` masking in Python by setting out-of-range indices to -1, keeping the kernel simple.

- In the Python wrapper, set indices to -1 where `arange(topk) >= topk_length`. The kernel's existing validity check (`raw_idx >= 0`) handles these automatically
- Pre-compute base pointers once outside the BLOCK_N loop to reduce per-iteration pointer arithmetic
- Do NOT add `HAS_TOPK_LENGTH` or `TopkLength` to the kernel signature -- this adds a constexpr branch + per-tile scalar load for something Python handles in one line

**Why**: `topk_length` is a per-query scalar. Python-side batch masking is a single vectorized op, cheaper than adding kernel complexity. The kernel's existing index validity check already handles -1 indices.

---

### Phase 6: Chunked d_qk Processing with Single Accumulator

**Goal**: Reduce register pressure by processing d_qk in BLOCK_D-sized chunks for QK, while keeping a single full-width accumulator for P*V.

- Change from BLOCK_D=512 (full d_qk in one tile) to BLOCK_D as a tunable constexpr (e.g., 128). Add an inner loop over d_qk chunks for the QK dot product.
- For P*V, use a **single accumulator** of shape `[BLOCK_M, d_v]`. Because `d_v` is constexpr, this is compile-time sized -- no need for multiple split accumulators.
- Load V using separate offset computation -- do NOT reuse K pointers. The starting kernel's trick of reusing K pointers for V only works when BLOCK_D >= d_v, which breaks with chunked processing (BLOCK_D=128 < d_v=512).

**Why**: BLOCK_D=512 requires too many registers per thread, limiting occupancy. With BLOCK_D=128, register pressure drops significantly. A single `[BLOCK_M, d_v]` accumulator (enabled by constexpr d_v) is simpler and more efficient than splitting into 4 separate accumulators.

**Anti-pattern**: Do NOT split into 4 accumulators (`acc0..acc3` each `[BLOCK_M, BLOCK_D]`). This quadruples rescale operations, V loads, and store code.

---

### Phase 7: Remove Divergent Execution + Fix Alpha Semantics

**Goal**: Eliminate warp-divergent conditional branches and fix online softmax rescaling.

- Replace `if/else` branches with predicated `tl.where` operations for uniform warp execution
- **Fix alpha when `m_i == -inf`**: Change from `alpha = 1.0` to `alpha = 0.0`. When no valid tokens have been seen, the old accumulator should be zeroed, not preserved. The starting kernel gets away with 1.0 only because acc is zero-initialized -- this is fragile.
- Use `tl.math.exp2((x) * LOG2E)` instead of `tl.exp(x)` throughout

**Why**: Divergent branches serialize warp execution. Predicated ops achieve the same result without branch overhead. The alpha fix ensures correct semantics regardless of initialization.

---

### Phase 8: Stride-based Non-contiguous Access + Robust Wrapper

**Goal**: Eliminate all `.contiguous()` calls by supporting arbitrary memory layouts via strides.

- Pass all tensor strides explicitly as kernel parameters. Use stride-based pointer arithmetic for all loads/stores.
- **Cast `pid_sq` to int64** to prevent pointer overflow for large s_q (int32 overflows when s_q * stride > 2^31, e.g., s_q=70000)
- In the Python wrapper:
  - Use `select()` instead of `squeeze()` + `contiguous()` for views
  - Do NOT call `.contiguous()` on large tensors like q -- pass directly with strides
  - Guard attn_sink dtype (ensure float32)
  - Dynamic BLOCK_M for small h_q (e.g., reduce to 32 if h_q < 64 for better occupancy)

**Why**: `.contiguous()` on a `[70000, 128, 512]` tensor copies 3.4 GB unnecessarily. Stride-based access eliminates this entirely.

---

### Phase 9: Benchmark, Find Optimal Config, Remove Autotune

**Goal**: Use autotuning as a development tool to find the optimal config, then remove it for production.

- Run autotuning with a broad config space across target workload shapes
- Record the winning config for each shape
- Remove `@triton.autotune` and hardcode the optimal fixed config
- Use a static grid instead of lambda grid

**Why**: Autotune compiles ALL configs on first run (seconds of overhead). In production, workload shapes are known -- a fixed config eliminates compilation overhead entirely.

**Anti-pattern**: Do NOT keep `@triton.autotune` with 30-50 configs in production code.

---

## Reference Formulas

Non-obvious mathematical identities and hardware-specific details that are hard to derive from code alone.

### Online Softmax (exp2 form, faster on AMD)

All `exp(x)` should be replaced with `exp2(x * LOG2E)` where `LOG2E = 1.4426950408889634`. This applies to:
- Softmax rescaling: `alpha = exp2((m_old - m_new) * LOG2E)`
- Attention weights: `p = exp2((qk - m) * LOG2E)`
- When `m_i == -inf` (no valid tokens seen yet): `alpha` must be `0.0`, not `1.0`. The old accumulator should be zeroed, not preserved.

### Attn_sink: Prefill Logsumexp Merge

Prefill uses additive logsumexp merge (different from decode's multiplicative correction):
- `new_lse = log(exp(kernel_lse) + exp(attn_sink))` (numerically stabilized via max subtraction)
- `output *= exp(kernel_lse - new_lse)`

Edge cases that MUST be handled (missing any one produces NaN):
- `attn_sink == +inf`: `new_lse = +inf`, `output *= 0` (attn_sink dominates)
- `attn_sink == -inf`: `new_lse = kernel_lse`, `output` unchanged
- `kernel_lse == -inf`: `new_lse = attn_sink`, `output *= 0` (no valid KV tokens)
- Both `-inf`: `new_lse = -inf`, `output = 0`

### Index-based Validity (replaces InvalidMask)

Validity is derived from raw indices, no separate mask tensor needed:
- `valid = (raw_idx >= 0) & (raw_idx < s_kv)`
- For safe loading: `safe_idx = where(valid, raw_idx, 0)` (clamp invalid to 0 to avoid OOB)
- topk_length masking: set `indices[i] = -1` in Python where `i >= topk_length` -- kernel's existing `raw_idx >= 0` check handles it automatically

### AMD CDNA Grid Dispatch Order

`program_id(0)` is the fastest-varying dimension. For prefill, the standard grid is `(s_q, cdiv(h_q, BLOCK_M))` which is acceptable since each query position has independent KV access patterns.

---

## Debugging Strategies

### Numerical Debugging

1. **Compare against reference**: `ref_sparse_attn_fwd()` is ground truth. Compare both output AND lse values.
2. **Isolate failing dimensions**: If output differs, check whether the error is uniform or concentrated in specific d_qk regions (suggests chunked loop boundary issue) or specific topk positions (suggests gather/validity issue).
3. **Check alpha/rescale logic**: The most common online softmax bug is incorrect rescaling when the running max changes. Verify that `acc *= alpha` uses alpha=0 when m_i was -inf, not alpha=1.
4. **NaN propagation**: Invalid KV entries must be masked to 0.0 in both Q*K scores and V loads. A single unmasked invalid entry propagates NaN through softmax to all heads for that query.
5. **exp vs exp2**: Mixing `tl.exp` and `tl.math.exp2` without adjusting the LOG2E factor produces subtly wrong softmax results.

### Performance Debugging

1. **Roofline analysis**: Prefill is typically bandwidth-bound for small topk and compute-bound for large topk. Calculate arithmetic intensity to know which regime you're in.
2. **Register pressure**: If BLOCK_D is too large, the compiler spills to local memory. Monitor register counts in Triton compiler output. BLOCK_D=128 is usually the sweet spot.
3. **Occupancy vs tile size**: Larger BLOCK_M gives better data reuse but lower occupancy. For small h_q, reducing BLOCK_M can significantly improve performance.
4. **Gather overhead**: After eliminating pre-gather (Phase 2), the kernel does scattered loads. If these dominate, check whether indices are sorted (better coalescing) or random.

### Common Pitfalls

- **int32 pointer overflow**: s_q=70000 with stride=65536 overflows int32. Always cast pid_sq and kv_idx to int64 before pointer arithmetic. Symptom: garbage output for tokens beyond ~33K.
- **Reusing K pointers for V**: Only works when BLOCK_D >= d_v. With chunked d_qk (BLOCK_D=128), V needs its own offset computation covering the full d_v=512.
- **topk_length in kernel**: Adding HAS_TOPK_LENGTH to the kernel seems natural but adds register pressure and compilation variants. Set indices to -1 in Python instead.
- **Contiguous copies on large tensors**: `.contiguous()` on q with shape `[70000, 128, 512]` allocates 3.4 GB. Pass strides to the kernel instead.
- **attn_sink inf handling**: Both +inf and -inf in attn_sink or kernel LSE need special-case handling in the logsumexp combination. Missing any case produces NaN output.
- **InvalidMask as separate tensor**: Wastes memory and bandwidth. Index values already encode validity (negative = invalid).
- **Multiple split accumulators**: With d_v as constexpr, a single `[BLOCK_M, d_v]` accumulator is strictly better than splitting into 4. Don't copy the decode kernel's pattern here.
