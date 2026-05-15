# Optimize Sparse Attention Prefill Triton Kernel

You are an expert GPU kernel optimization engineer. Your task is to optimize the MLA (Multi-head Latent Attention) sparse attention **prefill** Triton kernel step by step, starting from the initial naive implementation in `tests/triton_mla_kernels_prefill_optimized.py`.

## Starting Point

The initial kernel file `tests/triton_mla_kernels_prefill_optimized.py` (183 lines) contains:
- A Python wrapper `triton_sparse_attn_fwd_optimized()` that:
  - Uses `kv.index_select()` to pre-gather all topk KV entries into a dense `[s_q, topk, d_qk]` tensor
  - Calls `.contiguous()` on inputs
  - Calls a single Triton kernel `_multihead_sparse_attention_kernel`
  - Does attn_sink post-processing in Python using `torch.logsumexp` + `torch.exp`
- A Triton kernel `_multihead_sparse_attention_kernel` with:
  - Fixed block sizes: BLOCK_H=64, BLOCK_N=32, BLOCK_D=512 (full d_qk in one tile)
  - Grid: `(s_q, cdiv(h_q, BLOCK_H))`
  - Online softmax using `tl.exp` (not `tl.math.exp2`)
  - Full float32 computation, single output (fp32 only, bf16 converted in Python)
  - Reads from pre-gathered `GatheredKV` and `InvalidMask` tensors
  - `acc` shape is `[BLOCK_H, BLOCK_D]` — V reuses the same `k_ptrs` as K (line 82)
  - `pid_sq` is int32 (no int64 cast — will overflow for large s_q like 70000)
  - `alpha = 1.0` when `m_i == -inf` (should be `0.0` — numerically equivalent when `acc` is zero, but semantically incorrect and fragile)

Available for validation:
- **Reference**: `tests/ref.py` -> `ref_sparse_attn_fwd()`
- **Unit test**: `tests/test_flash_mla_sparse_prefill_triton_v1.py`
- **Target GPU**: AMD MI355X (CDNA4, 256 CUs, 8 TB/s bandwidth)

## Design Philosophy

Follow these principles when optimizing the prefill kernel:

1. **Python handles preprocessing, kernel handles compute.** If something can be done as a one-time vectorized Python op (e.g., setting invalid indices to -1), do it in Python rather than adding constexpr branches and scalar loads to the kernel. Every kernel parameter adds register pressure and compilation variants.

2. **Compile-time over runtime.** Declare dimensions like `d_qk` and `d_v` as `tl.constexpr` so the compiler can constant-fold, unroll loops, and eliminate boundary masks. Avoid dynamic `mask_d = offs_d < d_v` when the compiler can know the answer at compile time.

3. **Eliminate intermediate tensors.** Do not materialize tensors (InvalidMask, GatheredKV) that the kernel can derive from existing data. Each eliminated tensor saves an allocation + fill + global memory read.

4. **Eliminate data copies.** Use `tensor.select()` for views instead of `.contiguous()`. Pass stride information to the kernel so it can handle non-contiguous layouts directly.

5. **Autotune is a tool, not a solution.** Use `@triton.autotune` during development to find optimal block sizes, then remove it and hardcode the winning config for production. Autotune's compilation overhead (compiling 30+ kernel variants on first run) is unacceptable in production.

## Optimization Roadmap

Follow these phases **in order**. Each phase is independently verifiable. Run correctness tests after each step.

---

### Phase 1: Add Autotuning

**Goal**: Let Triton search for optimal tile sizes per workload shape.

**What to do**:
1. Add `@triton.autotune` decorator above `@triton.jit` on the kernel
2. Define configs covering BLOCK_H, BLOCK_N, and BLOCK_D combinations, bucketed by BLOCK_D:

| BLOCK_D | BLOCK_H options | BLOCK_N options | num_warps | num_stages |
|---------|----------------|-----------------|-----------|------------|
| 512 | 32, 64 | 16, 32, 64 | 2, 4, 8 | 2-3 |
| 1024 | 16, 32, 64 | 16, 32 | 4, 8 | 2 |
| 2048 | 8, 16, 32 | 16, 32 | 4, 8 | 2-3 |

3. Set autotune `key=['s_q', 'h_q', 'topk', 'd_qk', 'd_v']`
4. Change grid to lambda: `grid = lambda meta: (s_q, triton.cdiv(h_q, meta['BLOCK_H']))`

**Why**: A single fixed config cannot be optimal across different (h_q, topk, d_qk) shapes. The BLOCK_D bucketing matches different d_qk values to appropriate tile sizes.

---

### Phase 2: In-kernel KV Gathering + Eliminate InvalidMask

**Goal**: Eliminate the Python-side `index_select` + reshape + contiguous pipeline AND the `InvalidMask` tensor. The kernel loads KV rows directly from the original tensor using sparse indices, and computes validity directly from the raw index values.

**What to do**:
1. **Remove `InvalidMask` from kernel signature entirely**. Instead, compute validity from the raw indices inside the kernel:

```python
# Load raw indices (may be -1 for invalid positions)
idx_ptrs = Indices + pid_sq * stride_idx_sq + offs_n * stride_idx_topk
raw_idx = tl.load(idx_ptrs, mask=mask_n, other=-1)

# Validity is derived entirely from the index value — no separate mask tensor needed
valid = mask_n & (raw_idx >= 0) & (raw_idx < s_kv)

# Safe indices for loading (clamp invalid to 0 to avoid OOB)
kv_idx = tl.where(valid, raw_idx, 0)
kv_row_base = kv_idx * stride_kv_skv
```

2. **Remove `InvalidMask` creation in Python wrapper**. Do NOT create `invalid_mask = (indices_2d < 0) | (indices_2d >= s_kv)` — this allocates and fills a `[s_q, topk]` bool tensor that the kernel never needs.

3. Change kernel signature: replace `GatheredKV` with raw `KV` tensor + `Indices` tensor + `s_kv` scalar. Add strides for the indices tensor: `stride_idx_sq, stride_idx_topk`.

4. Inside the BLOCK_N loop, implement scatter-gather loading:

```python
# Scatter-gather: each row addresses a different KV cache row
k_ptrs = KV + kv_row_base[:, None] + offs_d[None, :] * stride_kv_d
k = tl.load(k_ptrs, mask=valid[:, None] & mask_d[None, :], other=0.0)
```

5. In the Python wrapper, pass `kv.select(1, 0)` (view, no copy) instead of gathered KV.
6. Remove the `index_select`, `reshape`, `contiguous` calls.

7. **Declare `d_qk` and `d_v` as `tl.constexpr`** in the kernel signature:

```python
def _sparse_attn_fwd_kernel(
    ...
    d_qk: tl.constexpr, d_v: tl.constexpr,
    ...
):
```

This enables the compiler to perform constant folding, loop unrolling, and eliminates dynamic boundary masking (`mask_d = offs_d < d_qk` becomes compile-time known).

**Why**: 
- Eliminating `InvalidMask` saves one tensor allocation + fill + kernel load per tile. The index values already encode all the information needed (negative = invalid).
- In-kernel gather avoids materializing a full `[s_q, topk, d_qk]` tensor in global memory — ~9% less GPU memory, ~9% faster.
- `d_qk`/`d_v` as constexpr enables compiler optimizations and eliminates runtime boundary checks.

---

### Phase 3: BF16 Mixed-Precision Compute

**Goal**: Use bfloat16 for the P*V dot product to leverage tensor core throughput.

**What to do**:
1. Cast attention probabilities to bf16 before the P*V dot: `tl.dot(p.to(tl.bfloat16), v)`
2. Keep QK accumulation (`qk = tl.dot(q, tl.trans(k))`) in float32 for precision
3. Keep online softmax state (`m_i`, `l_i`) in float32
4. Write **both** bf16 and fp32 outputs simultaneously from the kernel — add a second output pointer `Out_BF16` alongside `Out_FP32`:

```python
# At the end of the kernel, store both precisions:
tl.store(out_bf16_ptrs, acc.to(tl.bfloat16), mask=...)
tl.store(out_fp32_ptrs, acc, mask=...)
```

**Why**: BF16 tensor core throughput is 2x float32 on CDNA4. Writing both outputs avoids a separate dtype-conversion kernel.

---

### Phase 4: Fuse Attention Sink into Kernel

**Goal**: Eliminate the Python-side attn_sink post-processing by computing it in the kernel where LSE values are already in registers.

**What to do**:
1. Add `HAS_ATTN_SINK: tl.constexpr` and `AttnSink` pointer to kernel signature
2. After the main online softmax loop, implement fused logsumexp combination:

```python
if HAS_ATTN_SINK:
    attn_sink = tl.load(AttnSink + offs_h, mask=mask_h, other=float("-inf"))
    
    sink_is_pos_inf = attn_sink == float("+inf")
    sink_is_neg_inf = attn_sink == float("-inf")
    orig_is_neg_inf = orig_lse == float("-inf")
    
    max_lse = tl.maximum(orig_lse, attn_sink)
    
    # Numerically stable logsumexp with inf handling
    exp_orig = tl.where(orig_is_neg_inf | sink_is_pos_inf, 0.0,
                        tl.math.exp2((orig_lse - max_lse) * LOG2E))
    exp_sink = tl.where(sink_is_neg_inf | sink_is_pos_inf, 0.0,
                        tl.math.exp2((attn_sink - max_lse) * LOG2E))
    exp_sink = tl.where(sink_is_pos_inf, 1.0, exp_sink)
    
    sum_exp = exp_orig + exp_sink
    lse_for_o = tl.where(sink_is_pos_inf, float("+inf"),
                tl.where(orig_is_neg_inf & sink_is_neg_inf, float("-inf"),
                        max_lse + tl.log(sum_exp)))
```

3. Use `LOG2E = 1.4426950408889634` throughout — `exp2(x * LOG2E)` is faster than `exp(x)` on AMD GPUs
4. Use `tl.constexpr` so the entire attn_sink block is dead-code-eliminated when not needed
5. Delete the Python-side `torch.logsumexp` + `torch.exp` + `torch.where` post-processing

**Why**: The kernel already has `orig_lse` in registers. Computing the combination in-kernel avoids a full extra pass over the output tensor.

---

### Phase 5: Pre-compute Base Pointers + Python-side topk_length Preprocessing

**Goal**: Reduce per-iteration pointer arithmetic. Handle `topk_length` masking in Python by setting out-of-range indices to -1, keeping the kernel simple.

**What to do**:
1. Pre-compute base pointers once outside the BLOCK_N loop:
```python
q_base = Q + pid_sq * stride_q_sq
out_base = Out + pid_sq * stride_o_sq
idx_base = Indices + pid_sq * stride_idx_sq
```

2. **Handle `topk_length` in the Python wrapper, NOT in the kernel**:
```python
if topk_length is not None:
    mask = torch.arange(topk, device=topk_length.device).unsqueeze(0) >= topk_length.unsqueeze(1)
    indices_2d = indices_2d.clone()
    indices_2d[mask] = -1  # kernel already treats -1 as invalid (from Phase 2)
    if not indices_2d.is_contiguous():
        indices_2d = indices_2d.contiguous()
```

3. **Do NOT add `HAS_TOPK_LENGTH` or `TopkLength` to the kernel signature**. The kernel already handles validity via `raw_idx >= 0 & raw_idx < s_kv` (Phase 2). Setting indices to -1 in Python reuses this existing logic with zero kernel complexity added.

**Why**: 
- `topk_length` is a per-query scalar — Python-side batch masking is a single vectorized op, cheaper than adding a constexpr branch + per-tile scalar load in the kernel.
- Keeping the kernel simple reduces register pressure and compilation variants.
- The kernel's existing index validity check (`raw_idx >= 0`) already handles -1 indices, so no new logic is needed.

**Anti-pattern to avoid**: Do NOT fuse `topk_length` into the kernel with `HAS_TOPK_LENGTH: tl.constexpr`. This adds a conditional branch per tile, an extra scalar load per program, and increases the kernel's parameter count — all for something that Python handles in one line.

---

### Phase 6: Chunked d_qk Processing with Single Accumulator

**Goal**: Reduce register pressure by processing d_qk in BLOCK_D-sized chunks for the QK dot product, while keeping a single full-width accumulator for P*V.

**Naming convention**: The starting kernel uses `BLOCK_H` for the head-tiling dimension. Rename to `BLOCK_M` (standard convention: M=rows of output tile, N=columns being reduced over). Update all references: `BLOCK_H→BLOCK_M`, `offs_h→offs_m`, `mask_h→mask_m`, `pid_h_block→pid_m`.

**What to do**:
1. Change from BLOCK_D=512 to BLOCK_D as a tunable constexpr (64 or 128). Recommended: **BLOCK_D=128**.

2. **QK computation**: Add an inner loop over d_qk chunks:
```python
qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
for d_start in range(0, d_qk, BLOCK_D):
    offs_d = d_start + tl.arange(0, BLOCK_D)
    mask_d = offs_d < d_qk

    q_chunk = tl.load(q_base + offs_m[:, None] * stride_q_hq + offs_d[None, :] * stride_q_d,
                       mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    k_chunk = tl.load(KV + kv_row_base[:, None] + offs_d[None, :] * stride_kv_d,
                       mask=valid[:, None] & mask_d[None, :], other=0.0)

    qk += tl.dot(q_chunk, tl.trans(k_chunk)).to(tl.float32)
```

3. **P*V computation**: Use a **single accumulator** of shape `[BLOCK_M, d_v]` — NOT 4 separate accumulators:
```python
# d_v is tl.constexpr (from Phase 2), so this is compile-time sized
acc = tl.zeros([BLOCK_M, d_v], dtype=tl.float32)
offs_dv = tl.arange(0, d_v)

# Single V load and single dot product per tile
v_ptrs = KV + kv_row_base[:, None] + offs_dv[None, :] * stride_kv_d
v = tl.load(v_ptrs, mask=valid[:, None], other=0.0)
pv = tl.dot(p.to(tl.bfloat16), v)
acc = acc * alpha[:, None] + pv.to(tl.float32)
```

4. Load V using a **separate `offs_dv = tl.arange(0, d_v)`** — do NOT reuse `k_ptrs` for V loading. The starting kernel reuses `k_ptrs` (line 82: `v = tl.load(k_ptrs, ...)`), which only works when BLOCK_D >= d_v. With chunked d_qk (BLOCK_D=128 < d_v=512), you must use independent V pointers:
```python
v_ptrs = KV + kv_row_base[:, None] + offs_dv[None, :] * stride_kv_d
v = tl.load(v_ptrs, mask=valid[:, None], other=0.0)
```

**Why**: 
- BLOCK_D=512 requires too many registers per thread, limiting GPU occupancy. With BLOCK_D=128, the d_qk=512 case runs 4 QK iterations with much lower register pressure.
- Because `d_v` is `tl.constexpr` (declared in Phase 2), the accumulator `[BLOCK_M, d_v]` is compile-time sized. This enables a single V load + single dot per tile instead of 4 separate load/dot/rescale operations.
- The starting kernel's trick of reusing `k_ptrs` for V breaks when BLOCK_D < d_v. Separate `offs_dv` is required.

**Anti-pattern to avoid**: Do NOT split the accumulator into 4 parts (`acc0`, `acc1`, `acc2`, `acc3` each of `[BLOCK_M, BLOCK_D]`). This quadruples the rescale operations (`acc0 *= alpha`, `acc1 *= alpha`, ...), quadruples V loads, and makes output store code 4x longer. With `d_v` as constexpr, a single `[BLOCK_M, d_v]` accumulator is both simpler and more efficient.

---

### Phase 7: Remove Divergent Execution + Fix Alpha Semantics

**Goal**: Eliminate warp-divergent conditional branches in the inner loop and fix the online softmax rescaling.

**What to do**:
1. Replace `if/else` branches with predicated `tl.where` operations
2. Ensure conditions like `valid` are applied uniformly via masking, not branching
3. Remove any branches that check per-thread conditions — use `tl.where(condition, value_a, value_b)` instead
4. **Fix alpha when `m_i == -inf`**: The starting kernel uses `alpha = 1.0` when `m_i == -inf` (line 75). Change to `alpha = 0.0`:
```python
# Starting kernel (wrong semantics):
alpha = tl.where(m_i == float("-inf"), 1.0, tl.exp(m_i - m_new))

# Fixed:
alpha = tl.where(m_i == NEG_INF, 0.0, tl.math.exp2((m_i - m_new) * LOG2E))
```
When no valid tokens have been seen yet (`m_i == -inf`), the old accumulator should be zeroed out (alpha=0), not preserved (alpha=1). The starting kernel gets away with alpha=1 only because `acc` and `l_i` are initialized to zero — but this is fragile and semantically wrong.

5. Similarly, fix `p` computation to use predicated `tl.where` instead of `tl.exp` + post-hoc masking:
```python
# Starting kernel:
p_raw = tl.exp(scores - m_new[:, None])
p = tl.where(scores == float("-inf"), 0.0, p_raw)

# Fixed (also uses exp2 for speed):
p = tl.where(qk == NEG_INF, 0.0, tl.math.exp2((qk - m_new[:, None]) * LOG2E))
```

**Why**: GPU warps execute in lockstep. A divergent branch serializes execution — both paths run, but one is masked. Predicated ops achieve the same result without the branch overhead. The alpha fix ensures correct semantics regardless of accumulator initialization.

---

### Phase 8: Stride-based Non-contiguous Tensor Access + Robust Wrapper

**Goal**: Eliminate all `.contiguous()` calls by supporting arbitrary memory layouts via strides. Make the Python wrapper robust to different input shapes and dtypes.

**What to do**:

**Kernel side**:
1. Pass all tensor strides explicitly as kernel parameters
2. Use stride-based pointer arithmetic for all loads/stores:
```python
# Instead of assuming contiguous layout:
q_ptr = Q + pid_sq * h_q * d_qk + offs_h * d_qk + offs_d
# Use strides:
q_ptr = Q + pid_sq * stride_q_sq + offs_h * stride_q_hq + offs_d * stride_q_d
```
3. **Cast `pid_sq` to `tl.int64`** to prevent pointer overflow for large s_q:
```python
pid_sq = tl.program_id(0).to(tl.int64)
```
Also cast `kv_idx` to int64 before pointer arithmetic. int32 overflows when `s_q * stride > 2^31`, causing silent wrong results (e.g., s_q=70000).

**Wrapper side** — defensive handling:
4. Use `select` instead of `squeeze` + `contiguous` for views:
```python
# KV: support both 2D and 3D input
if kv.dim() == 3:
    kv_2d = kv.select(1, 0)         # view, no copy
else:
    kv_2d = kv

# Indices: use select for guaranteed view
if indices.shape[1] == 1:
    indices_2d = indices.select(1, 0)  # view, no copy
else:
    indices_2d = indices.squeeze(1)
```

5. **Do NOT call `.contiguous()` on `q`** — pass `q` directly and use its strides. For `[70000, 128, 512]`, contiguous() copies 3.4 GB unnecessarily.

6. Guard attn_sink dtype:
```python
if attn_sink is not None:
    attn_sink_f32 = attn_sink if attn_sink.dtype == torch.float32 else attn_sink.to(torch.float32)
else:
    attn_sink_f32 = torch.empty(h_q, dtype=torch.float32, device=q.device)
```

7. Dynamic BLOCK_M for small h_q:
```python
BLOCK_M = 64
if h_q < BLOCK_M:
    BLOCK_M = 32  # improve occupancy for small h_q
```

**Why**: `.contiguous()` allocates a new tensor and copies all data. For a `[70000, 128, 512]` query tensor, that's 3.4 GB of unnecessary copies. Defensive wrapper handling prevents silent failures from unexpected input shapes/dtypes.

---

### Phase 9: Benchmark, Find Optimal Config, Then Remove Autotune

**Goal**: Use autotuning as a **development tool** to find the optimal block configuration, then **remove it** for production and use a fixed config.

**What to do**:

**Step 1 — Autotune to discover optimal config** (temporary):
1. Add `@triton.autotune` with a broad config space:
```python
def get_autotune_configs():
    configs = []
    for block_m in [32, 64]:
        for block_n in [64, 128, 256, 512]:
            for num_warps in [4, 8]:
                configs.append(Config(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=128,
                                      num_warps=num_warps, num_stages=1))
    # Also try num_stages=2 for pipelining
    for block_m in [32, 64]:
        for block_n in [128, 256]:
            for num_warps in [4, 8]:
                configs.append(Config(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=128,
                                      num_warps=num_warps, num_stages=2))
    return configs
```
2. Run benchmarks across all target workload shapes (CONFIG1: h_q=64/topk=512, CONFIG2: h_q=128/topk=1024)
3. Record the winning config for each shape

**Step 2 — Replace autotune with fixed optimal config** (production):
4. **Remove `@triton.autotune`** and use a single `@triton.jit` kernel with fixed block sizes:
```python
# Optimal config determined through benchmarking
BLOCK_M = 64   # reduce to 32 if h_q < 64
BLOCK_N = 128
BLOCK_D = 128
num_warps = 4
num_stages = 1
```
5. Use a static grid instead of lambda:
```python
grid = (s_q, triton.cdiv(h_q, BLOCK_M))
```
6. Document the benchmark results in the file header:
```python
"""
Performance Results:
- CONFIG1 (h_q=64, topk=512): ~1140us, 6.8x speedup vs reference
- CONFIG2 (h_q=128, topk=1024): ~3990us, 4.8x speedup vs reference

Note: Autotune removed because:
1. Fixed config (M=64, N=128, D=128) is optimal for performance-critical cases
2. For small workloads, absolute time difference is negligible (<5us)
3. Removing autotune eliminates first-run compilation overhead
"""
```

**Why**: 
- Autotune compiles ALL configs on first run — for 30+ configs, this takes seconds of compilation time before any work is done.
- In production, workload shapes are known. A fixed config that's optimal for the target shapes eliminates compilation overhead entirely.
- The lambda grid (`lambda meta: ...`) required by autotune adds minor overhead vs a static tuple grid.

**Anti-pattern to avoid**: Do NOT keep `@triton.autotune` with 30-50 configs in production code. Autotune is a **benchmarking tool**, not a deployment strategy. Once you know the optimal config, hardcode it.

---

## Verification

After each phase, run the full test suite:
```bash
cd tests
python test_flash_mla_sparse_prefill_triton_v1.py
```

The test file runs all cases sequentially: correctness cases (with `check_correctness=True`, `num_runs=0`), corner cases, and performance cases (with `num_runs>0`). There are no command-line flags — all cases always run.

**Expected failures with the starting kernel:**
- **OOM on large corner cases**: `(1234, 4321, 4096)`, `(4096, 2048, 2048)` etc. will fail because `gathered_kv` exceeds GPU memory. Eliminating pre-gather (Phase 2) fixes this.
- **s_q=70000 pointer overflow**: int32 `pid_sq` overflows in pointer arithmetic, producing wrong results. Casting to int64 (Phase 8) fixes this.
- **d_qk=576 with BLOCK_D=512**: The starting kernel uses `BLOCK_D=512` for `d_qk<=512`. For `d_qk=576` it falls back to `BLOCK_D=1024`, which works but wastes registers. Chunked processing (Phase 6) handles this efficiently.

## Key Constants

| Constant | Value | Usage |
|----------|-------|-------|
| `LOG2E` | 1.4426950408889634 | `exp2(x * LOG2E)` replaces `exp(x)` for faster AMD GPU execution |
| `d_qk` | 512 (MODEL1) or 576 (V3.2) | Query/Key dimension |
| `d_v` | 512 | Value dimension (output head dim) |
| `d_nope` | 448 (MODEL1) or 512 (V3.2) | Non-positional embedding portion of d_qk |
| `d_rope` | 64 | Rotary positional embedding portion of d_qk |

## Key Files

- Initial kernel: `tests/triton_mla_kernels_prefill_optimized.py`
- Test: `tests/test_flash_mla_sparse_prefill_triton_v1.py`
- Reference: `tests/ref.py` -> `ref_sparse_attn_fwd()`
- Lib: `tests/lib.py` (test param definitions, testcase generation)
