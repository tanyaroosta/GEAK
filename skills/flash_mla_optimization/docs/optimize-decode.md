# Optimize Sparse Attention Decode Triton Kernel

High-level optimization roadmap and debugging strategies for the MLA sparse attention decode kernel on AMD MI355X (CDNA4, 256 CUs, 8 TB/s bandwidth).

## Starting Point

The initial naive implementation has these characteristics:
- Fixed block sizes, no autotuning
- All computation in float32
- Reads from pre-gathered float32 KV and a separate bool InvalidMask tensor
- Python wrapper does index_select gather, torch.cat for dual scope, .float() conversion, .contiguous() copies, NaN replacement, and post-processing (attn_sink + lonely query) all as separate operations
- Falls back to PyTorch matmul for large topk (> 8192)

## Architecture Context

MLA stores K and V concatenated: `kv[..., :d_v]` is V, the full `kv[..., :d_qk]` is used for QK score.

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

4. **Split-K for parallelism on large topk.** When topk is large, a single CTA iterates over all KV tokens sequentially, leaving most SMs idle. Splitting along the K dimension exposes inter-SM parallelism at the cost of a cheap combine step.

5. **Minimize Python overhead for small batches.** For batch=2, kernel launch overhead and allocator cost can dominate. Use buffer pools, pre-computed strides, and fixed (non-autotuned) configs to keep Python-side overhead minimal.

---

## Optimization Roadmap

Follow these stages in order. Each phase is independently verifiable -- run correctness tests after each step.

**Critical**: Large-topk workloads can trigger GPU OOM and wedge the device. See [OOM Avoidance Strategies](#oom-avoidance-strategies) throughout.

---

### Stage 1: Foundation

Establish the kernel infrastructure: autotuning, in-kernel post-processing, and BF16 compute.

#### Phase 1: Autotuning + Fixed Configs

- Add `@triton.autotune` covering various BLOCK_H, BLOCK_N, num_warps combinations
- Create a non-autotuned kernel copy with the winning fixed config for tiny workloads (avoids multi-second compilation overhead)
- Categorize workloads by size (total_tokens * topk) and route tiny workloads to fixed config, larger ones to autotuned
- Include workload size category in autotune key to prevent cross-contamination between different workload scales

**Why**: One fixed config can't serve all workloads, but autotuning overhead dominates for tiny workloads.

#### Phase 2: Fuse Post-processing into Kernel

- Move attn_sink scaling into the Triton kernel. Decode uses a multiplicative sigmoid-like correction: `output *= 1 / (1 + exp(attn_sink - lse))`, which differs from prefill's logsumexp merge
- Handle lonely queries (l_i == 0) inside the kernel: zero output, set LSE to +inf
- Delete the Python-side post-processing code

**Why**: Eliminates two Python-side full-tensor passes and their kernel launches.

#### Phase 3: BF16 Compute

- Cast Q, K loads to bf16 before dot products for 2x tensor core throughput
- Cast attention weights P to bf16 before P*V accumulation
- Accept bf16 inputs directly, remove Python-side .float() conversion
- Keep online softmax state (m_i, l_i, qk scores) in float32 for numerical stability

**Why**: BF16 tensor core throughput is 2x float32 on CDNA4.

---

### Stage 2: FP8 & Gather Optimization

Replace Python-side gather with Triton kernels that read directly from the FP8 quantized KV cache.

#### Phase 4: FP8 KV Cache with Triton Gather+Dequantize

- Write Triton gather+dequant kernels that read FP8 data from the blocked KV cache, dequantize, and output bf16
- Two model-specific data formats must be handled:
  - **MODEL1**: 7 tiles x 64 FP8 nope + RoPE as byte pairs; E8M0 uint8 scales (`scale = exp2(uint8_value - 127.0)`)
  - **V3.2**: 4 tiles x 128 FP8 nope + RoPE as byte pairs; float32 inline scales
- RoPE reconstruction: load two bytes, combine as uint16, bitcast to bf16
- Use int64 pointer arithmetic to avoid overflow for large KV caches
- Add NaN clamping after dequantization

**Why**: FP8 halves memory bandwidth. Moving gather+dequant into Triton replaces many separate PyTorch kernels with one.

#### Phase 5: Eliminate Python-side Gather Operations

- **Dual-scope fusion**: Instead of torch.cat for main+extra KV, process scopes sequentially sharing the same online softmax state
- **Unified buffer**: Write main and extra into a single pre-allocated buffer at different offsets
- **Fuse topk_length masking** into the gather kernel (check validity from indices, don't pass a separate mask)
- **Fuse NaN handling** into the gather kernel (inline, not a separate pass)
- Eliminate .contiguous() copies (gather output is already contiguous)
- Reuse dummy tensors for unused kernel arguments instead of allocating empty tensors

**Why**: Each eliminated Python operation removes a kernel launch + memory allocation + global memory pass.

---

### Stage 3: Scaling to Large TopK

Handle topk > 8192 safely (no OOM, no PyTorch fallback) and split code by model variant.

#### Phase 6: Chunked Attention for Large TopK

- Fix int32 pointer overflow by casting to int64 for all pointer arithmetic
- When the intermediate buffer would exceed ~2 GB, chunk along the token dimension so each chunk fits in memory
- Combine chunked results via online softmax
- Delete the PyTorch matmul fallback path entirely -- all topk sizes must use Triton

**Why**: The PyTorch fallback for large topk uses float32 matmul which can OOM and wedge the GPU. Chunked Triton is faster and safer.

#### Phase 7: Separate MODEL1 and V3.2 Code Paths

- Split the monolithic kernel into model-specific modules so each can be independently optimized
- The main entry point becomes a thin dispatcher that routes by d_qk
- Simplify to FP8-only (remove BF16 KV cache code paths)

**Why**: Different data layouts benefit from model-specific tile sizes, scale loading patterns, and autotune configs without cross-contamination.

---

### Stage 4: Kernel Fusion

Fuse gather+dequant+attention into a single kernel to eliminate intermediate buffers -- the most impactful optimization stage.

#### Phase 8: Attention Kernel Enhancement

- Expand autotune configs: larger BLOCK_N options for high-topk workloads, wider BLOCK_H range, CDNA4-targeted configs
- Batch-load all dequantization scales upfront before the tile loop (instruction-level parallelism)
- Pre-compute base pointers outside tile loops to reduce redundant pointer arithmetic

**Why**: Larger BLOCK_N means fewer loop iterations and better coalescing for large topk. Batched scale loading exposes ILP.

#### Phase 9: 1D Fused Gather Kernel for Dual Scope

- Replace two separate kernel launches (main + extra gather) with a single 1D fused kernel
- Compute total work items = main_work + extra_work, branch on program_id to select scope
- Output both scopes into a unified buffer at different offsets
- Fall back to separate launches when constexpr parameters differ between scopes or workload is large enough that per-scope autotuning matters

**Why**: A 2D grid wastes thread blocks when main and extra topk differ greatly. The 1D layout ensures every thread block does useful work.

#### Phase 10: Fused Gather+Dequant+Attention Kernel

This is the most impactful optimization -- fuse gather, dequantization, and attention into a single kernel.

- Inside the BLOCK_N loop over topk: load block indices, compute block/offset, load FP8 KV data directly from cache, dequantize, compute QK dot product, update online softmax, accumulate P*V -- all without materializing an intermediate KV buffer
- Tile the d_qk dimension with explicit tile accumulators (7 tiles for nope + 1 for rope in MODEL1)
- Create both single-scope and dual-scope variants. The dual-scope variant processes main scope first, then extra, sharing the same softmax state
- Use benchmark-driven dispatch heuristics to decide when fused vs 2-phase is faster (fused wins for smaller topk; 2-phase can win for very large topk)

**Why**: Eliminates the `[total_tokens, topk, d_qk]` intermediate buffer, cutting global memory traffic by ~3x.

#### Phase 11: Grid Swap for Cache Locality

- Swap grid dimensions so the head dimension is fast-varying (program_id(0)) and the token dimension is slow-varying
- On AMD CDNA GPUs, consecutive CTAs in the fast dimension process the same token with different heads, sharing KV data in L1/L2 cache
- Apply to both single-scope and dual-scope fused kernels

**Why**: With the old layout (token fast-varying), adjacent CTAs read different tokens' KV data, thrashing the cache.

---

### Stage 5: Split-K & Peak Performance

Parallelize the topk dimension via Split-K, then apply hardware-specific tuning.

#### Phase 12: Split-K for Large TopK

Two variants:

**Fused Split-K** (for fused gather+attention path):
- Add a third grid dimension for split_k; each CTA processes a topk chunk and writes partial (output, lse) results
- Create dedicated combine kernels for common split_k values (2, 4, 8) to avoid loop overhead
- Fuse attn_sink computation into the combine step
- Adaptive split_k selection based on topk size
- Create both single-scope and dual-scope Split-K variants

**2-Phase Split-K** (for separate gather + attention path):
- Operates on pre-gathered dense KV
- Used when the fused path isn't applicable

**Why**: For large topk, a single CTA iterates sequentially over thousands of tokens, leaving most SMs idle. Split-K exposes inter-SM parallelism.

#### Phase 13: Buffer Pool for Split-K Intermediates

- Cache intermediate split-K buffers (partial output + LSE) to avoid repeated allocation overhead
- Pre-compute and cache stride values alongside buffers
- Especially impactful for small batch sizes where allocator overhead dominates

**Why**: ~15% speedup for batch=2 by eliminating torch.empty() overhead.

#### Phase 14: AMD Buffer Ops Safety Guard

- Detect when KV cache exceeds ~2GB and disable AMD's buffer_ops optimization (which uses int32 address arithmetic that overflows)
- Cast strides to int64 inside kernels before block-pointer multiplication
- Check both caches for dual-scope

**Why**: int32 overflow causes silent data corruption. Runtime detection keeps the fast path for common cases.

#### Phase 15: Hardware-Specific Tuning

- MFMA instruction size hints (matrix_instr_nonkdim) for better occupancy
- Smaller tile sizes in combine kernels for better L1 cache utilization
- Triton cache persistence to avoid cold-start compilation
- Pre-compute loop-invariant values, remove redundant NaN checks
- Batch-load KV tiles before compute to separate memory-bound from compute-bound phases

---

## OOM Avoidance Strategies

Decode kernels can easily exceed GPU memory. On AMD MI355X, OOM triggers a GPU memory fault that **wedges the GPU** -- all subsequent operations hang until reset. These three defense layers must be applied throughout.

### Anti-pattern: Float32 Fallback

**Never** fall back to PyTorch float32 matmul for large topk. For b=148, topk=16384, d_qk=576: the float32 buffer alone is ~9.66 GB, causing an unrecoverable GPU fault. Always use a Triton kernel path.

### Defense Layers

| Layer | Strategy | When | Effect |
|-------|----------|------|--------|
| **Token chunking** | Split along token dimension when buffer > 2 GB | Always check before allocation | Each chunk fits in memory |
| **BF16 intermediates** | Never use float32 for intermediate buffers | Always | 2x less memory than float32 |
| **Split-K** | Use Triton Split-K instead of PyTorch fallback | topk >= 8192 | Avoids PyTorch matmul entirely |
| **No float32 fallback** | Delete PyTorch matmul path | Always | Prevents the OOM anti-pattern |

These are layered: token chunking bounds the buffer, BF16 halves it, and Split-K eliminates the need for any fallback. Together they handle any (batch, topk, d_qk) combination without OOM.

---

## Final Dispatch Architecture

```
triton_sparse_attn_decode(q, kv_scope, extra_kv_scope, ...)
  |
  +-- d_qk == 512 (MODEL1)
  |     +-- single scope:
  |     |     +-- topk < threshold: fused gather+attn kernel
  |     |     +-- topk >= threshold: fused gather+attn + split-K + combine
  |     +-- dual scope:
  |           +-- buffer > 2GB: chunk by tokens
  |           +-- small workload: fused dual-scope kernel
  |           +-- large workload: separate gather + attention (+ split-K if needed)
  |
  +-- d_qk == 576 (V3.2)
        +-- separate gather + attention (+ split-K if topk large)
```

---

## Reference Formulas

Non-obvious mathematical identities and hardware-specific details that are hard to derive from code alone.

### Online Softmax (exp2 form, faster on AMD)

All `exp(x)` should be replaced with `exp2(x * LOG2E)` where `LOG2E = 1.4426950408889634`. This applies to:
- Softmax rescaling: `alpha = exp2((m_old - m_new) * LOG2E)`
- Attention weights: `p = exp2((qk - m) * LOG2E)`
- Accumulator correction: `acc *= exp2((m_old - m_new) * LOG2E)`

### Attn_sink: Decode vs Prefill (different formulas)

**Decode** uses a multiplicative sigmoid-like correction (NOT logsumexp merge):
- `output *= l_i / (l_i + exp2((attn_sink - m_i) * LOG2E))`
- When `l_i == 0` (lonely query): output = 0, LSE = +inf
- This is equivalent to `output *= 1 / (1 + exp(attn_sink - lse))`

**Prefill** uses logsumexp merge:
- `new_lse = log(exp(kernel_lse) + exp(attn_sink))` (numerically stabilized)
- `output *= exp(kernel_lse - new_lse)`
- Must handle all 4 combinations of +inf/-inf in (kernel_lse, attn_sink)

Using the wrong formula produces subtly wrong results that may pass loose tolerance checks.

### FP8 Dequantization

**E8M0 scale format (MODEL1)**: `scale = exp2(uint8_value - 127.0)` -- power-of-2 exponent only, no mantissa. Each uint8 byte encodes one scale value.

**Dequantization**: `bf16_value = fp8_value.to(bf16) * scale`

**NaN clamping after dequant**: `value = clamp(where(isnan(value), 0, value), -65504, +65504)` -- BF16 range is [-65504, 65504].

### RoPE Byte-pair Reconstruction

RoPE data is stored as raw bytes (not typed FP8). To reconstruct bf16:
- Load two adjacent bytes: `lo` (even offset), `hi` (odd offset)
- Combine: `uint16_val = lo.to(uint16) | (hi.to(uint16) << 8)`
- Bitcast: `bf16_val = uint16_val.to(bf16, bitcast=True)`

This is NOT the same as loading a bf16 -- the bytes must be manually reassembled because the KV cache stores them as raw uint8.

### MODEL1 KV Cache Layout (d_qk=512)

Per-token data (576 bytes total):
- Bytes 0-447: FP8 nope data (7 tiles x 64 elements)
- Bytes 448-575: RoPE data (64 bf16 values stored as 128 raw bytes)

Per-token scales (8 bytes): 7 x E8M0 uint8 scales + 1 padding byte, stored at offset `block_size * 576` within each block.

### V3.2 KV Cache Layout (d_qk=576)

Per-token data (656 bytes total):
- Bytes 0-511: FP8 nope data (4 tiles x 128 elements)
- Bytes 512-527: 4 x float32 scales (inline, not E8M0)
- Bytes 528-655: RoPE data (64 bf16 values stored as 128 raw bytes)

### Split-K Online Softmax Combine

To merge two partial results (out_a, lse_a) and (out_b, lse_b):
- `max_lse = max(lse_a, lse_b)`
- `w_a = exp(lse_a - max_lse)`, `w_b = exp(lse_b - max_lse)`
- `output = (out_a * w_a + out_b * w_b) / (w_a + w_b)`
- `lse = max_lse + log(w_a + w_b)`

This is NOT a simple average -- each partial has its own normalization that must be respected.

### AMD CDNA Grid Dispatch Order

`program_id(0)` is the fastest-varying dimension. For cache locality, make the head dimension fast-varying and the token dimension slow-varying: `grid = (cdiv(h_q, BLOCK_H), total_tokens)`. This way consecutive CTAs share KV data in L1/L2.

---

## Debugging Strategies

When correctness tests fail during optimization, use these strategies to isolate the issue.

### Numerical Debugging

1. **Compare against reference**: The reference implementation in `ref.py` is the ground truth. Always compare output AND lse values, not just output.
2. **Check tolerance thresholds**: bf16 dot products introduce rounding. Use `atol=1e-2, rtol=1e-2` for bf16 output, tighter for float32 intermediates.
3. **Isolate the failing dimension**: If output differs, check whether the error is in the nope region (FP8 dequant issue) or rope region (byte reconstruction issue).
4. **NaN propagation**: NaN in KV data propagates through softmax and corrupts all heads for that token. Always clamp after dequantization.
5. **Online softmax bugs**: The most common mistake is forgetting to rescale old accumulators when the running max changes. Verify `acc *= exp2((old_max - new_max) * LOG2E)` is applied to ALL accumulators.

### Performance Debugging

1. **Roofline analysis**: Decode is bandwidth-bound. Calculate theoretical bandwidth utilization = (bytes read + bytes written) / kernel_time. If utilization < 50%, there's likely redundant memory traffic.
2. **Autotune config inspection**: Print which config autotune selected. If it picks an unexpected config, the workload categorization may be wrong.
3. **Kernel launch overhead**: For small batches, time the Python wrapper separately from the kernel. If Python overhead > kernel time, you need buffer pools and fixed configs.
4. **Register pressure**: If the compiler spills to local memory, reduce BLOCK_H or the number of accumulators. Check `triton.compiler` output for register counts.

### Common Pitfalls

- **int32 pointer overflow**: Any tensor > 2GB needs int64 arithmetic for pointer computation. Symptoms: garbage output, silent wrong results, or GPU fault.
- **AMD buffer_ops**: Silently uses int32 for addresses. Disable when KV cache > 2GB.
- **Constexpr branching**: When a tl.constexpr parameter differs between scopes in a fused kernel, it forces separate compilation. If the kernel tries to use one scope's constexpr for the other, it produces wrong results.
- **Grid dimension ordering**: On AMD, program_id(0) is fast-varying. Getting this wrong doesn't cause incorrect results but can halve performance.
- **Lonely query masking**: When l_i == 0 (no valid KV tokens), the output must be zero and LSE must be +inf. Dividing by l_i without this guard produces NaN.
- **Attn_sink formula**: Decode uses `output *= l_i / (l_i + exp(attn_sink - max))`, NOT the logsumexp merge used in prefill. Using the wrong formula produces subtly wrong results that may pass loose tolerance checks.
- **Split-K combine**: The combine step must use the log-sum-exp weighting, not a simple average. Each partial result has its own (max, lse) that must be properly merged.
