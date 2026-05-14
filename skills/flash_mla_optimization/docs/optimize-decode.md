# Optimize Sparse Attention Decode Triton Kernel

You are an expert GPU kernel optimization engineer. Your task is to optimize the MLA (Multi-head Latent Attention) sparse attention **decode** Triton kernel step by step, starting from the initial naive implementation in `tests/triton_mla_kernels.py` (function `triton_sparse_attn_decode`).

## Starting Point

The initial kernel file `tests/triton_mla_kernels.py` (function `triton_sparse_attn_decode`) contains:
- A Python wrapper `triton_sparse_attn_decode()` that:
  - Calls `process_kv_scope()` per scope using `index_select` to pre-gather KV into `[b*s_q, topk, d_qk]`
  - If extra_kv_scope exists, `torch.cat` main and extra gathered KV together
  - Converts to float32, replaces NaN with 0.0
  - Calls `.contiguous()` on all inputs
  - Routes to Triton (topk <= 8192) or PyTorch fallback (topk > 8192)
  - Does attn_sink and lonely-query post-processing in Python
- A Triton kernel `_sparse_decode_attn_kernel` with:
  - Fixed block sizes: BLOCK_H=64, BLOCK_N=128, BLOCK_D=128
  - Grid: `(total_tokens, cdiv(h_q, BLOCK_H))`
  - Online softmax using `exp2` with `LOG2E = 1.4426950408889634`
  - d_qk chunked with inner loop, d_v uses 4 explicit accumulators (acc_0..acc_3)
  - Reads from pre-gathered float32 KV and InvalidMask tensors

Available for validation:
- **Reference**: `tests/ref.py` -> `ref_sparse_attn_decode()`
- **Unit test**: `tests/test_flash_mla_sparse_decoding.py`
- **Target GPU**: AMD MI355X (CDNA4, 256 CUs, 8 TB/s bandwidth)

## Architecture Context

MLA (Multi-head Latent Attention) stores K and V concatenated: `kv[..., :d_v]` is V, the full `kv[..., :d_qk]` is used for QK score. Two model configurations:

| | MODEL1 (d_qk=512) | V3.2 (d_qk=576) |
|---|---|---|
| d_nope | 448 | 512 |
| d_rope | 64 | 64 |
| d_v | 512 | 512 |
| h_q | 64 or 128 | 128 |
| Dual scope | Yes (main + extra KV cache) | No (single scope) |

Decode supports **dual KV scopes**: a main scope and an optional extra scope with independent KV caches, block sizes, topk values, and topk_lengths. Results must be combined via online softmax.

## Optimization Roadmap

Follow these phases **in order**. Each phase is independently verifiable. Run correctness tests after each step.

---

### Phase 1: Add Autotuning

**Goal**: Let Triton search for optimal (BLOCK_H, BLOCK_N, num_warps) per workload shape.

**What to do**:
1. Add `@triton.autotune` with configs:
   - BLOCK_H: [16, 32, 64], BLOCK_N: [64, 128], num_warps: [4, 8], num_stages: [1]
2. Set autotune `key=['total_tokens', 'h_q', 'total_topk', 'd_qk']`
3. Change grid to lambda: `grid = lambda meta: (total_tokens, triton.cdiv(h_q, meta['BLOCK_H']))`

**Why**: Decode workloads vary dramatically (batch 2 vs 256, topk 128 vs 16384). One fixed config can't serve all.

---

### Phase 2: Fixed Config for Small Workloads

**Goal**: Skip autotune compilation overhead for small workloads.

**What to do**:
1. Create a non-autotuned kernel copy with fixed config: BLOCK_H=16, BLOCK_N=64, num_warps=4, num_stages=1
2. Define workload size categories:
```python
def _get_workload_size_category(total_tokens, topk):
    total_elements = total_tokens * topk
    if total_elements < 10_000:     return 0   # tiny
    elif total_elements < 100_000:  return 1   # small
    elif total_elements < 1_000_000: return 2  # medium
    else:                           return 3   # large
```
3. Use category 0 for fixed kernel, categories 1-3 for autotuned kernel
4. Include workload category in autotune key to prevent cross-contamination

**Why**: First-run autotune compilation can take seconds. For tiny workloads (batch=2, topk=128), the compilation time dominates.

---

### Phase 3: Fuse Post-processing into Kernel

**Goal**: Move attn_sink, lonely-query handling from Python into the Triton kernel.

**What to do**:
1. Add `HAS_ATTN_SINK: tl.constexpr` and `AttnSink` pointer
2. At kernel end, after computing output and LSE:
```python
if HAS_ATTN_SINK:
    attn_sink_val = tl.load(AttnSink + offs_h, mask=mask_h, other=0.0)
    # Decode uses multiplicative correction, not logsumexp merge:
    exp_attn_sink_minus_m = tl.math.exp2((attn_sink_val - lse) * LOG2E)
    denominator = l_i + exp_attn_sink_minus_m
    output_scale = 1.0 / denominator
    # Scale all accumulators
    acc_0 *= output_scale[:, None]
    acc_1 *= output_scale[:, None]
    ...
```
Note: **Decode** uses `output *= 1/(1 + exp(attn_sink - lse))` (sigmoid-like), which differs from prefill's logsumexp merge.

3. Handle lonely queries (l_i == 0): zero output, set LSE to +inf
4. Delete Python-side post-processing code

**Why**: Eliminates two Python-side tensor passes (attn_sink scaling + lonely query masking).

---

### Phase 4: BF16 Compute

**Goal**: Use bfloat16 for P*V dot products.

**What to do**:
1. Cast `p` to `tl.bfloat16` before `tl.dot(p, v)`
2. Accept bf16 inputs (previously converted to float32 in Python)
3. Keep QK and softmax in float32, output in bf16

**Why**: BF16 tensor core throughput is 2x float32 on CDNA4.

---

### Phase 5: FP8 KV Cache with Triton Gather+Dequantize

**Goal**: Replace Python-side `index_select` on bf16 KV with a Triton kernel that gathers from FP8 quantized KV cache and dequantizes to bf16.

**What to do**:

The KV cache is stored as FP8 (float8_e4m3fn) with per-tile scales. Two data formats:

**MODEL1 layout (d_qk=512)**:
- Per-token data: 576 bytes = 448 bytes FP8 nope + 128 bytes RoPE (64 x bf16 stored as byte pairs)
- Per-token scales: 8 bytes = 7 x uint8 (E8M0 format) + 1 padding byte
- Scales stored at offset `block_size * 576` within each block
- E8M0 dequantization: `scale = exp2(uint8_value - 127.0)` (power-of-2 exponent)
- tile_size=64, num_tiles=7

**V3.2 layout (d_qk=576)**:
- Per-token data: 656 bytes = 512 bytes FP8 nope + 16 bytes scales (4 x float32) + 128 bytes RoPE
- tile_size=128, num_tiles=4
- Scales are float32, inline with data

**RoPE byte reconstruction** (both models):
```python
# RoPE is bf16 stored as two uint8 bytes (little-endian)
rope_lo = tl.load(ptr, ...)      # low byte
rope_hi = tl.load(ptr + 1, ...)  # high byte
rope_uint16 = rope_lo.to(tl.uint16) | (rope_hi.to(tl.uint16) << 8)
rope_bf16 = rope_uint16.to(tl.bfloat16, bitcast=True)
```

1. Write a Triton gather+dequant kernel:
   - Grid: 1D `(cdiv(total_tokens * topk, BLOCK_TK),)` — each program handles BLOCK_TK (token, topk) pairs
   - For each index: compute `block_idx = index // block_size`, `offset = index % block_size`
   - Load FP8 data from the block, load scale, dequantize, write bf16 to output buffer
2. Add autotune on BLOCK_TK: [8, 16, 32, 64, 128, 256, 512]

**Why**: FP8 KV cache halves memory bandwidth (1 byte vs 2 bytes per element). Decode is memory-bandwidth-bound, so this directly translates to ~2x speedup potential.

---

### Phase 6: Eliminate Python-side Gather Operations

**Goal**: Remove all remaining Python tensor operations before kernel launch.

**What to do**:
1. **Online softmax across scopes**: Process main and extra KV scopes sequentially with shared softmax state instead of `torch.cat`:
   - Run gather+dequant for main scope -> Triton attention on main scope -> get partial (out, lse)
   - Run gather+dequant for extra scope -> Triton attention that continues from the partial state
   - This avoids the `torch.cat([main_kv, extra_kv], dim=2)` allocation
2. **Unified buffer**: Allocate a single output buffer for both scopes, write main at offset 0, extra at offset topk_main
3. **Fuse topk_length masking into gather kernel**: Add `HAS_TOPK_LENGTH: tl.constexpr`, compute `is_invalid |= (k_idx >= topk_length[batch_idx])` inside the kernel
4. **Fuse NaN handling**: Replace `gathered_kv[gathered_kv != gathered_kv] = 0.0` with `tl.where(val != val, 0.0, val)` inside the gather kernel

**Why**: Each eliminated Python operation removes a kernel launch + memory allocation + global memory read/write pass.

---

### Phase 7: Attention Kernel Enhancement

**Goal**: Expand autotune configs and add larger BLOCK_N for the attention kernel.

**What to do**:
1. Add BLOCK_N options: 256, 512 for large topk cases
2. Add BLOCK_H options: 8, 16, 32, 64, 128
3. Add CDNA4-targeted configs: 8 warps with BLOCK_N=512
4. Autotune key: `[total_tokens, h_q, total_topk, d_qk]`

**Why**: Large topk (>1024) benefits from larger BLOCK_N to reduce loop iterations and improve memory coalescing.

---

### Phase 8: Chunked Attention for Very Large TopK

**Goal**: Handle topk > 8192 without falling back to PyTorch.

**What to do**:
1. For `total_topk > 65536`: chunk along KV dimension with chunk_size=32768
   - Run attention kernel per chunk, each produces partial (out, lse)
   - Merge results via online softmax:
   ```python
   max_lse = max(lse_a, lse_b)
   out = out_a * exp(lse_a - max_lse) + out_b * exp(lse_b - max_lse)
   out /= exp(lse_a - max_lse) + exp(lse_b - max_lse)
   ```
2. For intermediate buffer > 2GB: chunk along the token dimension
   - `max_tokens = 2GB // (total_topk * d_qk * 2)`
   - Process each token chunk independently, concatenate outputs
3. Delete the PyTorch fallback path entirely

**Why**: The v1 kernel falls back to pure PyTorch `softmax + matmul` for large topk. Chunked Triton is 5-10x faster.

---

### Phase 9: Fused Gather+Dequant+Attention Kernel

**Goal**: Fuse gather, dequantization, and attention into a single kernel — eliminate the intermediate KV buffer entirely.

This is the most impactful optimization. The kernel goes from sparse indices directly to attention output in one pass.

**What to do**:

1. Create a fused kernel that inside the BLOCK_N loop:
   - Loads block indices from `indices_in_kvcache`
   - Computes `block_idx = index // block_size`, `offset = index % block_size`
   - Loads FP8 KV data directly from the block cache
   - Loads and applies dequantization scales
   - Computes QK dot product
   - Updates online softmax accumulators
   - Accumulates P*V

2. **Tile the d_qk dimension** with explicit accumulators:
   - MODEL1: 8 tile accumulators (7 for nope tiles of 64, 1 for rope of 64)
   - Process each tile: load Q tile, load K tile (gather+dequant), accumulate QK

3. **Batched scale loading**: Load ALL scales up front before the tile loop:
```python
# Load all 7 E8M0 scales at once (MODEL1)
scale_0 = tl.load(scale_ptr + 0, ...)
scale_1 = tl.load(scale_ptr + 1, ...)
...
scale_6 = tl.load(scale_ptr + 6, ...)
# Convert: scale_bf16 = exp2(uint8.to(f32) - 127.0).to(bf16)
```
Then process each tile with its pre-loaded scale. This improves memory access locality vs loading one scale per tile.

4. **NaN/overflow clamping** after dequantization:
```python
dequant = tl.where(dequant != dequant, 0.0, dequant)  # NaN -> 0
dequant = tl.maximum(tl.minimum(dequant, 65504.0), -65504.0)  # BF16 range clamp
```

5. Create **dual-scope variant**: process main and extra scopes sequentially in the same kernel, sharing online softmax accumulators (m_i, l_i, acc). This avoids a second kernel launch.

6. **Grid**: `(total_tokens, cdiv(h_q, BLOCK_H))`

**Why**: The separate gather+attend path materializes a `[total_tokens, topk, d_qk]` bf16 buffer in global memory. The fused kernel reads FP8 data once from cache and produces output directly — cutting global memory traffic by ~3x.

---

### Phase 10: Grid Swap for Cache Locality

**Goal**: Improve L2 cache hit rate by reordering thread block assignment.

**What to do**:
1. Swap grid dimensions from `(total_tokens, cdiv(h_q, BLOCK_H))` to `(cdiv(h_q, BLOCK_H), total_tokens)`:
```python
# Before: pid_t = tl.program_id(0), pid_h = tl.program_id(1)
# After:  pid_h = tl.program_id(0), pid_t = tl.program_id(1)
```

2. Update grid lambda accordingly:
```python
grid = lambda meta: (triton.cdiv(h_q, meta["BLOCK_H"]), total_tokens)
```

**Why**: With pid_h as the fast-varying (x) dimension, consecutive thread blocks process the **same token** with different head blocks. Since they all read the same KV data, L2 cache hit rate improves significantly. With the old layout (pid_t fast), adjacent blocks read different tokens' KV data, thrashing the L2.

---

### Phase 11: 1D Fused Gather Kernel for Dual Scope

**Goal**: Replace the 2D grid `(work, 2)` dual-scope gather with a 1D grid that distributes work evenly.

**What to do**:
1. Compute work items: `num_main_pids = cdiv(total_tokens * topk_main, BLOCK_TK)`, `num_extra_pids = cdiv(total_tokens * topk_extra, BLOCK_TK)`
2. Launch 1D grid: `(num_main_pids + num_extra_pids,)`
3. Inside kernel, determine scope from pid:
```python
if pid < num_main_pids:
    # Process main scope: compute (token_idx, topk_idx) from pid
    kv_cache = main_kv_cache
    ...
else:
    # Process extra scope
    adjusted_pid = pid - num_main_pids
    kv_cache = extra_kv_cache
    ...
```
4. Output writes to a unified buffer: main at `[0:topk_main]`, extra at `[topk_main:topk_main+topk_extra]`

**Dispatch threshold**: Use 1D fused when `total_elements < 150,000`. For larger workloads, use two separate kernel launches (the autotuner works better).

**Why**: The 2D grid `(max_work, 2)` wastes thread blocks when main and extra topk differ greatly (e.g., topk_main=128, topk_extra=1024).

---

### Phase 12: Split-K for Large TopK

**Goal**: Parallelize the topk dimension for large topk values.

**What to do**:

1. **Partial kernel**: Partition topk into `split_k` chunks. Each chunk runs an independent fused gather+attention kernel instance:
   - Grid: `(cdiv(h_q, BLOCK_H), total_tokens, split_k)` — 3D grid
   - `pid_k = tl.program_id(2)` determines which topk chunk to process
   - Each instance computes `topk_start = pid_k * topk_per_split`, `topk_end = min(topk_start + topk_per_split, topk)`
   - Outputs partial `(output, lse)` to buffer: `partial_out[split_k, total_tokens, h_q, d_v]`, `partial_lse[split_k, total_tokens, h_q]`

2. **Combine kernel**: Merges partial results using online softmax:
```python
# Find max LSE across splits
max_lse = max(partial_lse[0], partial_lse[1], ..., partial_lse[split_k-1])
# Compute per-split weights
for k in range(split_k):
    weight_k = exp(partial_lse[k] - max_lse)
    output += weight_k * partial_out[k]
    total_weight += weight_k
output /= total_weight
# Fuse attn_sink into combine:
if HAS_ATTN_SINK:
    sink_scale = 1.0 / (1.0 + exp(attn_sink - combined_lse))
    output *= sink_scale
```

3. **Split-K selection heuristic**:
```python
def _select_split_k(topk, h_q, total_tokens):
    if topk >= 8192: return 4
    else: return 2
```
   - Single-scope: trigger split-K when `topk >= 8192`
   - Dual-scope: trigger when any of:
     - `total_tokens <= 8 AND (h_q >= 128 OR total_topk >= 1024)` -> split_k=2
     - `h_q <= 64 AND total_topk >= 1024 AND 8 < total_tokens <= 128` -> split_k=2
     - `total_tokens > 64 AND total_topk >= 2048` -> split_k from heuristic

4. **Specialized combine kernels** (avoid loop overhead for common split_k values):
   - `_combine_splitk_kernel_2`: hardcoded for split_k=2, no loop, max throughput
   - `_combine_splitk_kernel`: hardcoded for split_k=4
   - `_combine_splitk_kernel_8_optimized`: autotuned for split_k=8 with BLOCK_D tuning
   - Each variant fuses attn_sink computation

**Why**: For topk=16384, a single kernel iterates over 16K tokens sequentially. Split-K=4 gives 4x parallelism on the topk dimension. The combine step is cheap (only over d_v, not topk).

---

### Phase 13: SplitKBufferPool

**Goal**: Cache intermediate split-K buffers to avoid repeated allocation.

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
2. Use it in the split-K dispatch path instead of `torch.empty()` on every call

**Why**: During inference, the same (batch, h_q, topk) shapes repeat. `torch.empty()` has non-trivial overhead (CUDA allocator lock + fragmentation) when called thousands of times.

---

### Phase 14: AMD Buffer Ops Safety Guard

**Goal**: Prevent int32 overflow in AMD's buffer_ops optimization for large KV caches.

**What to do**:
1. Define threshold: `BUFFER_OPS_DISABLE_THRESHOLD = 2 * 1024 * 1024 * 1024` (2 GB = INT32_MAX)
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
3. For dual-scope: check both caches with OR

**Why**: AMD's buffer_ops optimization uses int32 for address calculations. When the KV cache exceeds ~2GB, the int32 overflows and causes silent data corruption. This guard disables the optimization for large caches.

---

### Phase 15: Kernel Dispatch Architecture

**Goal**: Build the hierarchical dispatch that routes each workload to the optimal kernel path.

**Final dispatch tree**:
```
triton_sparse_attn_decode(q, kv_scope, extra_kv_scope, ...)
  |
  +-- d_qk == 512 (MODEL1)
  |     +-- single scope:
  |     |     +-- Always fused gather+attn kernel
  |     |     +-- topk >= 8192: fused + split-K + combine
  |     |
  |     +-- dual scope:
  |           +-- buffer > 2GB: chunk by tokens, fallback path
  |           +-- _should_use_fused_dual_scope() == True:
  |           |     fused dual-scope kernel (buffer-pool-backed)
  |           +-- else: separate gather + unified attention
  |
  +-- d_qk == 576 (V3.2)
        +-- single scope: separate gather + attention (no fused kernel)
        +-- dual scope: separate gather + attention
```

**Dual-scope fused eligibility heuristic**:
```python
def _should_use_fused_dual_scope(total_tokens, h_q, total_topk):
    if total_tokens <= 4:                              return True
    if h_q <= 64 and total_topk <= 800:                return total_tokens <= 256
    if h_q <= 64 and total_topk >= 1024:               return total_tokens <= 128
    return False
```

**Why**: No single kernel path is optimal for all workloads. Small batches benefit from fused kernels (fewer launches). Large batches with large topk need split-K. Very large buffers need chunking.

---

### Phase 16: Autotune the Fused Kernels

**Goal**: Add autotuning to fused gather+attention kernels.

**What to do**:
1. Single-scope fused kernel autotune configs (all num_warps=4, num_stages=1):

| BLOCK_H | BLOCK_N |
|---------|---------|
| 16 | 128, 256 |
| 32 | 128, 256 |
| 64 | 64, 128, 256 |
| 128 | 64, 128, 256 |

   Key: `[total_tokens, h_q, topk]`

2. Dual-scope fused kernel: similar configs with num_warps=[4, 8], num_stages=[1, 2]
   Key: `[total_tokens, h_q, topk_main, topk_extra]`

3. Split-K fused kernel: BLOCK_H=[32, 64, 128], BLOCK_N=[8, 16, 32, 64]
   Key: `[total_tokens, h_q, topk_per_split]`

**Why**: The fused kernel has different register pressure than the separate attention kernel (it also does gather+dequant). It needs its own autotune configs.

---

### Phase 17: Micro-optimizations

**Goal**: Final 1-5% improvements that compound.

**What to do**:
1. **Pre-compute output store base pointers** outside the main loop:
```python
row_ptrs = Output + pid_t * stride_o_t + offs_h * stride_o_h
# Inside loop: tl.store(row_ptrs + offs_v * stride_o_d, ...)
```

2. **Pre-compute stride products** as Python-side constants before kernel launch

3. **int64 for ALL pointer arithmetic** to prevent overflow:
```python
pid_t = tl.program_id(1).to(tl.int64)
stride_kv_block_64 = tl.cast(stride_kv_block, tl.int64)
```

4. **Remove redundant NaN checks** — only check in the gather kernel, not in attention

5. **Triton cache persistence**:
```python
os.environ['TRITON_CACHE_DIR'] = '.triton_cache/'
```
This persists compiled kernels across runs, avoiding re-compilation.

---

## Verification

After each phase:
```bash
cd tests
python test_flash_mla_sparse_decoding.py correctness   # 4716 correctness cases
python test_flash_mla_sparse_decoding.py perf           # 32 performance cases
python test_flash_mla_sparse_decoding.py                # all 4748 cases
```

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

- Initial kernel: `tests/triton_mla_kernels.py` → `triton_sparse_attn_decode()`
- Test: `tests/test_flash_mla_sparse_decoding.py`
- Reference: `tests/ref.py` -> `ref_sparse_attn_decode()`
- Lib: `tests/lib.py`
