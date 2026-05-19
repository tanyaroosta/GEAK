# Pre-Submission Performance Checklist

Before submitting your translated kernel, verify these performance patterns.
A correct but slow translation defeats the purpose — the goal is to match or
exceed PyTorch performance using FlyDSL's hardware-level control.

## Critical Performance Anti-Patterns

### 1. Python for-loops over batch dimensions

**BAD** — O(batch) kernel launches, extremely slow:
```python
for b in range(batch_size):
    for h in range(num_heads):
        out[b, h] = gemm(Q[b, h], K[b, h])
```

**FIX**: Reshape to 2D and call a single GEMM, or use `build_flash_attn_func_module` for attention.

### 2. Decomposed attention instead of flash attention

**BAD** — 3 separate kernel launches + intermediate materialization:
```python
scores = gemm(Q, K.T)          # launch 1
weights = softmax(scores)       # launch 2
output = gemm(weights, V)       # launch 3
```

**FIX**: Use `build_flash_attn_func_module` when head_dim≥64, head_dim%32==0, seq_len%128==0.
Flash attention is 5-10x faster — it fuses all three operations and avoids materializing the attention matrix.

### 3. Custom `@flyc.kernel` for ops with pre-built equivalents

**BAD**: Writing a manual softmax, layernorm, or rmsnorm kernel.

**FIX**: Use the pre-built kernels — they are heavily optimized with tuned tile sizes and memory access patterns:
- `build_softmax_module(M, N, dtype_str)`
- `build_layernorm_module(M, N, dtype_str)`
- `build_rmsnorm_module(M, N, dtype_str)`

Custom `@flyc.kernel` is only for element-wise ops (relu, sigmoid, tanh, clamp, gelu, swish, etc.) and simple reductions.

### 4. Weight preshuffling in `forward()` instead of `build_model()`

**BAD** — reshuffles every forward call:
```python
def forward(self, x):
    B_shuffled = shuffle_weight(self.weight, layout=(16, 16))
    return gemm(x, B_shuffled)
```

**FIX**: Preshuffle once in `build_model()` and store the result:
```python
def build_model():
    model = OriginalModel(*get_init_inputs())
    W = model.linear.weight.data.cuda().half()
    model.W_shuffled = shuffle_weight(W.contiguous(), layout=(16, 16))
    return model
```

### 5. Redundant memory passes for element-wise ops

**BAD** — 3 separate kernels, 3 global memory round-trips:
```python
x = relu_kernel(x)       # read + write
x = multiply_kernel(x, scale)  # read + write
x = add_kernel(x, bias)  # read + write
```

**FIX**: Fuse into a single `@flyc.kernel`:
```python
@flyc.kernel
def fused_relu_scale_bias(input_ptr, output_ptr, scale, bias, N):
    # One read, one write for all three ops
    val = vector.load(...)
    val = arith.maximumf(val, arith.constant(T.f16, 0.0))
    val = arith.mulf(val, scale_val)
    val = arith.addf(val, bias_val)
    vector.store(val, ...)
```

### 6. Small thread block sizes

**BAD**: `BLOCK_DIM = 64` — underutilizes the GPU wavefronts.

**FIX**: Use `BLOCK_DIM = 256` (4 wavefronts) as default. For memory-bound kernels, `BLOCK_DIM = 512` or `1024` can help hide latency. MI300X has 64 threads per wavefront.

### 7. Unnecessary dtype conversions in the hot path

**BAD** — converting on every forward call:
```python
def forward(self, x):
    x = x.half()
    # ... compute ...
    return output.float()
```

**FIX**: Keep the pipeline in fp16 throughout. The harness handles dtype conversion at the boundary. Only convert dtypes when required by a specific operation (e.g. fp32 accumulation in BatchNorm).

## Performance Self-Review Procedure

Before submitting, check:

1. **No Python for-loops** over batch, sequence, or channel dimensions.
2. **Flash attention used** wherever applicable (standard softmax attention pattern).
3. **Pre-built kernels used** for softmax, layernorm, rmsnorm — not custom implementations.
4. **All preshuffling in `build_model()`** — never in `forward()`.
5. **Element-wise ops fused** into single kernels where possible.
6. **Thread blocks ≥ 256** for all custom kernels.
7. **No unnecessary dtype conversions** in the forward path.
