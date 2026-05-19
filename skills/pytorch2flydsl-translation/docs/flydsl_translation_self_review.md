# Pre-Submission Self-Review Checklist

Before submitting your translated kernel, scan your code for the issues below.
Every PyTorch compute call in `forward()` or helper functions is a fallback that
defeats the purpose of translation. Fix them BEFORE submitting.

## Banned Compute Ops → FlyDSL Replacements

| PyTorch op | FlyDSL replacement | How |
|---|---|---|
| `nn.Linear(...)` as callable in forward | `compile_preshuffle_gemm_a8` | Extract `.weight.data` in `build_model()`, preshuffle, delete the module. Call GEMM in forward. |
| `F.linear(input, weight)` | `compile_preshuffle_gemm_a8` | Same as above. |
| `torch.matmul(A, B)` / `A @ B` | `compile_preshuffle_gemm_a8` | Preshuffle B, call GEMM. |
| `torch.mm(A, B)` | `compile_preshuffle_gemm_a8` | Same. Only acceptable if fp32 output is required (FlyDSL GEMM has no fp32 output). |
| `torch.addmm(bias, A, B)` | `compile_preshuffle_gemm_a8` + bias add | Preshuffle B, GEMM, then add bias via `@flyc.kernel`. |
| `F.scaled_dot_product_attention` | `build_flash_attn_func_module` | Use when head_dim≥64, head_dim%32==0, seq_len%128==0. |
| Q@K^T + softmax + @V (decomposed attention) | `build_flash_attn_func_module` | ALWAYS prefer flash attention over decomposed. 5-10x faster. |
| `F.softmax(x, dim)` | `build_softmax_module(M, N, dtype_str)` | Pre-built; call as `fn(input, output, M, stream=stream)`. |
| `F.layer_norm` / `nn.LayerNorm` | `build_layernorm_module(M, N, dtype_str)` | Extract gamma/beta in `build_model()`. |
| `F.relu(x)` / `torch.relu(x)` | `@flyc.kernel` | `arith.maximumf(val, arith.constant(T.f16, 0.0))` |
| `torch.sigmoid(x)` | `@flyc.kernel` | `1 / (1 + exp(-x))` using `arith.negf`, `math.exp`, `arith.addf`, `arith.divf` |
| `torch.tanh(x)` | `@flyc.kernel` | Use `math.tanh` from FlyDSL, or implement via `exp`. |
| `torch.exp(x)` | `@flyc.kernel` | `math.exp(val)` |
| `torch.sqrt(x)` | `@flyc.kernel` | `math.sqrt(val)` |
| `torch.clamp(x, min, max)` | `@flyc.kernel` | `arith.maximumf(arith.minimumf(val, max), min)` |
| `torch.sum(x, dim)` | `@flyc.kernel` with block reduction | Manual reduction with shared memory or wave shuffle. |
| `torch.mean(x, dim)` | `@flyc.kernel` with block reduction | Sum + divide by count. |
| `x * y` (element-wise on GPU tensors) | `@flyc.kernel` | `arith.mulf(a, b)` |
| `x + y` (element-wise on GPU tensors) | `@flyc.kernel` | `arith.addf(a, b)` |

## Acceptable PyTorch Usage (NOT fallbacks)

These are structural operations, not compute. Do NOT replace them:

- **Tensor creation**: `torch.empty`, `torch.zeros`, `torch.randn`, `torch.empty_like`, `torch.ones`
- **Tensor reshaping**: `.view()`, `.reshape()`, `.transpose()`, `.permute()`, `.contiguous()`, `.expand()`, `.repeat()`
- **Type/device**: `.cuda()`, `.half()`, `.float()`, `.to(device)`, `.to(dtype)`
- **Data rearrangement**: `F.unfold` (im2col), `F.pad`
- **Indexing**: `x[...]`, `torch.index_select`, `torch.gather`
- **Context**: `torch.no_grad()`, `torch.inference_mode()`
- **Constants**: `torch.finfo`, `torch.iinfo`
- **Module init only**: `nn.Linear`, `nn.Conv2d`, `nn.BatchNorm2d` created in `__init__`/`build_model()` for weight extraction — never called in `forward()`

## Known Exceptions (keep as PyTorch)

These ops have NO FlyDSL equivalent. Using PyTorch is acceptable:

- `nn.Conv2d` / `F.conv2d` — no FlyDSL convolution kernel exists. Use im2col + GEMM if possible, otherwise keep.
- `nn.MaxPool2d` / `F.max_pool2d` — no FlyDSL pooling kernel.
- `nn.BatchNorm2d` / `F.batch_norm` — no pre-built FlyDSL BN. Write a custom `@flyc.kernel` if you can; otherwise keep.
- `torch.bmm` — no batched GEMM in FlyDSL. Acceptable when flash attention doesn't fit (non-standard attention, ReLU attention).
- `nn.Conv3d`, `nn.AvgPool2d` — no FlyDSL equivalent.

## Self-Review Procedure

Before you submit, do this:

1. **Read every line of your `forward()` method and any helper functions it calls.**
2. **For each `torch.*`, `F.*`, `nn.*` call**: check the table above.
   - If it's in the "Banned" table → rewrite it using the FlyDSL replacement.
   - If it's in the "Acceptable" list → leave it.
   - If it's in the "Known Exceptions" → leave it, but comment why.
3. **Check for `nn.Linear` used as a callable** — this is the #1 most common fallback. The module should only exist for weight initialization. Extract weights, delete the module, use preshuffle GEMM.
4. **Check for decomposed attention** — if you see Q@K^T followed by softmax followed by @V, replace the entire sequence with `build_flash_attn_func_module`.
5. **Check for Python for-loops over batch dimensions** — these are extremely slow. Restructure as a single batched call.
