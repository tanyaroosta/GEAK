---
name: flydsl-translation-self-review
description: MANDATORY pre-submission review for PyTorch→FlyDSL translations. Use BEFORE submitting any translated kernel. Scans forward() for banned PyTorch ops and provides exact FlyDSL replacements.
---

# FlyDSL Translation Self-Review

**You MUST use this skill before submitting any PyTorch→FlyDSL translation.**
Do NOT submit until every banned op below is replaced or justified.

## Banned Compute Ops → FlyDSL Replacements

| PyTorch op | FlyDSL replacement | How |
|---|---|---|
| `nn.Linear(...)` as callable in forward | `compile_preshuffle_gemm_a8` | Extract `.weight.data` in `build_model()`, preshuffle, delete the module. Call GEMM in forward. |
| `F.linear(input, weight)` | `compile_preshuffle_gemm_a8` | Same as above. |
| `torch.matmul(A, B)` / `A @ B` (weight) | `compile_preshuffle_gemm_a8` | Preshuffle B, call GEMM. |
| `torch.mm(A, B)` | `compile_preshuffle_gemm_a8` | Same. |
| `torch.addmm(bias, A, B)` | `compile_preshuffle_gemm_a8` + bias add | Preshuffle B, GEMM, then add bias via `@flyc.kernel`. |
| `F.scaled_dot_product_attention` | `build_flash_attn_func_module` | Use when head_dim ≤ 256, head_dim ≥ 64, head_dim%32==0, seq_len%128==0. |
| Q@K^T + softmax + @V (decomposed attention) | `build_flash_attn_func_module` | ALWAYS prefer flash attention over decomposed when it fits. |
| `F.softmax(x, dim)` | `build_softmax_module(M, N, dtype_str)` | Pre-built; call as `fn(input, output, M, stream=stream)`. |
| `F.layer_norm` / `nn.LayerNorm` | `build_layernorm_module(M, N, dtype_str)` | Extract gamma/beta in `build_model()`. |
| `F.relu(x)` / `torch.relu(x)` / `torch.clamp(x, min=0)` | `@flyc.kernel` | `arith.maximumf(val, zero)` |
| `torch.sigmoid(x)` | `@flyc.kernel` | `1 / (1 + exp(-x))` |
| `torch.tanh(x)` | `@flyc.kernel` | `math.tanh(val)` |
| `torch.exp(x)` | `@flyc.kernel` | `math.exp(val)` |
| `torch.sum(x, dim)` | `@flyc.kernel` with block reduction | Manual reduction with wave shuffle. |
| `torch.mean(x, dim)` | `@flyc.kernel` with block reduction | Sum + divide by count. |
| `x * y`, `x + y` (element-wise on GPU tensors) | `@flyc.kernel` | `arith.mulf`, `arith.addf` |
| `F.conv2d` | im2col (`F.unfold`) + `compile_preshuffle_gemm_a8` | `F.unfold` is acceptable as data layout. |
| `F.max_pool2d` | `@flyc.kernel` | Custom kernel with sliding window max. |
| `F.batch_norm` | `@flyc.kernel` | Custom kernel computing mean/var in fp32. |

## Acceptable PyTorch Usage (NOT fallbacks)

These are structural operations, not compute. Do NOT replace them:

- **Tensor creation**: `torch.empty`, `torch.zeros`, `torch.randn`, `torch.empty_like`, `torch.ones`
- **Tensor reshaping**: `.view()`, `.reshape()`, `.transpose()`, `.permute()`, `.contiguous()`, `.expand()`, `.repeat()`
- **Type/device**: `.cuda()`, `.half()`, `.float()`, `.to(device)`, `.to(dtype)`
- **Data rearrangement**: `F.unfold` (im2col), `F.pad`
- **Indexing**: `x[...]`, `torch.index_select`, `torch.gather`, `.masked_fill`
- **Context**: `torch.no_grad()`, `torch.inference_mode()`
- **Module init only**: `nn.Linear`, `nn.Conv2d`, `nn.BatchNorm2d` created in `__init__`/`build_model()` for weight extraction — never called in `forward()`

## Accepted Exception: torch.bmm for activation×activation

`torch.bmm` is acceptable **only when both operands are dynamic activations** (not weights) AND flash attention cannot be used (head_dim > 256, or divisibility constraints unmet).

FlyDSL has no batched GEMM primitive. `torch.bmm` dispatches a single `rocblas_gemm_strided_batched_ex` call — this is efficient and correct.

**NOT acceptable**: using `torch.bmm` when one operand is a weight (use preshuffle GEMM), or when flash attention fits (use `build_flash_attn_func_module`).

**NEVER acceptable**: Python for-loops calling GEMM per batch/head element. This is 10-50x slower than `torch.bmm`.

## Self-Review Procedure (DO THIS NOW)

1. **Read every line of your `forward()` method and any helper functions it calls.**
2. **For each `torch.*`, `F.*`, `nn.*` call**: check the table above.
   - If it's in the "Banned" table → **STOP and rewrite it** using the FlyDSL replacement.
   - If it's in the "Acceptable" list → leave it.
   - If it's `torch.bmm` → check if flash attention could replace it. If not, it's acceptable for activation×activation.
3. **Check for `nn.Linear` used as a callable** — this is the #1 most common fallback.
4. **Check for decomposed attention** — if you see Q@K^T followed by softmax followed by @V, replace with `build_flash_attn_func_module` if flash attention fits.
5. **Check for Python for-loops over batch dimensions** — restructure as batched operations.
6. **Only submit after completing all 5 checks above.**
