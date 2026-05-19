---
name: pytorch2flydsl-translation
description: Use when translating PyTorch GPU kernels to FlyDSL. Provides API reference, translation guides, and strategy for mapping PyTorch ops to FlyDSL equivalents.
---

# PyTorch to FlyDSL Translation Skill

This skill provides knowledge and strategy for translating PyTorch GPU kernels to FlyDSL, a domain-specific language for AMD GPU kernel programming.

## Weight Extraction Pattern (CRITICAL — do this first)

Every model with `nn.Linear` or `nn.Conv2d` requires weight extraction in `build_model()`:

1. Extract `weight.data` and `bias.data` from each PyTorch module
2. Preshuffle weight matrices: `W_ps = shuffle_weight(W.contiguous(), layout=(16, 16))`
3. Store preshuffled weights as instance attributes (e.g. `self.W_ps`)
4. Delete the original PyTorch module (`del self.linear1`)
5. In `forward()`, use FlyDSL GEMM with the preshuffled weights — never call the original module

This is the #1 most important structural pattern. Without it, the agent falls back to `F.linear` or `nn.Linear(...)` in `forward()`.

## Translation Strategy (in order of preference)

- **GEMM / Linear**: Extract weight from `nn.Linear` in `build_model()`, preshuffle with `shuffle_weight()`,
  then use `compile_preshuffle_gemm_a8()` from `kernels.preshuffle_gemm`.
  All tensor args must be `.view(-1)`. Scales: `torch.empty(0, device=dev, dtype=torch.float32)` for fp16.
- **Attention / SDPA**: ALWAYS use `build_flash_attn_func_module()` from `kernels.flash_attn_func`
  when head_dim>=64, head_dim%32==0, seq_len%128==0. NEVER decompose attention into separate
  GEMM+softmax+GEMM calls when flash attention fits — decomposed is 5-10x slower.
  NEVER use Python for-loops over batch*heads to call GEMM one at a time.
  Builder: `build_flash_attn_func_module(num_heads=H, head_dim=D, causal=True, dtype_str="f16")`.
  Launcher: `fn(Q.view(-1), K.view(-1), V.view(-1), O.view(-1), batch_size, seq_len, stream=stream)`.
  Note: num_heads is baked in at build time, NOT passed at launch time.
- **Softmax**: `build_softmax_module(M, N, dtype_str)` — call as `fn(input, output, M, stream=stream)`
- **LayerNorm**: `build_layernorm_module(M, N, dtype_str)` — call as `fn(input, gamma, beta, output, M, stream=stream)`
- **RMSNorm**: `build_rmsnorm_module(M, N, dtype_str)` — call as `fn(input, gamma, output, M, stream=stream)`
- **Element-wise ops** (relu, sigmoid, tanh, clamp, etc.): Write custom `@flyc.kernel` with layout algebra
- **Reductions** (sum, mean): Manual block reduction with wave shuffle
- **Conv2d**: Prefer im2col (`F.unfold`) + `compile_preshuffle_gemm_a8`. Fall back to `F.conv2d` ONLY if kernel shape doesn't fit GEMM (e.g. depthwise, groups>1).
- **BatchNorm2d**: Prefer custom `@flyc.kernel` computing mean/var in fp32. Fall back to `F.batch_norm` ONLY if training-mode running stats are required.
- **MaxPool2d**: `F.max_pool2d` is acceptable (complex index logic, no FlyDSL equivalent).

CRITICAL: Do NOT use any of these in `forward()`:
`torch.matmul`, `torch.mm`, `torch.bmm`, `torch.addmm`, `F.linear`, `nn.Linear(...)`,
`F.scaled_dot_product_attention`, `F.relu`, `F.softmax`, `F.layer_norm`,
`torch.sigmoid`, `torch.tanh`, `torch.exp`, `torch.sqrt`, `torch.sum`, `torch.mean`.
ALL of these have FlyDSL replacements. See `flydsl_translation_self_review.md` for the complete
banned-op-to-replacement table (19 entries with exact FlyDSL equivalents).

## MANDATORY: Pre-Submission Self-Review

**Before submitting your translation, you MUST follow the self-review procedure in
`flydsl_translation_self_review.md`.** Read every line of `forward()` and check each
`torch.*`/`F.*`/`nn.*` call against the banned ops table. Replace every banned op
with its FlyDSL equivalent. Do NOT submit until you have completed this review.

This is not optional. Submitting code with banned ops wastes translation rounds and
produces slow fallback-heavy kernels.

## Reference Documentation

The `docs/` subdirectory contains detailed API references and translation guides:

- `flydsl_translation_api_reference.md` — FlyDSL compiler API, expression types, kernel patterns
- `flydsl_translation_guide.md` — PyTorch op mapping, structural patterns, common pitfalls
- `flydsl_translation_gemm.md` — GEMM/Linear translation with preshuffle_gemm
- `flydsl_translation_attention.md` — Attention/SDPA translation with flash_attn
- `flydsl_translation_reductions.md` — Reduction ops (sum, mean, softmax, layernorm)
- `flydsl_translation_self_review.md` — **MANDATORY** pre-submission checklist: banned ops, replacements, self-review procedure
- `flydsl_translation_performance.md` — Performance anti-patterns and optimization checklist
