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
- **Conv2d**: Use im2col (`F.unfold`) + `compile_preshuffle_gemm_a8`. No PyTorch fallback.
- **BatchNorm2d**: Write custom `@flyc.kernel` computing mean/var in fp32. No PyTorch fallback.
- **MaxPool2d**: Write custom `@flyc.kernel` with index tracking. No PyTorch fallback.

**ZERO PyTorch compute ops allowed in `forward()`.** The only acceptable PyTorch calls are
structural: tensor creation, reshaping, type casting, indexing, and `F.unfold`/`F.pad` for data layout.
Everything else MUST use FlyDSL (`@flyc.kernel`, pre-built modules, or `compile_preshuffle_gemm_a8`).

## MANDATORY: Pre-Submission Self-Review

**Before submitting, use the `flydsl-translation-self-review` skill.** It contains the
full banned-op-to-replacement table and a step-by-step review procedure. Do NOT submit
until you have completed that review.

## Reference Documentation

The `docs/` subdirectory contains detailed API references and translation guides:

- `flydsl_translation_api_reference.md` — FlyDSL compiler API, expression types, kernel patterns
- `flydsl_translation_guide.md` — PyTorch op mapping, structural patterns, common pitfalls
- `flydsl_translation_gemm.md` — GEMM/Linear translation with preshuffle_gemm
- `flydsl_translation_attention.md` — Attention/SDPA translation with flash_attn
- `flydsl_translation_reductions.md` — Reduction ops (sum, mean, softmax, layernorm)
- `flydsl_translation_self_review.md` — **MANDATORY** pre-submission checklist: banned ops, replacements, self-review procedure
- `flydsl_translation_performance.md` — Performance anti-patterns and optimization checklist
