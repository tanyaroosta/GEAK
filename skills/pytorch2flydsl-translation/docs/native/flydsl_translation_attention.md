---
layer: "flydsl"
category: "translation"
tags: ["flydsl", "translation", "attention", "transformer", "flash-attention"]
last_updated: 2026-04-23
---

# FlyDSL Translation: Attention Patterns

## FlyDSL Has Flash Attention

FlyDSL provides a high-performance Flash Attention kernel in `kernels/flash_attn_func.py`.
This is an MFMA32-based implementation with online softmax, LDS prefetch, and XOR swizzle.
**Always use it instead of PyTorch `F.scaled_dot_product_attention`.**

### Strategy 1: Pre-built Flash Attention (Preferred)

```python
from kernels.flash_attn_func import build_flash_attn_func_module

def build_model(num_heads, head_dim, seq_len):
    flash_fn = build_flash_attn_func_module(
        num_heads=num_heads,
        head_dim=head_dim,
        causal=True,           # set False for non-causal
        dtype_str="f16",       # or "bf16"
    )
    return {"flash_fn": flash_fn, "num_heads": num_heads, "head_dim": head_dim}

def forward(state, q, k, v):
    # q, k, v: (batch, seq_len, num_heads, head_dim) — BSHD layout
    B, S, H, D = q.shape
    output = torch.empty_like(q)
    state["flash_fn"](
        q.contiguous().view(-1),
        k.contiguous().view(-1),
        v.contiguous().view(-1),
        output.view(-1),
        B, S,
        stream=torch.cuda.current_stream(),
    )
    return output
```

**Builder signature:**
```python
build_flash_attn_func_module(
    num_heads: int,       # number of attention heads
    head_dim: int,        # dimension per head (>= 64, % 32 == 0)
    causal: bool = True,  # causal masking
    dtype_str: str = "f16",  # "f16" or "bf16"
    waves_per_eu: int = 2,
)
```

**Launcher signature** (returned function):
```python
launcher(Q_flat, K_flat, V_flat, O_flat, batch_size, seq_len, stream=None)
```

Note: `num_heads` is baked in at build time. The launcher only takes `batch_size`
and `seq_len` as runtime parameters (not `num_heads`).

**Constraints:**
- `head_dim % 32 == 0` and `head_dim >= 64`
- `seq_len % 128 == 0`
- Q/K/V/O must be contiguous 1D (BSHD flattened layout)
- Supports f16 and bf16
- Auto-selects BLOCK_M (128 or 256) based on num_heads

### CRITICAL: Never Decompose When Flash Attention Fits

If head_dim >= 64, head_dim % 32 == 0, and seq_len % 128 == 0:
**YOU MUST use `build_flash_attn_func_module()`**. Do NOT decompose into
separate GEMM + softmax + GEMM calls. Decomposed attention with Python
for-loops over batch*heads is 5-10x slower than flash attention.

**Anti-pattern (DO NOT DO THIS):**
```python
for i in range(batch_size * num_heads):
    gemm_fn(scores[i], Q[i], K[i], ...)
softmax_fn(scores, attn_weights, ...)
for i in range(batch_size * num_heads):
    gemm_fn(output[i], attn_weights[i], V[i], ...)
```

### Strategy 2: Decomposed Attention with Pre-built Kernels

ONLY when flash attention constraints are NOT met (head_dim < 64, head_dim
not divisible by 32, or seq_len not divisible by 128), decompose into
pre-built components:

```python
from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8
from kernels.softmax_kernel import build_softmax_module
from tests.utils import shuffle_weight

def build_model(num_heads, head_dim, seq_len):
    # QK^T GEMM and V-projection GEMM compiled here
    # Softmax built here
    return {"qk_gemm": ..., "v_gemm": ..., "softmax": ...}

def forward(state, q, k, v):
    # QK^T via preshuffle GEMM (after preshuffling K)
    scores = ...

    # Softmax via FlyDSL
    scores_2d = scores.reshape(-1, N)
    attn_weights = torch.empty_like(scores_2d)
    state["softmax"](scores_2d, attn_weights, scores_2d.shape[0],
                     stream=torch.cuda.current_stream())

    # V projection via preshuffle GEMM
    return ...
```

### Strategy 3: Pad to Flash Attention Constraints

When head_dim or seq_len don't meet flash attention constraints, **pad** to
the next valid size, run flash attention, and slice back. NEVER fall back to
`F.scaled_dot_product_attention`.

```python
import torch.nn.functional as F

def build_model(num_heads, head_dim, seq_len):
    padded_dim = max(64, ((head_dim + 31) // 32) * 32)
    padded_seq = ((seq_len + 127) // 128) * 128
    flash_fn = build_flash_attn_func_module(
        num_heads=num_heads, head_dim=padded_dim,
        causal=True, dtype_str="f16")
    return {"flash_fn": flash_fn, "padded_dim": padded_dim,
            "padded_seq": padded_seq, "head_dim": head_dim}

def forward(state, q, k, v):
    B, S, H, D = q.shape
    padded_dim = state["padded_dim"]
    padded_seq = state["padded_seq"]
    # Pad head_dim if needed
    if D < padded_dim:
        q = F.pad(q, (0, padded_dim - D))
        k = F.pad(k, (0, padded_dim - D))
        v = F.pad(v, (0, padded_dim - D))
    # Pad seq_len if needed
    if S < padded_seq:
        q = F.pad(q, (0, 0, 0, 0, 0, padded_seq - S))
        k = F.pad(k, (0, 0, 0, 0, 0, padded_seq - S))
        v = F.pad(v, (0, 0, 0, 0, 0, padded_seq - S))
    output = torch.empty_like(q)
    state["flash_fn"](
        q.contiguous().view(-1), k.contiguous().view(-1),
        v.contiguous().view(-1), output.view(-1),
        B, padded_seq, stream=torch.cuda.current_stream())
    return output[:, :S, :, :D]  # slice back to original dimensions
```

Do NOT fall back to `F.scaled_dot_product_attention` — always use FlyDSL.

## Causal Masking

The FlyDSL flash attention kernel supports causal masking natively via `causal=True`
in the builder. For decomposed attention, apply the mask before softmax:

```python
mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
scores = scores.masked_fill(mask, float('-inf'))
```

## Full Multi-Head Attention Block Translation

For a full multi-head attention block (e.g., minGPT), replace `nn.Linear`
projections with preshuffle GEMM:

```python
import torch
import flydsl.compiler as flyc
from kernels.flash_attn_func import build_flash_attn_func_module
from kernels.preshuffle_gemm import compile_preshuffle_gemm_a8
from tests.utils import shuffle_weight

def build_model(n_embd, n_head, block_size):
    head_dim = n_embd // n_head

    # QKV projection weight (3 * n_embd, n_embd)
    w_qkv = torch.randn(3 * n_embd, n_embd, dtype=torch.float16, device="cuda")
    b_qkv = torch.randn(3 * n_embd, dtype=torch.float16, device="cuda")
    w_qkv_shuffled = shuffle_weight(w_qkv.contiguous(), layout=(16, 16))
    qkv_gemm = compile_preshuffle_gemm_a8(
        M=0, N=3 * n_embd, K=n_embd,
        tile_m=64, tile_n=128, tile_k=128,
        in_dtype="fp16", out_dtype="fp16", lds_stage=2)

    # Output projection weight (n_embd, n_embd)
    w_proj = torch.randn(n_embd, n_embd, dtype=torch.float16, device="cuda")
    b_proj = torch.randn(n_embd, dtype=torch.float16, device="cuda")
    w_proj_shuffled = shuffle_weight(w_proj.contiguous(), layout=(16, 16))
    proj_gemm = compile_preshuffle_gemm_a8(
        M=0, N=n_embd, K=n_embd,
        tile_m=64, tile_n=128, tile_k=128,
        in_dtype="fp16", out_dtype="fp16", lds_stage=2)

    flash_fn = build_flash_attn_func_module(
        num_heads=n_head, head_dim=head_dim,
        causal=True, dtype_str="f16")

    return {
        "qkv_gemm": qkv_gemm, "w_qkv_shuffled": w_qkv_shuffled, "b_qkv": b_qkv,
        "proj_gemm": proj_gemm, "w_proj_shuffled": w_proj_shuffled, "b_proj": b_proj,
        "flash_fn": flash_fn,
        "n_head": n_head, "n_embd": n_embd, "head_dim": head_dim,
    }

def forward(state, x):
    B, T, C = x.shape
    x_2d = x.reshape(B * T, C).half().contiguous()
    scale = torch.empty(0, device=x.device, dtype=torch.float32)

    # QKV projection
    qkv = torch.empty(B * T, 3 * C, dtype=torch.float16, device=x.device)
    state["qkv_gemm"](
        qkv.view(-1), x_2d.view(-1), state["w_qkv_shuffled"].view(-1),
        scale, scale, state["b_qkv"], B * T, 3 * C, torch.cuda.current_stream())

    q, k, v = qkv.reshape(B, T, 3, state["n_head"], state["head_dim"]).unbind(dim=2)

    # Flash attention (BSHD layout)
    y = torch.empty_like(q)
    state["flash_fn"](
        q.contiguous().view(-1), k.contiguous().view(-1),
        v.contiguous().view(-1), y.view(-1),
        B, T, stream=torch.cuda.current_stream())

    # Output projection
    y_2d = y.reshape(B * T, C).contiguous()
    out = torch.empty(B * T, C, dtype=torch.float16, device=x.device)
    state["proj_gemm"](
        out.view(-1), y_2d.view(-1), state["w_proj_shuffled"].view(-1),
        scale, scale, state["b_proj"], B * T, C, torch.cuda.current_stream())

    return out.reshape(B, T, C)
```

## Attention Matmul: Preshuffle GEMM vs Flash Attention vs torch.bmm

Preshuffle GEMM is **weight-stationary**: one operand must be a fixed weight
pre-shuffled once at init. It is **not suitable** for Q@K^T or att@V where
both operands are dynamic activations.

| Matmul | Operands | Use |
|--------|----------|-----|
| QKV projection (x @ W_qkv) | x=activation, W=fixed | `compile_preshuffle_gemm_a8` |
| Output projection | activation, W=fixed | `compile_preshuffle_gemm_a8` |
| Q @ K^T (attention scores) | both dynamic | `build_flash_attn_func_module` |
| att @ V | both dynamic | `build_flash_attn_func_module` |
| Activation @ activation (no flash fit) | both dynamic | `torch.bmm` as fallback |

`torch.bmm` is acceptable for activation-activation matmuls when flash attention
doesn't apply (non-softmax attention, fp32 batched matmul with both sides dynamic).

**DO NOT preshuffle activations** -- it is a heavyweight init-time operation.

## Decision Summary

```
Matmul type?
├── Linear projection (x @ W where W is fixed weight)
│   └── compile_preshuffle_gemm_a8 + raw tensors [NO nn.Linear]
├── Attention scores (Q @ K^T → softmax → @ V)
│   ├── Standard SDPA → build_flash_attn_func_module()
│   ├── Non-standard dims → Pad, run flash, slice back
│   └── Non-softmax attention → torch.bmm acceptable
├── Activation @ activation (both dynamic)
│   └── torch.bmm as fallback
└── Causal masking → flash attention causal=True
```
