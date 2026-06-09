import torch
import torch.nn as nn

# Qwen3 dense building block: Rotary Positional Embedding (RoPE) application.
# Given a query tensor (B, n_head, T, head_dim) and precomputed cos/sin
# (B, T, head_dim), apply the rotate-half RoPE transform.


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, cos, sin):
        cos = cos.unsqueeze(1)  # (B, 1, T, head_dim)
        sin = sin.unsqueeze(1)
        q_embed = (q * cos) + (rotate_half(q) * sin)
        return q_embed


batch_size = 2
seq_len = 512
num_heads = 32
head_dim = 128


def get_inputs():
    return [
        torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=torch.bfloat16),
        torch.randn(batch_size, seq_len, head_dim, dtype=torch.bfloat16),
        torch.randn(batch_size, seq_len, head_dim, dtype=torch.bfloat16),
    ]


def get_init_inputs():
    return []
