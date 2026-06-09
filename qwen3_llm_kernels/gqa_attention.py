import torch
import torch.nn as nn
import torch.nn.functional as F

# Qwen3 dense building block: Grouped-Query Attention (GQA) core.
# Projections (q/k/v/o, bias-free), KV-head repeat, scaled dot-product with a
# causal mask and softmax. RoPE and QK-norm are intentionally excluded here so
# this kernel isolates the attention/batched-matmul (torch.matmul over 4D)
# pattern that is the key fallback target.


def repeat_kv(x, n_rep):
    batch, num_kv_heads, seq_len, head_dim = x.shape
    if n_rep == 1:
        return x
    x = x[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return x.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class Model(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.n_rep = num_heads // num_kv_heads
        self.scaling = head_dim ** -0.5
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def forward(self, x):
        B, T, _ = x.size()
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        att = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        mask = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device, dtype=att.dtype),
            diagonal=1,
        )
        att = att + mask
        att = F.softmax(att, dim=-1)

        y = torch.matmul(att, v)
        y = y.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(y)


batch_size = 2
seq_len = 512
hidden_size = 4096
num_heads = 32
num_kv_heads = 8
head_dim = 128


def get_inputs():
    return [torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16)]


def get_init_inputs():
    return [hidden_size, num_heads, num_kv_heads, head_dim]
