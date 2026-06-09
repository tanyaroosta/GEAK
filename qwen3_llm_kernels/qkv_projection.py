import torch
import torch.nn as nn

# Qwen3 dense building block: fused QKV projection (single bias-free GEMM).
# Projects hidden states to packed [Q | K | V] with GQA head counts
# (num_heads query heads, num_kv_heads key/value heads).


class Model(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim):
        super().__init__()
        out_features = (num_heads + 2 * num_kv_heads) * head_dim
        self.qkv_proj = nn.Linear(hidden_size, out_features, bias=False)

    def forward(self, x):
        return self.qkv_proj(x)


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
