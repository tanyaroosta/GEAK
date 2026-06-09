import torch
import torch.nn as nn

# Qwen3 dense building block: QK-Norm -- RMSNorm applied over the per-head
# head_dim of the query (and key) tensors, introduced in Qwen3 for stable
# training. Here we normalize a (B, n_head, T, head_dim) tensor over head_dim.


class Model(nn.Module):
    def __init__(self, head_dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.variance_epsilon = eps

    def forward(self, q):
        input_dtype = q.dtype
        q = q.to(torch.float32)
        variance = q.pow(2).mean(-1, keepdim=True)
        q = q * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * q.to(input_dtype)


batch_size = 2
seq_len = 512
num_heads = 32
head_dim = 128
rms_norm_eps = 1e-6


def get_inputs():
    return [torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=torch.bfloat16)]


def get_init_inputs():
    return [head_dim, rms_norm_eps]
