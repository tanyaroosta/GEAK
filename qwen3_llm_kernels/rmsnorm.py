import torch
import torch.nn as nn

# Qwen3 dense building block: RMSNorm (pre-normalization), eps=1e-6.
# Faithful to the HuggingFace Qwen3RMSNorm (fp32 accumulation for the variance).


class Model(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


batch_size = 2
seq_len = 512
hidden_size = 4096
rms_norm_eps = 1e-6


def get_inputs():
    return [torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16)]


def get_init_inputs():
    return [hidden_size, rms_norm_eps]
