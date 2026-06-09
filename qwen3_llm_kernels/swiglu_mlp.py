import torch
import torch.nn as nn

# Qwen3 dense building block: SwiGLU MLP (gate/up/down projections, SiLU gate),
# bias-free. This is the canonical LLaMA/Qwen feed-forward block.


class Model(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


batch_size = 2
seq_len = 512
hidden_size = 4096
intermediate_size = 12288


def get_inputs():
    return [torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16)]


def get_init_inputs():
    return [hidden_size, intermediate_size]
