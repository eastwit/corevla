import torch
import torch.nn as nn

class MLPLayer(nn.Module):
    def __init__(self, input_dim = 512, hidden_dim = 2048):
        super(MLPLayer, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.gate_proj = nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        self.up_proj = nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        self.down_proj = nn.Linear(self.hidden_dim, self.input_dim, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        down = self.down_proj(gate * up)
        return down
if __name__ == "__main__":
    input_dim = 512
    hidden_dim = 2048
    mlp_layer = MLPLayer(input_dim, hidden_dim)
    dummy_input = torch.randn(2, 5, input_dim)  # [B, D]
    output = mlp_layer(dummy_input)  # [B, D]
    print(output.shape)  # 应该输出: torch.Size([2, 5, 512])