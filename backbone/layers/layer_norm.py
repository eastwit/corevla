import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, d_model=512, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.d_model = d_model
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        normalized = (x - mean) / (std + self.eps)
        return self.gamma * normalized + self.beta
    
if __name__ == "__main__":
    d_model = 512
    layer_norm = LayerNorm(d_model=d_model)
    dummy_input = torch.randn(2, 5, d_model)  # [B, D]
    output = layer_norm(dummy_input)  # [B, D]
    print(output.shape)  # 应该输出: torch.Size([2, 5, 512])