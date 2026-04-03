import torch
import torch.nn as nn
import torch.nn.functional as F


def create_sinusoidal_pos_embedding(
    timesteps,
    dim,
    min_period=4e-3,
    max_period=4.0,
    device=None,
):
    """Diffusion / Flow Matching 标准时间编码"""
    if device is None and isinstance(timesteps, torch.Tensor):
        device = timesteps.device

    if not torch.is_tensor(timesteps):
        timesteps = torch.tensor([timesteps], dtype=torch.float32, device=device)
    else:
        timesteps = timesteps.float().to(device)

    if timesteps.dim() == 0:
        timesteps = timesteps.unsqueeze(0)

    half = dim // 2
    assert dim % 2 == 0, "Embedding dimension must be even"

    freq = torch.exp(
        -torch.linspace(
            torch.log(torch.tensor(max_period, device=device)),
            torch.log(torch.tensor(min_period, device=device)),
            half,
            device=device,
        )
    )

    args = timesteps[:, None] * freq[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return emb


class ActionTimeEmbedding(nn.Module):
    def __init__(
        self,
        action_dim,
        proj_width=128,
        hidden_dim=256,
        min_period=4e-3,
        max_period=4.0,
    ):
        super().__init__()
        self.proj_width = proj_width
        self.min_period = min_period
        self.max_period = max_period

        self.action_time_mlp_in = nn.Linear(action_dim + proj_width, hidden_dim)
        self.action_time_mlp_out = nn.Linear(hidden_dim, action_dim)

    def forward(self, action_emb, timestep):
        """
        支持输入：
         - 单个动作：[B, action_dim]
         - 动作块序列：[B, seq_len, action_dim]
        """
        # 自动判断是否为动作序列
        is_seq = action_emb.dim() == 3

        # 1. 生成时间编码
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.proj_width, self.min_period, self.max_period, device=action_emb.device
        )

        # 2. 如果是动作块，扩展时间编码维度 [B, D] → [B, 1, D] → [B, seq_len, D]
        if is_seq:
            B, seq_len, _ = action_emb.shape
            time_emb = time_emb.unsqueeze(1).expand(B, seq_len, self.proj_width)

        # 3. 拼接并MLP
        action_time = torch.cat([action_emb, time_emb], dim=-1)
        action_time = self.action_time_mlp_in(action_time)
        action_time = F.silu(action_time)
        action_time = self.action_time_mlp_out(action_time)

        return action_time


if __name__ == "__main__":
    B = 2
    action_dim = 64
    seq_len = 10
    module = ActionTimeEmbedding(action_dim=action_dim)

    # 测试1：单个动作
    action_single = torch.randn(B, action_dim)
    timestep = torch.rand(B)
    out1 = module(action_single, timestep)
    print("单个动作输出 shape:", out1.shape)  # [2,64]

    # 测试2：动作块
    action_chunk = torch.randn(B, seq_len, action_dim)
    out2 = module(action_chunk, timestep)
    print("动作块输出 shape:", out2.shape)    # [2,10,64]

    assert out2.shape == (B, seq_len, action_dim)
    print("✅ 动作块时间嵌入测试通过！")