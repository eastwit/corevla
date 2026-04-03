import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

# 兼容路径
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from corevla import CoreVLA


class FlowMatching(nn.Module):
    def __init__(
        self,
        d_model=512,
        action_dim=7,
        n_action_steps=50,
        num_inference_steps=10,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.num_inference_steps = num_inference_steps

        # 你的主干模型
        self.model = CoreVLA(
            d_model=d_model,
            action_dim=action_dim,
            n_action_steps=n_action_steps
        )

    def sample_timestep(self, batch_size, device):
        """采样 0~1 的连续时间步"""
        return torch.rand(batch_size, device=device)

    def forward(self, text_inputs, image1, image2, pose, actions):
        """
        训练前向（直接返回 loss)
        actions: [B, n_action_steps, action_dim]
        """
        B = actions.shape[0]
        device = actions.device

        # 1. 随机噪声
        noise = torch.randn_like(actions)

        # 2. 时间 t
        t = self.sample_timestep(B, device)  # [B]

        # 3. 构造加噪动作块
        t_ = t.unsqueeze(1).unsqueeze(2)  # [B,1,1]
        x_t = t_ * noise + (1 - t_) * actions

        # 4. 模型预测速度场
        _,_,_,action_pred = self.model(
            text_inputs,
            image1,
            image2,
            pose,
            action_chunk=x_t,
            timestep=t
        )

        # 5. Flow Matching 目标
        target = noise - actions

        # 6. 回归损失
        loss = F.mse_loss(action_pred, target)
        return loss

    @torch.no_grad()
    def sample(self, text_inputs, image1, image2, pose):
        """
        从噪声采样生成动作块
        返回：action [B, n_action_steps, action_dim]
        """
        B = image1.shape[0]
        device = image1.device
        dt = 1.0 / self.num_inference_steps

        # 初始噪声
        x = torch.randn(B, self.n_action_steps, self.action_dim, device=device)

        # 欧拉积分
        for i in range(self.num_inference_steps):
            t = 1.0 - i / self.num_inference_steps
            t_tensor = torch.full((B,), t, device=device)

            _,_,_,v = self.model(
                text_inputs,
                image1,
                image2,
                pose,
                action_chunk=x,
                timestep=t_tensor
            )
            x = x - dt * v

        return x
    
# ------------------------------
#           测试函数
# ------------------------------
if __name__ == "__main__":
    # 配置
    B = 2
    d_model = 512
    action_dim = 7
    n_action_steps = 50

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 模型
    model = FlowMatching(
        d_model=d_model,
        action_dim=action_dim,
        n_action_steps=n_action_steps,
        num_inference_steps=10
    ).to(device)

    # 构造模拟输入
    text_inputs = [
        "put the apple into the basket",
        "open the drawer and take out a spoon"
    ]
    image1 = torch.randn(B, 3, 224, 224).to(device)
    image2 = torch.randn(B, 3, 224, 224).to(device)
    pose = torch.randn(B, 7).to(device)
    actions = torch.randn(B, n_action_steps, action_dim).to(device)

    # ---------------
    # 1. 测试训练前向
    # ---------------
    loss = model(text_inputs, image1, image2, pose, actions)
    print(f"✅ 训练前向测试成功 | loss = {loss.item():.6f}")

    # ---------------
    # 2. 测试采样
    # ---------------
    pred_actions = model.sample(text_inputs, image1, image2, pose)
    print(f"✅ 采样测试成功 | 输出动作形状: {pred_actions.shape}")
    print(f"   应该输出: [{B}, {n_action_steps}, {action_dim}]")