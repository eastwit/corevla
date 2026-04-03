import torch
import torch.nn as nn

class PoseEmbedding(nn.Module):
    def __init__(self, embedding_dim=512, num_inputs=7):
        """
        机械臂状态嵌入：末端位姿 + 夹爪
        num_inputs:
            默认 7 = x,y,z + rx,ry,rz + gripper
        """
        super().__init__()
        self.pose_proj = nn.Sequential(
            nn.Linear(num_inputs, embedding_dim * 2),
            nn.SiLU(),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )

    def forward(self, pose):
        """
        输入：
            pose: [B, 7]  →  (x,y,z,rx,ry,rz, gripper)
        输出：
            pose_embeds: [B, 1, embedding_dim]  → 可以直接拼进 LLM
        """
        # 投影到 LLM 维度
        feat = self.pose_proj(pose)  # [B, embedding_dim]
        
        # 增加序列维度，变成 [B, 1, D]，和图像、文本对齐
        pose_embeds = feat.unsqueeze(1)
        return pose_embeds

if __name__ == "__main__":
    embedding_dim = 512
    pose_embedding = PoseEmbedding(embedding_dim=embedding_dim)
    dummy_pose = torch.randn(2, 7)  # [B, 7]
    pose_embeds = pose_embedding(dummy_pose)  # [B, 1, embedding_dim]
    print(pose_embeds.shape)  # 应该输出: torch.Size([2, 1, 512])