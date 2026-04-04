import os
import sys

import torch
import torch.nn as nn

# 兼容路径
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from embeddings.text_embedding import TextEmbedding
from embeddings.obs_embedding import Dinov3Embedding
from embeddings.pose_embedding import PoseEmbedding
from embeddings.time_embedding import ActionTimeEmbedding
from backbone.blocks.decoder_block import PrefixSuffixDecoderBlock


class CoreVLA(nn.Module):
    def __init__(
        self,
        d_model=512,
        num_heads=8,
        num_kv_heads=2,
        ffn_hidden=2048,
        n_layers=4,
        output_dim=512,
        action_dim=7, 
        n_action_steps=50,
    ):
        super().__init__()

        self.d_model = d_model
        self.output_dim = output_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps

        # 嵌入
        self.text_embedding = TextEmbedding(embedding_dim=d_model)
        self.img1_embedding = Dinov3Embedding(embedding_dim=d_model)
        self.img2_embedding = Dinov3Embedding(embedding_dim=d_model)
        self.pose_embedding = PoseEmbedding(embedding_dim=d_model)

        # 动作块投影：[B,50,7] → [B,50,512]
        self.action_in_proj = nn.Linear(action_dim, d_model)
        self.time_embedding = ActionTimeEmbedding(action_dim=d_model)

        # decoder
        self.decoder_layers = nn.ModuleList([
            PrefixSuffixDecoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                ffn_hidden=ffn_hidden,
                is_need_pe=True if _ == 0 else False,  # 仅第一层需要位置编码
            ) for _ in range(n_layers)
        ])

        self.final_norm_prefix = nn.LayerNorm(d_model)
        self.final_norm_suffix = nn.LayerNorm(d_model)
        self.final_linear_prefix = nn.Linear(d_model, output_dim)
        self.final_linear_suffix = nn.Linear(d_model, output_dim)
        self.action_linear = nn.Linear(output_dim, action_dim)  # 从后缀输出映射到动作空间
    def forward(
        self,
        text_inputs,
        image1,
        image2,
        pose,
        action_chunk,   # [B, 50, 7] 噪声动作块
        timestep,       # [B] 全局时间 t (0~1)
    ):
        B = action_chunk.shape[0]

        # 1. 编码观测
        text_emb = self.text_embedding(text_inputs)      # [B, L, D]
        img1_emb = self.img1_embedding(image1)          # [B, N, D]
        img2_emb = self.img2_embedding(image2)          # [B, N, D]
        pose_emb = self.pose_embedding(pose)            # [B, 1, D]

        # 2. 动作块 + 时间编码
        action_emb = self.action_in_proj(action_chunk)  # [B,50,7] → [B,50,512]
        action_time_emb = self.time_embedding(action_emb, timestep)  # 时间融合

        # 3. Prefix / Suffix
        prefix = torch.cat([text_emb, img1_emb, img2_emb], dim=1)
        suffix = torch.cat([pose_emb, action_time_emb], dim=1)

        prefix_len = prefix.size(1)
        pose_len = pose_emb.size(1)    # 1
        action_len = action_time_emb.size(1) # 50

        # 生成掩码
        mask = self._get_mask(
            prefix_len, pose_len, action_len, prefix.device
        )

        # 4. 解码器层
        for layer in self.decoder_layers:
            prefix, suffix = layer((prefix, suffix), mask=mask)

        # 输出
        prefix = self.final_norm_prefix(prefix)
        suffix = self.final_norm_suffix(suffix)
        prefix_out = self.final_linear_prefix(prefix)
        suffix_out = self.final_linear_suffix(suffix)
        merged_out = torch.cat([prefix_out, suffix_out], dim=1)
        action_out = suffix_out[:, -self.n_action_steps:, :]  # 从后缀中提取动作相关输出
        action_out = self.action_linear(action_out)  # 映射回动作空间 [B,50,512] → [B,50,7]
        return merged_out, prefix_out, suffix_out, action_out
    def _get_mask(self, prefix_len, pose_len, action_len, device):
        """
        掩码：仅动作做因果，其余全可见
        不同类别之间可以互相注意
        """
        total_len = prefix_len + pose_len + action_len
        mask = torch.ones((total_len, total_len), device=device)  # 默认全可见
        action_start = prefix_len + pose_len

        # 只给动作部分加因果掩码
        for i in range(action_start, total_len):
            mask[i, i+1:] = 0

        # 变成多头格式
        mask = mask.unsqueeze(0).unsqueeze(0)  # [1,1,seq,seq]
        return mask


if __name__ == "__main__":
    B = 2
    d_model = 512
    action_dim = 7
    n_action_steps = 50

    text_inputs = ["Pick up the block", "Open the drawer"]
    image1 = torch.randn(B, 3, 224, 224)
    image2 = torch.randn(B, 3, 224, 224)
    pose = torch.randn(B, 7)

    # 关键：噪声动作块维度
    action_chunk = torch.randn(B, n_action_steps, action_dim)  # [2,50,7]
    timestep = torch.rand(B)                                   # [B]

    model = CoreVLA(d_model=512, action_dim=7, n_action_steps=50)
    merged_out, prefix_out, suffix_out,action_out = model(
        text_inputs, image1, image2, pose, action_chunk, timestep
    )

    print("merged_out shape:", merged_out.shape)
    print("prefix_out shape:", prefix_out.shape)
    print("suffix_out shape:", suffix_out.shape)
    print("action_out shape:", action_out.shape)  # [B,50,7]