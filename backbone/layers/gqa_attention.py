import torch
import torch.nn as nn
from .position_encoder import PositionEncoder

class GQAAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8,num_kv_heads=2,is_need_pe = False,):
        super(GQAAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.is_need_pe = is_need_pe
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.head_dim = d_model // num_heads
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, self.num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, self.num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.pe = PositionEncoder(self.head_dim) if is_need_pe else None
    def get_qkv(self,query, key, value):
        B, T_q, _ = query.size()
        B, T_kv, _ = key.size()
        
        # 线性变换并分头
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)
        
        Q = Q.view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)  # [B, num_heads, T_q, head_dim]
        K = K.view(B, T_kv, self.num_kv_heads, self.head_dim).transpose(1, 2)  # [B, num_kv_heads, T_kv, head_dim]
        V = V.view(B, T_kv, self.num_kv_heads, self.head_dim).transpose(1, 2)  # [B, num_kv_heads, T_kv, head_dim]
        if self.is_need_pe:
            Q = self.pe(Q)
            K = self.pe(K)
            V = self.pe(V)
        # GQA 分组重复 KV
        num_groups = self.num_heads // self.num_kv_heads
        K = K.unsqueeze(2).repeat(1, 1, num_groups, 1, 1)  # [B, num_kv_heads, num_groups, T_kv, head_dim]
        V = V.unsqueeze(2).repeat(1, 1, num_groups, 1, 1)
        K = K.flatten(1, 2)  # [B, num_heads, T_kv, head_dim]
        V = V.flatten(1, 2)
        
        return Q, K, V
    def get_attention_output(self,querry,key,value,mask = None):
        scores = torch.matmul(querry, key.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, num_heads, T_q, T_kv]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = torch.softmax(scores, dim=-1)  # [B, num_heads, T_q, T_kv]
        attn_output = torch.matmul(attn_weights, value)  # [B, num_heads, T_q, head_dim]
        return attn_output
    
    def apply_output_projection(self, attn_output):
        B, num_heads, T_q, head_dim = attn_output.size()
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T_q, self.d_model)  # [B, T_q, d_model]
        output = self.out_proj(attn_output)  # [B, T_q, d_model]
        return output

    def split_attention_output(self, attn_output,prefix_len,suffix_len):
        B, num_heads, T_q, head_dim = attn_output.size()
        prefix_output = attn_output[:, :, :prefix_len, :]
        suffix_output = attn_output[:, :, prefix_len:prefix_len+suffix_len, :]
        return prefix_output, suffix_output
    
    def forward(self, query, key, value, mask=None):
        # 1. 计算 QKV
        Q, K, V = self.get_qkv(query, key, value)

        # 2. 计算注意力输出
        attn_output = self.get_attention_output(Q, K, V, mask=mask)

        # 3. 合并头 → 输出
        output = self.apply_output_projection(attn_output)

        return output

if __name__ == "__main__":
    d_model = 512
    num_heads = 8
    num_kv_heads = 2
    gqa_attention = GQAAttention(d_model=d_model, num_heads=num_heads, num_kv_heads=num_kv_heads)
    
    B, T_q, T_kv = 2, 5, 5
    query = torch.randn(B, T_q, d_model)
    key = torch.randn(B, T_kv, d_model)
    value = torch.randn(B, T_kv, d_model)
    
    output = gqa_attention(query, key, value)  # [B, T_q, d_model]
    print(output.shape)  # 应该输出: torch.Size([2, 5, 512])