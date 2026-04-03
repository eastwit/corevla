import torch
import torch.nn as nn
from ..layers.gqa_attention import GQAAttention
from ..layers.layer_norm import LayerNorm
from ..layers.mlp import MLPLayer

class PrefixSuffixDecoderBlock(nn.Module):
    def __init__(
        self,
        d_model=512,
        num_heads=8,
        num_kv_heads=2,
        ffn_hidden=2048,
        is_need_pe = False,
        mask=None
    ):
        super().__init__()
        self.d_model = d_model
        self.mask = mask
        self.ln1_prefix = nn.LayerNorm(d_model)
        self.ln2_prefix = nn.LayerNorm(d_model)
        self.ffn_prefix = MLPLayer(d_model, ffn_hidden)

        self.ln1_suffix = nn.LayerNorm(d_model)
        self.ln2_suffix = nn.LayerNorm(d_model)
        self.ffn_suffix = MLPLayer(d_model, ffn_hidden)

        self.ll_prefix = nn.Linear(d_model, d_model)
        self.ll_suffix = nn.Linear(d_model, d_model)
        self.attn = GQAAttention(d_model=d_model, num_heads=num_heads, num_kv_heads=num_kv_heads,is_need_pe=is_need_pe)
    def forward(self, x):
        """ 输入 x: [[B, prefix_len, d_model], 
        [B, suffix_len, d_model]] """
        prefix, suffix = x
        prefix = self.ln1_prefix(prefix)
        suffix = self.ln1_suffix(suffix)
        # 前缀部分
        prefix_Q,prefix_K,prefix_V = self.attn.get_qkv(prefix, prefix, prefix)  # 自注意力

        # 后缀部分
        suffix_Q,suffix_K,suffix_V = self.attn.get_qkv(suffix, suffix, suffix)  # 自注意力

        # 拼接
        Q = torch.cat([prefix_Q, suffix_Q], dim=2)
        K = torch.cat([prefix_K, suffix_K], dim=2)
        V = torch.cat([prefix_V, suffix_V], dim=2)

        # 注意力
        attn_output = self.attn.get_attention_output(Q, K, V, mask=self.mask)
        prefix_attn, suffix_attn = self.attn.split_attention_output(attn_output, prefix.size(1), suffix.size(1))
        prefix_attn = prefix_attn.transpose(1, 2).flatten(2)
        suffix_attn = suffix_attn.transpose(1, 2).flatten(2)
        # linear + residual
        prefix = self.ll_prefix(prefix + prefix_attn)
        suffix = self.ll_suffix(suffix + suffix_attn)


        # FFN + residual
        prefix2 = self.ln2_prefix(prefix)  # 残差连接 + LayerNorm
        suffix2 = self.ln2_suffix(suffix)
        prefix = prefix + self.ffn_prefix(prefix2)
        suffix = suffix + self.ffn_suffix(suffix2)

        return prefix, suffix

if __name__ == "__main__":
    B, prefix_len, suffix_len, d_model = 2, 5, 7, 512
    x_prefix = torch.randn(B, prefix_len, d_model)
    x_suffix = torch.randn(B, suffix_len, d_model)
    decoder_layer = PrefixSuffixDecoderBlock(is_need_pe=True,d_model=d_model, num_heads=8, num_kv_heads=2, ffn_hidden=2048)
    out_prefix, out_suffix = decoder_layer((x_prefix, x_suffix))
    print(out_prefix.shape)  # [B, prefix_len, d_model]
    print(out_suffix.shape)  # [B, suffix_len, d_model]

