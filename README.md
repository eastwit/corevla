# CoreVLA

## 1. 项目简介

- 核心模块：`corevla`
- 目标：多模态融合（文本 + 双视角图像 + 位姿 + 噪声动作），前缀/后缀分组，经过层级交叉注意力（decoder block），输出统一结果。
- 关键技术：
  - GQA（Grouped Queries Attention）
  - prefix/suffix 分组融合
  - 位置嵌入（`PositionEncoder` / `sinusoidal`）
  - 可复用的 `decoder_block`, `decoder_layer` 结构

---

## 2. 目录结构

```
corevla/
├── backbone/
│   ├── blocks/
│   │   ├── decoder_block.py      # 核心 prefix-suffix attention block
│   ├── layers/
│   │   ├── gqa_attention.py      # GQA 多头注意力
│   │   ├── layer_norm.py
│   │   ├── mlp.py
│   │   ├── position_encoder.py
│   ├── models/
│   │   ├── corevla.py            # 主模型入口
├── embeddings/
│   ├── text_embedding.py
│   ├── obs_embedding.py
│   ├── pose_embedding.py
│   └── time_embedding.py         # 时间/动作嵌入
├── model/
│   ├── corevla.py                # 兼容使用
│   ├── flowmatching.py           # 其它任务模块
├── README.md
├── requirements.txt
└── img/
    └── qwen.jpg
```

---

## 3. 关键模块说明

### `backbone/layers/gqa_attention.py`
- `GQAAttention`
  - `get_qkv(query,key,value)`
  - `get_attention_output(Q,K,V)`
  - `apply_output_projection(attn_output)`
  - `split_attention_output(...)`
- PE（可选）：
  - `PositionEncoder` 尺寸一致：基于 `d_model`
  - GQA：`num_kv_heads` → `num_heads` via repeat + flatten

### `backbone/blocks/decoder_block.py`
- `PrefixSuffixDecoderBlock`
- 核心：
  1. prefix / suffix 各自 `ln`
  2. 各自 `get_qkv`
  3. 拼接 `Q/K/V`
  4. `get_attention_output`
  5. `split_attention_output`
  6. add & ff
- 可直接执行 `python -m backbone.blocks.decoder_block`

### `embeddings/time_embedding.py`
- `create_sinusoidal_pos_embedding(timestep, proj_width)`
- `ActionTimeEmbedding`:
  - concat `action_emb + time_emb`
  - 经过 `mlp_in->SiLU->mlp_out`

### `model/corevla.py`
- 主网络流程：
  - 文本 | 图像1 | 图像2 | 位置 | 噪声 -> 各自 embedding
  - prefix = [text + img1], suffix = [img2 + pose + noise]
  - n层 `PrefixSuffixDecoderBlock`
  - prefix/suffix `ln+linear`
  - 合并输出 `merged_out = cat([prefix_out, suffix_out])`
  - `output = [merged_out, prefix_out, suffix_out]`

---

## 4. 运行命令

```bash
cd /Users/mba2020m1/Desktop/corevla
python model/corevla.py
```

测试（建议）：
- 运行 `python -m backbone.blocks.decoder_block`
- 再执行 `python model/corevla.py` 查看输出

---

## 5. 常见错误与处理

- `ImportError: attempted relative import ...`
  - 在脚本中增加 `sys.path` 追加项目根（`model/corevla.py` 已加）。
- `ValueError: image values outside [0,1]`
  - 使用 `torch.sigmoid` 或 [0,1] 数据输入给预训练图像处理器。
- `PositionEncoder` 维度不匹配
  - PE 输入在分头前 `d_model`，增量后再切 head。

---

## 6. 开发建议

- 先执行 `python -m backbone.blocks.decoder_block`
- 再执行 `python model/corevla.py` 查看输出
