import torch
import torch.nn as nn
from transformers import AutoModel, AutoImageProcessor

class Dinov3Embedding(nn.Module):
    def __init__(self,embedding_dim = 2048,freeze_vision=True):
        super(Dinov3Embedding, self).__init__()
        self.dino_name = "facebook/dinov2-large"
        self.dino_encoder = AutoModel.from_pretrained(self.dino_name)
        self.dino_processor = AutoImageProcessor.from_pretrained(self.dino_name)

        self.dino_proj = nn.Linear(
            self.dino_encoder.config.hidden_size,
            embedding_dim
        )
        if freeze_vision:
            for param in self.dino_encoder.parameters():
                param.requires_grad = False
    def forward(self, images):
        """
        输入：
            images: [B, C, H, W]  批量图像（已归一化/预处理）
        输出：
            img_embeds: [B, num_tokens, embedding_dim]  图像 patch 嵌入
        """
        device = images.device
        pixel_values = self.dino_processor(
            images,
            return_tensors="pt"
        ).pixel_values.to(device)
        #把图片输入到编码器中，编码器会输出一系列特征
        #这里只用“最终结果”：相当于把图像均分成小块
        #每个小块对应一个特征向量
        outputs = self.dino_encoder(pixel_values=pixel_values)
        last_hidden_state = outputs.last_hidden_state 
        #转变特征向量维度与LLM的输入对齐
        img_embeds = self.dino_proj(last_hidden_state)
        return img_embeds

class SigLipEmbedding(nn.Module):
    def __init__(self,embedding_dim = 512,freeze_vision=True):
        super(SigLipEmbedding, self).__init__()
        self.siglip_name = "google/siglip-large-patch16-384"
        self.siglip_encoder = AutoModel.from_pretrained(self.siglip_name)
        self.siglip_processor = AutoImageProcessor.from_pretrained(self.siglip_name)

        self.siglip_proj = nn.Linear(
            self.siglip_encoder.config.hidden_size,
            embedding_dim
        )
        if freeze_vision:
            for param in self.siglip_encoder.parameters():
                param.requires_grad = False
    def forward(self, images):
        device = images.device
        pixel_values = self.siglip_processor(
            images,
            return_tensors="pt"
        ).pixel_values.to(device)
        outputs = self.siglip_encoder(pixel_values=pixel_values)
        last_hidden_state = outputs.last_hidden_state 
        img_embeds = self.siglip_proj(last_hidden_state)
        return img_embeds
if __name__ == "__main__":
    #测试代码
    embedding_dim = 512
    obs_embedding_1 = Dinov3Embedding(embedding_dim=embedding_dim)
    obs_embedding_2 = Dinov3Embedding(embedding_dim=embedding_dim)
    dummy_images = torch.randn(2, 3, 224, 224)
    img_embeds_1 = obs_embedding_1(dummy_images)
    img_embeds_2 = obs_embedding_2(dummy_images)
    print("图像嵌入形状:", img_embeds_1.shape) 
    print("图像嵌入形状:", img_embeds_2.shape) 
    print(img_embeds_1-img_embeds_2)
    #图像嵌入形状: torch.Size([2, 257, 512])
    #为什么是257？因为dinov3把图像分成了256个patch，再加上一个cls token，所以总共有257个token，每个token对应一个512维的特征向量。