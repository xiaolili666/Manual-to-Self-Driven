# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import nn
from torch.nn import functional as F

from typing import List, Tuple, Type

from NBSAM.common import LayerNorm2d


class MaskDecoder(nn.Module):
    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: nn.Module,
        num_multimask_outputs: int = 3,
        activation: Type[nn.Module] = nn.GELU,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
    ) -> None:
        """
        Predicts masks given an image and prompt embeddings, using a
        transformer architecture.

        Arguments:
          transformer_dim (int): the channel dimension of the transformer
          transformer (nn.Module): the transformer used to predict masks
          num_multimask_outputs (int): the number of masks to predict
            when disambiguating masks
          activation (nn.Module): the type of activation to use when
            upscaling masks
          iou_head_depth (int): the depth of the MLP used to predict
            mask quality
          iou_head_hidden_dim (int): the hidden dimension of the MLP
            used to predict mask quality
        """
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        self.num_multimask_outputs = num_multimask_outputs

        self.iou_token = nn.Embedding(1, transformer_dim)
        self.num_mask_tokens = num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
            activation(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
                for i in range(self.num_mask_tokens)
            ]
        )

        self.iou_prediction_head = MLP(
            transformer_dim, iou_head_hidden_dim, self.num_mask_tokens, iou_head_depth
        )
        self.rfr = RFRRefine(256)
    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        semantic_prompts_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict masks given image and prompt embeddings.

        Arguments:
          image_embeddings (torch.Tensor): the embeddings from the image encoder
          image_pe (torch.Tensor): positional encoding with the shape of image_embeddings
          sparse_prompt_embeddings (torch.Tensor): the embeddings of the points and boxes
          dense_prompt_embeddings (torch.Tensor): the embeddings of the mask inputs
          multimask_output (bool): Whether to return multiple masks or a single
            mask.

        Returns:
          torch.Tensor: batched predicted masks
          torch.Tensor: batched predictions of mask quality
        """
        masks, iou_pred = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            semantic_prompts_embeddings = semantic_prompts_embeddings,
        )

        # Select the correct mask or masks for output
        if multimask_output:
            mask_slice = slice(1, None)
        else:
            mask_slice = slice(0, 1)
        masks = masks[:, mask_slice, :, :]
        iou_pred = iou_pred[:, mask_slice]

        # Prepare output
        return masks, iou_pred

    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        semantic_prompts_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predicts masks. See 'forward' for more details."""
        # Concatenate output tokens
        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        # Expand per-image data in batch direction to be per-mask
        # src = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
        src = image_embeddings

        src = src + self.rfr(dense_prompt_embeddings)+semantic_prompts_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape

        # Run the transformer
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]

        # Upscale mask embeddings and predict masks using the mask tokens
        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)
        hyper_in_list: List[torch.Tensor] = []
        for i in range(self.num_mask_tokens):
            hyper_in_list.append(self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :]))
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

        # Generate mask quality predictions
        iou_pred = self.iou_prediction_head(iou_token_out)

        return masks, iou_pred


# Lightly adapted from
# https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py # noqa
class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x

class RFRRefine(nn.Module):
    """
    Riemannian Feature Regularization (Sphere-based)
    轻量版：基于球面流形的几何对齐优化
    输入:  (B, C, H, W)
    输出:  (B, C, H, W)
    """

    def __init__(self, channels=256, kernel_size=3, lam=0.5):
        super().__init__()
        self.channels = channels
        self.ks = kernel_size
        self.pad = kernel_size // 2
        self.lam = lam  # 控制几何平滑强度
        self.context = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape

        # 1. 将特征映射到球面流形（方向归一化）
        x_norm = F.normalize(x, dim=1, eps=1e-6)

        # 2. 提取局部邻域
        unfold = F.unfold(x_norm, kernel_size=self.ks, padding=self.pad)  # [B, C*K*K, H*W]
        unfold = unfold.view(B, C, self.ks * self.ks, H * W)  # [B, C, K^2, HW]
        center = x_norm.view(B, C, 1, H * W)  # [B, C, 1, HW]

        # 3. 计算余弦相似度（几何距离 -> 权重）
        sim = (unfold * center).sum(dim=1)  # [B, K^2, HW]
        weight = F.softmax(sim / 0.05, dim=1)  # 温度=0.05 提高方向敏感度

        # 4. 加权组合邻域特征（几何平滑）
        refined = (unfold * weight.unsqueeze(1)).sum(dim=2)  # [B, C, HW]
        refined = refined.view(B, C, H, W)

        # 5. 可选上下文融合 + 残差（增强边界）
        refined = self.context(refined)
        out = F.normalize(x_norm + self.lam * refined, dim=1)

        return out


# class SemanticOrthogonalCalibration(nn.Module):
#     """
#     语义正交校准模块 (SOC)
#
#     通过正交投影分解语义特征,保留主要语义方向同时抑制噪声
#     """
#
#     def __init__(self, beta=0.3):
#         super().__init__()
#         self.beta = beta  # 噪声抑制系数
#
#     def forward(self, U_sem, S_t):
#         """
#         Args:
#             U_sem: 语义不确定性特征 [B, C, H, W]
#             S_t: 语义提示特征 [B, C, H, W]
#         Returns:
#             U_opt: 校准后的特征 [B, C, H, W]
#         """
#         B, C, H, W = U_sem.shape
#
#         # Step 1: 提取提示方向
#         # 将空间维度展平,计算通道均值作为语义方向
#         S_flat = S_t.view(B, C, -1)  # [B, C, H*W]
#         d = S_flat.mean(dim=2)  # [B, C]
#
#         # 归一化得到单位方向向量
#         d = F.normalize(d, p=2, dim=1)  # [B, C]
#
#         # Step 2: 正交分解
#         # 将U_sem也展平以进行向量投影
#         U_flat = U_sem.view(B, C, -1)  # [B, C, H*W]
#
#         # 计算每个空间位置与方向d的内积
#         # d: [B, C] -> [B, C, 1]
#         # U_flat: [B, C, H*W]
#         d_expanded = d.unsqueeze(2)  # [B, C, 1]
#
#         # 投影系数: (U · d)
#         proj_coef = (U_flat * d_expanded).sum(dim=1, keepdim=True)  # [B, 1, H*W]
#
#         # 平行分量: U_∥ = (U · d) * d
#         U_parallel_flat = proj_coef * d_expanded  # [B, C, H*W]
#
#         # 正交分量: U_⊥ = U - U_∥
#         U_orthogonal_flat = U_flat - U_parallel_flat  # [B, C, H*W]
#
#         # Step 3: 校准 - 保留平行分量,抑制正交分量
#         U_opt_flat = U_parallel_flat + self.beta * U_orthogonal_flat
#
#         # 恢复原始形状
#         U_opt = U_opt_flat.view(B, C, H, W)
#         return  U_opt