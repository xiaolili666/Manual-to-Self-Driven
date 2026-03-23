# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified to include Semantic Prompt Generation with Hypergraph Convolution

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from typing import Any, Optional, Tuple, Type

from NBSAM.common import LayerNorm2d


class SemanticPromptGenerator(nn.Module):
    """
    使用轻量级超图卷积生成语义提示
    输入: [B, 1, 256, 256] 掩码
    输出: [B, C, H, W] 语义提示 (与image_embedding_size对齐)
    """

    def __init__(
            self,
            embed_dim: int = 256,
            image_embedding_size: Tuple[int, int] = (64, 64),
            num_regions: int = 16,  # 将256x256划分为16个区域 (4x4网格)
            num_hyperedges: int = 24,  # 超边数量
            hidden_dim: int = 128,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.image_embedding_size = image_embedding_size
        self.num_regions = num_regions
        self.grid_size = int(np.sqrt(num_regions))  # 4x4网格

        # 阶段1: 轻量级特征提取
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # 256->128
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 128->64
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1),  # 64->32
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # 阶段2: 区域特征聚合 (从32x32到4x4的16个区域)
        self.region_pool = nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size))

        # 阶段3: 超图卷积层 (简化版)
        self.hypergraph_conv1 = HypergraphConvLayer(
            in_dim=hidden_dim,
            out_dim=hidden_dim,
            num_nodes=num_regions,
            num_hyperedges=num_hyperedges,
        )
        self.hypergraph_conv2 = HypergraphConvLayer(
            in_dim=hidden_dim,
            out_dim=embed_dim,
            num_nodes=num_regions,
            num_hyperedges=num_hyperedges,
        )

        # 阶段4: 语义提示重构
        self.prompt_decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2),  # 4x4->8x8
            LayerNorm2d(embed_dim),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2),  # 8x8->16x16
            LayerNorm2d(embed_dim),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2),  # 16x16->32x32
            LayerNorm2d(embed_dim),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2),  # 32x32->64x64
        )

        # 最终投影层
        self.final_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)

    def forward(self, masks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            masks: [B, 1, 256, 256]
        Returns:
            semantic_prompts: [B, embed_dim, H, W] where H,W = image_embedding_size
        """
        B = masks.shape[0]

        # 阶段1: 特征提取 [B, 1, 256, 256] -> [B, 128, 32, 32]
        features = self.feature_extractor(masks)

        # 阶段2: 区域池化 [B, 128, 32, 32] -> [B, 128, 4, 4]
        region_features = self.region_pool(features)  # [B, C, 4, 4]

        # 重塑为节点特征 [B, C, 4, 4] -> [B, 16, C]
        node_features = region_features.flatten(2).permute(0, 2, 1)  # [B, 16, 128]

        # 阶段3: 超图卷积
        node_features = self.hypergraph_conv1(node_features)  # [B, 16, 128]
        node_features = self.hypergraph_conv2(node_features)  # [B, 16, 256]

        # 重塑回空间维度 [B, 16, 256] -> [B, 256, 4, 4]
        semantic_features = node_features.permute(0, 2, 1).reshape(
            B, self.embed_dim, self.grid_size, self.grid_size
        )

        # 阶段4: 上采样到目标尺寸 [B, 256, 4, 4] -> [B, 256, 64, 64]
        semantic_prompts = self.prompt_decoder(semantic_features)

        # 最终投影
        semantic_prompts = self.final_proj(semantic_prompts)

        # 确保输出尺寸正确
        if semantic_prompts.shape[2:] != self.image_embedding_size:
            semantic_prompts = F.interpolate(
                semantic_prompts,
                size=self.image_embedding_size,
                mode='bilinear',
                align_corners=False
            )

        return semantic_prompts


class HypergraphConvLayer(nn.Module):
    """
    简化的超图卷积层
    使用可学习的超边来聚合节点特征
    """

    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            num_nodes: int,
            num_hyperedges: int,
            dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_nodes = num_nodes
        self.num_hyperedges = num_hyperedges

        # 可学习的节点-超边关联矩阵
        self.node_to_edge = nn.Parameter(
            torch.randn(num_nodes, num_hyperedges) * 0.01
        )

        # 特征转换
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)

        # 注意力机制用于超边聚合
        self.edge_attention = nn.Sequential(
            nn.Linear(out_dim, out_dim // 4),
            nn.ReLU(),
            nn.Linear(out_dim // 4, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, num_nodes, in_dim]
        Returns:
            out: [B, num_nodes, out_dim]
        """
        B, N, C = x.shape

        # 特征转换
        x_transformed = self.linear(x)  # [B, N, out_dim]

        # 归一化关联矩阵 (使用softmax使每个节点的超边权重和为1)
        H = torch.softmax(self.node_to_edge, dim=1)  # [N, E]

        # 节点到超边的聚合: [B, N, out_dim] @ [N, E] -> [B, E, out_dim]
        edge_features = torch.einsum('bnc,ne->bec', x_transformed, H)

        # 超边注意力权重
        edge_attn = torch.softmax(
            self.edge_attention(edge_features).squeeze(-1), dim=1
        )  # [B, E]

        # 超边到节点的聚合 (加权): [B, E, out_dim] * [B, E, 1] -> [B, E, out_dim]
        edge_features_weighted = edge_features * edge_attn.unsqueeze(-1)

        # 聚合回节点: [B, E, out_dim] @ [E, N] -> [B, N, out_dim]
        out = torch.einsum('bec,en->bnc', edge_features_weighted, H.t())

        # 残差连接
        if self.in_dim == self.out_dim:
            out = out + x

        # Batch Norm (需要转换维度)
        out = out.permute(0, 2, 1)  # [B, out_dim, N]
        out = self.bn(out)
        out = out.permute(0, 2, 1)  # [B, N, out_dim]

        out = F.relu(out)
        out = self.dropout(out)

        return out


class PromptEncoder(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            image_embedding_size: Tuple[int, int],
            input_image_size: Tuple[int, int],
            mask_in_chans: int,
            activation: Type[nn.Module] = nn.GELU,
    ) -> None:
        """
        增强版提示编码器，支持语义提示生成

        Arguments:
          embed_dim (int): The prompts' embedding dimension
          image_embedding_size (tuple(int, int)): The spatial size of the
            image embedding, as (H, W).
          input_image_size (int): The padded size of the image as input
            to the image encoder, as (H, W).
          mask_in_chans (int): The number of hidden channels used for
            encoding input masks.
          activation (nn.Module): The activation to use when encoding
            input masks.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)

        self.num_point_embeddings: int = 4  # pos/neg point + 2 box corners
        point_embeddings = [nn.Embedding(1, embed_dim) for i in range(self.num_point_embeddings)]
        self.point_embeddings = nn.ModuleList(point_embeddings)
        self.not_a_point_embed = nn.Embedding(1, embed_dim)

        # 原始密集掩码编码路径
        self.mask_input_size = (4 * image_embedding_size[0], 4 * image_embedding_size[1])
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans // 4),
            activation(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans),
            activation(),
            nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, embed_dim)

        # 新增：语义提示生成器
        self.semantic_prompt_generator = SemanticPromptGenerator(
            embed_dim=embed_dim,
            image_embedding_size=image_embedding_size,
            num_regions=16,  # 4x4网格
            num_hyperedges=24,
            hidden_dim=128,
        )

    def get_dense_pe(self) -> torch.Tensor:
        """
        Returns the positional encoding used to encode point prompts,
        applied to a dense set of points the shape of the image encoding.

        Returns:
          torch.Tensor: Positional encoding with shape
            1x(embed_dim)x(embedding_h)x(embedding_w)
        """
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)

    def _embed_points(
            self,
            points: torch.Tensor,
            labels: torch.Tensor,
            pad: bool,
    ) -> torch.Tensor:
        """Embeds point prompts."""
        points = points + 0.5  # Shift to center of pixel
        if pad:
            padding_point = torch.zeros((points.shape[0], 1, 2), device=points.device)
            padding_label = -torch.ones((labels.shape[0], 1), device=labels.device)
            points = torch.cat([points, padding_point], dim=1)
            labels = torch.cat([labels, padding_label], dim=1)
        point_embedding = self.pe_layer.forward_with_coords(points, self.input_image_size)
        point_embedding[labels == -1] = 0.0
        point_embedding[labels == -1] += self.not_a_point_embed.weight
        point_embedding[labels == 0] += self.point_embeddings[0].weight
        point_embedding[labels == 1] += self.point_embeddings[1].weight
        return point_embedding

    def _embed_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        """Embeds box prompts."""
        boxes = boxes + 0.5  # Shift to center of pixel
        coords = boxes.reshape(-1, 2, 2)
        corner_embedding = self.pe_layer.forward_with_coords(coords, self.input_image_size)
        corner_embedding[:, 0, :] += self.point_embeddings[2].weight
        corner_embedding[:, 1, :] += self.point_embeddings[3].weight
        return corner_embedding

    def _embed_masks(self, masks: torch.Tensor) -> torch.Tensor:
        """Embeds mask inputs."""
        mask_embedding = self.mask_downscaling(masks)
        return mask_embedding

    def _get_batch_size(
            self,
            points: Optional[Tuple[torch.Tensor, torch.Tensor]],
            boxes: Optional[torch.Tensor],
            masks: Optional[torch.Tensor],
    ) -> int:
        """
        Gets the batch size of the output given the batch size of the input prompts.
        """
        if points is not None:
            return points[0].shape[0]
        elif boxes is not None:
            return boxes.shape[0]
        elif masks is not None:
            return masks.shape[0]
        else:
            return 1

    def _get_device(self) -> torch.device:
        return self.point_embeddings[0].weight.device

    def forward(
            self,
            points: Optional[Tuple[torch.Tensor, torch.Tensor]],
            boxes: Optional[torch.Tensor],
            masks: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        增强版forward，返回三个特征

        Arguments:
          points (tuple(torch.Tensor, torch.Tensor) or none): point coordinates
            and labels to embed.
          boxes (torch.Tensor or none): boxes to embed
          masks (torch.Tensor or none): masks to embed

        Returns:
          sparse_embeddings: [B, N, embed_dim] 稀疏提示
          dense_embeddings: [B, embed_dim, H, W] 密集提示
          semantic_prompts: [B, embed_dim, H, W] 语义提示
        """
        bs = self._get_batch_size(points, boxes, masks)

        # 稀疏提示编码 (原始逻辑)
        sparse_embeddings = torch.empty((bs, 0, self.embed_dim), device=self._get_device())
        if points is not None:
            coords, labels = points
            point_embeddings = self._embed_points(coords, labels, pad=(boxes is None))
            sparse_embeddings = torch.cat([sparse_embeddings, point_embeddings], dim=1)
        if boxes is not None:
            box_embeddings = self._embed_boxes(boxes)
            sparse_embeddings = torch.cat([sparse_embeddings, box_embeddings], dim=1)

        # 密集提示和语义提示编码
        if masks is not None:
            # 密集提示 (原始路径)
            dense_embeddings = self._embed_masks(masks)

            # 语义提示 (新路径 - 超图卷积)
            semantic_prompts = self.semantic_prompt_generator(masks)
        else:
            # 无掩码时使用默认嵌入
            dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                bs, -1, self.image_embedding_size[0], self.image_embedding_size[1]
            )
            semantic_prompts = torch.zeros(
                bs, self.embed_dim,
                self.image_embedding_size[0],
                self.image_embedding_size[1],
                device=self._get_device()
            )

        return sparse_embeddings, dense_embeddings, semantic_prompts


class PositionEmbeddingRandom(nn.Module):
    """
    Positional encoding using random spatial frequencies.
    """

    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        """Positionally encode points that are normalized to [0,1]."""
        # assuming coords are in [0, 1]^2 square and have d_1 x ... x d_n x 2 shape
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        # outputs d_1 x ... x d_n x C shape
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        """Generate positional encoding for a grid of the specified size."""
        h, w = size
        device: Any = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w

        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.permute(2, 0, 1)  # C x H x W

    def forward_with_coords(
            self, coords_input: torch.Tensor, image_size: Tuple[int, int]
    ) -> torch.Tensor:
        """Positionally encode points that are not normalized to [0,1]."""
        coords = coords_input.clone()
        coords[:, :, 0] = coords[:, :, 0] / image_size[1]
        coords[:, :, 1] = coords[:, :, 1] / image_size[0]
        return self._pe_encoding(coords.to(torch.float))  # B x N x C


# 测试代码
if __name__ == "__main__":
    # 初始化编码器
    encoder = PromptEncoder(
        embed_dim=256,
        image_embedding_size=(64, 64),
        input_image_size=(1024, 1024),
        mask_in_chans=16,
    )

    # 测试输入
    masks = torch.randn(2, 1, 256, 256)
    points = None
    boxes = None

    # 前向传播
    sparse_emb, dense_emb, semantic_prompts = encoder(points, boxes, masks)

    print("稀疏提示形状:", sparse_emb.shape)  # [2, 0, 256]
    print("密集提示形状:", dense_emb.shape)  # [2, 256, 64, 64]
    print("语义提示形状:", semantic_prompts.shape)  # [2, 256, 64, 64]
    print("\n所有输出均为BCHW格式 ✓")