# Modified ImageEncoderViT with Box Prompt Token + Conditional Adapter + LoRA + Attention Adapter + Depth Adapter
# Based on user's original image_encoder.py and neck4 file integration.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Type
from NBSAM.common import LayerNorm2d, MLPBlock


class DepthAdapter(nn.Module):
    """轻量级深度适配器，用于将深度模态特征融合到RGB流中
    使用小权重初始化策略，确保不影响原有RGB流的效果
    """

    def __init__(self, embed_dim: int, depth_scale: float = 0.05, adapter_dim: int = None):
        """
        Args:
            embed_dim: 嵌入维度
            depth_scale: 深度特征的缩放因子，控制深度信息的影响程度
            adapter_dim: 适配器隐藏层维度，默认为embed_dim//8
        """
        super().__init__()

        if adapter_dim is None:
            adapter_dim = embed_dim // 8

        self.depth_scale = depth_scale

        # 深度特征投影层：down -> activation -> up
        self.depth_down = nn.Linear(embed_dim, adapter_dim)
        self.depth_act = nn.GELU()
        self.depth_up = nn.Linear(adapter_dim, embed_dim)

        # 门控机制：学习RGB和深度特征的融合权重
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, adapter_dim),
            nn.GELU(),
            nn.Linear(adapter_dim, embed_dim),
            nn.Sigmoid()
        )

        # 小权重初始化
        self._init_weights()

    def _init_weights(self):
        """使用极小的权重初始化，确保初始时对RGB流影响最小"""
        # 深度投影层使用小标准差初始化
        nn.init.normal_(self.depth_down.weight, std=0.001)
        nn.init.zeros_(self.depth_down.bias)
        nn.init.zeros_(self.depth_up.weight)
        nn.init.zeros_(self.depth_up.bias)

        # 门控层初始化，初始时倾向于保留RGB特征
        for m in self.gate.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.001)
                nn.init.constant_(m.bias, 0.1)  # 使初始gate值偏向保留RGB

    def forward(self, rgb_features: torch.Tensor, depth_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rgb_features: RGB特征 [B, H, W, C]
            depth_features: 深度特征 [B, H, W, C]

        Returns:
            融合后的特征 [B, H, W, C]
        """
        # 深度特征通过轻量适配器
        depth_adapted = self.depth_up(self.depth_act(self.depth_down(depth_features)))
        depth_adapted = self.depth_scale * depth_adapted

        # 门控融合
        concat_features = torch.cat([rgb_features, depth_adapted], dim=-1)
        gate_weights = self.gate(concat_features)

        # 加权融合：gate接近1时保留RGB，gate接近0时融入更多深度信息
        fused = rgb_features * gate_weights + depth_adapted * (1 - gate_weights)

        return fused


class BoxAdapter(nn.Module):
    """A small FiLM-style adapter that uses a box token to generate scale and shift
    for conditional modulation. Applied per transformer block.
    """

    def __init__(self, embed_dim: int, adapter_hidden: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, adapter_hidden)
        self.act = nn.GELU()
        self.gamma = nn.Linear(adapter_hidden, embed_dim)
        self.beta = nn.Linear(adapter_hidden, embed_dim)

    def forward(self, x: torch.Tensor, box_token: Optional[torch.Tensor]):
        """x: [B, H, W, C]
        box_token: [B, C] or None
        """
        if box_token is None:
            return x
        # produce gamma, beta per batch
        h = self.act(self.fc1(box_token))
        g = self.gamma(h).unsqueeze(1).unsqueeze(1)  # [B,1,1,C]
        b = self.beta(h).unsqueeze(1).unsqueeze(1)
        # FiLM modulation
        return x * (1 + g) + b


class AdapterBlock(nn.Module):
    """Adapter module for efficient fine-tuning of the SAM encoder."""

    def __init__(
            self,
            dim: int,
            adapter_dim: int = None,
            adapter_scale: float = 0.1,
            act_layer: Type[nn.Module] = nn.GELU,
    ) -> None:
        """
        Args:
            dim (int): Input dimension.
            adapter_dim (int): Hidden dimension of the adapter module.
                               If None, it's set to dim//8 by default.
            adapter_scale (float): Scaling factor for the adapter output.
            act_layer (nn.Module): Activation layer.
        """
        super().__init__()

        # Set adapter dimension to dim//8 if not specified
        if adapter_dim is None:
            adapter_dim = dim // 8

        self.adapter_scale = adapter_scale

        # Adapter layers - down projection, activation, up projection
        self.down_proj = nn.Linear(dim, adapter_dim)
        self.act = act_layer()
        self.up_proj = nn.Linear(adapter_dim, dim)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        # Initialize down projection with normal distribution
        nn.init.normal_(self.down_proj.weight, std=0.01)
        nn.init.zeros_(self.down_proj.bias)

        # Initialize up projection with zeros for stable training
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply adapter transformation and scale the output
        return self.adapter_scale * self.up_proj(self.act(self.down_proj(x)))


class LoRALayer(nn.Module):
    """Low-Rank Adaptation (LoRA) module for fine-tuning."""

    def __init__(
            self,
            dim: int,
            r: int = 8,
            lora_alpha: float = 16,
            lora_dropout: float = 0.0,
    ) -> None:
        """
        Args:
            dim (int): Input dimension.
            r (int): Rank of the low-rank approximation.
            lora_alpha (float): Scaling factor for the LoRA output.
            lora_dropout (float): Dropout probability for LoRA.
        """
        super().__init__()

        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r

        # Optional dropout
        if lora_dropout > 0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()

        # Low-rank matrices
        self.lora_A = nn.Parameter(torch.zeros(dim, r))
        self.lora_B = nn.Parameter(torch.zeros(r, dim))

        # Initialize A with normal distribution and B with zeros
        nn.init.normal_(self.lora_A, std=0.01)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply LoRA transformation
        return self.scaling * (self.lora_dropout(x) @ self.lora_A @ self.lora_B)


class ImageEncoderViT(nn.Module):
    def __init__(
            self,
            img_size: int = 1024,
            patch_size: int = 16,
            in_chans: int = 3,
            embed_dim: int = 768,
            depth: int = 12,
            num_heads: int = 12,
            mlp_ratio: float = 4.0,
            out_chans: int = 256,
            qkv_bias: bool = True,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
            act_layer: Type[nn.Module] = nn.GELU,
            use_abs_pos: bool = True,
            use_rel_pos: bool = False,
            rel_pos_zero_init: bool = True,
            window_size: int = 0,
            global_attn_indexes: Tuple[int, ...] = (),
            use_box_prompt: bool = True,
            adapter_hidden: int = 64,
            # Fine-tuning parameters
            use_adapter: bool = True,
            adapter_dim: int = None,
            adapter_scale: float = 0.1,
            use_lora: bool = True,
            lora_r: int = 8,
            lora_alpha: float = 16,
            lora_dropout: float = 0.0,
            # Depth parameters
            use_depth: bool = False,
            depth_scale: float = 0.1,
            depth_adapter_dim: int = None,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.use_box_prompt = use_box_prompt
        self.use_depth = use_depth

        # RGB patch embedding
        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        # 深度图patch embedding（单通道输入）
        if use_depth:
            self.depth_patch_embed = PatchEmbed(
                kernel_size=(patch_size, patch_size),
                stride=(patch_size, patch_size),
                in_chans=1,  # 深度图通常是单通道
                embed_dim=embed_dim,
            )
            # 深度适配器：在每个Transformer block之前融合
            self.depth_adapters = nn.ModuleList([
                DepthAdapter(embed_dim, depth_scale, depth_adapter_dim)
                for _ in range(depth)
            ])

        # box token mapping (scheme1: project [x1,y1,x2,y2] -> embed_dim)
        if use_box_prompt:
            self.box_proj = nn.Sequential(
                nn.Linear(4, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
            )
        else:
            self.box_proj = None

        self.pos_embed: Optional[nn.Parameter] = None
        if use_abs_pos:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, img_size // patch_size, img_size // patch_size, embed_dim)
            )

        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
                act_layer=act_layer,
                use_rel_pos=use_rel_pos,
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i not in global_attn_indexes else 0,
                input_size=(img_size // patch_size, img_size // patch_size),
                use_box_prompt=use_box_prompt,
                adapter_hidden=adapter_hidden,
                # Fine-tuning parameters
                use_adapter=use_adapter,
                adapter_dim=adapter_dim,
                adapter_scale=adapter_scale,
                use_lora=use_lora,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
            self.blocks.append(block)

        self.neck = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                out_chans,
                kernel_size=1,
                bias=False,
            ),
            LayerNorm2d(out_chans),
            nn.Conv2d(
                out_chans,
                out_chans,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            LayerNorm2d(out_chans),
        )

    def forward(
            self,
            x: torch.Tensor,
            boxes: Optional[torch.Tensor] = None,
            depth: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward with optional boxes and depth.

        Args:
            x: RGB图像张量 [B, 3, H, W]
            boxes: 可选的box prompts, shape [B, 4]，坐标归一化到[0,1]
            depth: 可选的深度图张量 [B, 1, H, W]

        Returns:
            特征图 [B, out_chans, H', W']
        """
        # RGB patch embedding
        x = self.patch_embed(x)  # [B, H, W, C]

        # 深度图patch embedding
        depth_features = None
        if self.use_depth and depth is not None:
            depth_features = self.depth_patch_embed(depth)  # [B, H, W, C]

        # scheme1: project box -> embed and add (broadcast) to patch embeddings
        box_token = None
        if self.use_box_prompt and boxes is not None:
            # expect boxes in [B,4]
            box_token = self.box_proj(boxes)  # [B, C]
            # broadcast-add to spatial tokens
            x = x + box_token.unsqueeze(1).unsqueeze(1)
            # 如果有深度特征，也添加box token
            if depth_features is not None:
                depth_features = depth_features + box_token.unsqueeze(1).unsqueeze(1)

        # 添加位置编码
        if self.pos_embed is not None:
            x = x + self.pos_embed
            if depth_features is not None:
                depth_features = depth_features + self.pos_embed

        # 通过Transformer blocks，在每个block前融合深度特征
        for i, blk in enumerate(self.blocks):
            # 如果有深度特征，使用深度适配器进行融合
            if self.use_depth and depth_features is not None:
                x = self.depth_adapters[i](x, depth_features)

            # Transformer block处理
            x = blk(x, box_token)

        x = self.neck(x.permute(0, 3, 1, 2))
        return x


class Block(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.0,
            qkv_bias: bool = True,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
            act_layer: Type[nn.Module] = nn.GELU,
            use_rel_pos: bool = False,
            rel_pos_zero_init: bool = True,
            window_size: int = 0,
            input_size: Optional[Tuple[int, int]] = None,
            use_box_prompt: bool = True,
            adapter_hidden: int = 64,
            # Fine-tuning parameters
            use_adapter: bool = True,
            adapter_dim: int = None,
            adapter_scale: float = 0.1,
            use_lora: bool = True,
            lora_r: int = 8,
            lora_alpha: float = 16,
            lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )

        self.norm2 = norm_layer(dim)
        self.mlp = MLPBlock(embedding_dim=dim, mlp_dim=int(dim * mlp_ratio), act=act_layer)

        # Box Adapter (scheme2): conditional FiLM modulation
        self.box_adapter = BoxAdapter(dim, adapter_hidden) if use_box_prompt else None
        self.window_size = window_size

        # Add fine-tuning modules
        self.use_adapter = use_adapter
        self.use_lora = use_lora

        if use_adapter:
            # Add adapter modules after attention and MLP
            self.attn_adapter = AdapterBlock(
                dim=dim,
                adapter_dim=adapter_dim,
                adapter_scale=adapter_scale,
                act_layer=act_layer
            )

            self.mlp_adapter = AdapterBlock(
                dim=dim,
                adapter_dim=adapter_dim,
                adapter_scale=adapter_scale,
                act_layer=act_layer
            )

        if use_lora:
            # Add LoRA to the projection matrix in attention (query and value only)
            self.q_lora = LoRALayer(
                dim=dim,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout
            )

            self.v_lora = LoRALayer(
                dim=dim,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout
            )

            # Add LoRA to the MLP modules
            self.mlp_lora = LoRALayer(
                dim=dim,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout
            )

        # Freeze original parameters if using fine-tuning
        if use_adapter or use_lora:
            self._freeze_original_params()

    def _freeze_original_params(self):
        """Freeze original parameters and only train the adapter or LoRA parameters."""
        # Freeze attention parameters
        for param in self.attn.parameters():
            param.requires_grad = False

        # Freeze MLP parameters
        for param in self.mlp.parameters():
            param.requires_grad = False

    def _apply_lora_to_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Apply LoRA to the attention mechanism."""
        if not hasattr(self.attn, 'qkv') or not self.use_lora:
            return self.attn(x)

        # Get original QKV computation
        B, H, W, _ = x.shape
        qkv = self.attn.qkv(x).reshape(B, H * W, 3, self.attn.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.attn.num_heads, H * W, -1).unbind(0)

        # Apply LoRA to query and value
        q_lora = q + self.q_lora(x.reshape(B, H * W, -1)).reshape(B * self.attn.num_heads, H * W, -1)
        v_lora = v + self.v_lora(x.reshape(B, H * W, -1)).reshape(B * self.attn.num_heads, H * W, -1)

        # Compute attention with modified q and v
        attn = (q_lora * self.attn.scale) @ k.transpose(-2, -1)

        if self.attn.use_rel_pos:
            attn = add_decomposed_rel_pos(
                attn, q_lora, self.attn.rel_pos_h, self.attn.rel_pos_w, (H, W), (H, W)
            )

        attn = attn.softmax(dim=-1)
        x = (attn @ v_lora).view(B, self.attn.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        x = self.attn.proj(x)

        return x

    def forward(self, x: torch.Tensor, box_token: Optional[torch.Tensor] = None) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        # Window partition
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)

        # Apply attention with LoRA if enabled
        if self.use_lora:
            x = self._apply_lora_to_attention(x)
        else:
            x = self.attn(x)

        # Reverse window partition
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))

        # Apply attention adapter if enabled
        if self.use_adapter:
            x = shortcut + x + self.attn_adapter(x)
        else:
            x = shortcut + x

        shortcut = x
        x = self.norm2(x)

        # Apply MLP with LoRA if enabled
        mlp_output = self.mlp(x)
        if self.use_lora:
            mlp_output = mlp_output + self.mlp_lora(x)

        # Apply MLP adapter if enabled
        if self.use_adapter:
            x = shortcut + mlp_output + self.mlp_adapter(x)
        else:
            x = shortcut + mlp_output

        # apply conditional box adapter modulation
        if self.box_adapter is not None:
            x = self.box_adapter(x, box_token)

        return x


class Attention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = True,
            use_rel_pos: bool = False,
            rel_pos_zero_init: bool = True,
            input_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            assert (
                    input_size is not None
            ), "Input size must be provided if using relative positional encoding."
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)

        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))

        attn = attn.softmax(dim=-1)
        x = (attn @ v).view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        x = self.proj(x)

        return x


def add_decomposed_rel_pos(
        attn: torch.Tensor,
        q: torch.Tensor,
        rel_pos_h: torch.Tensor,
        rel_pos_w: torch.Tensor,
        q_size: Tuple[int, int],
        k_size: Tuple[int, int],
) -> torch.Tensor:
    """
    Calculate decomposed Relative Positional Embeddings from :paper:`mvitv2`.
    https://github.com/facebookresearch/mvit/blob/19786631e330df9f3622e5402b4a419a263a2c80/mvit/models/attention.py   # noqa B950
    Args:
        attn (Tensor): attention map.
        q (Tensor): query q in the attention layer with shape (B, q_h * q_w, C).
        rel_pos_h (Tensor): relative position embeddings (Lh, C) for height axis.
        rel_pos_w (Tensor): relative position embeddings (Lw, C) for width axis.
        q_size (Tuple): spatial sequence size of query q with (q_h, q_w).
        k_size (Tuple): spatial sequence size of key k with (k_h, k_w).

    Returns:
        attn (Tensor): attention map with added relative positional embeddings.
    """
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)

    attn = (
            attn.view(B, q_h, q_w, k_h, k_w) + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]
    ).view(B, q_h * q_w, k_h * k_w)

    return attn


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    """
    Get relative positional embeddings according to the relative positions of
        query and key sizes.
    Args:
        q_size (int): size of query q.
        k_size (int): size of key k.
        rel_pos (Tensor): relative position embeddings (L, C).

    Returns:
        Extracted positional embeddings according to relative positions.
    """
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    # Interpolate rel pos if needed.
    if rel_pos.shape[0] != max_rel_dist:
        # Interpolate rel pos.
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    # Scale the coords with short length if shapes for q and k are different.
    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)

    return rel_pos_resized[relative_coords.long()]


def window_partition(x: torch.Tensor, window_size: int):
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows: torch.Tensor, window_size: int, pad_hw: Tuple[int, int],
                       hw: Tuple[int, int]) -> torch.Tensor:
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


class PatchEmbed(nn.Module):
    def __init__(
            self,
            kernel_size: Tuple[int, int] = (16, 16),
            stride: Tuple[int, int] = (16, 16),
            padding: Tuple[int, int] = (0, 0),
            in_chans: int = 3,
            embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1)
        return x