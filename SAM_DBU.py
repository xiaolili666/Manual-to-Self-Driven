import torch
from torch import nn
import torch.nn.functional as F

from SAM_Box.encoderdb import ImageEncoderViT
from SAM_Box.mask_decoder import MaskDecoder

from SAM_Box.UN_decoder import MaskDecoder as UM
from Net2.NewPrompt import PromptEncoder
# from SAM_Box.prompt_encoder import PromptEncoder
from SAM_Box.transformer import TwoWayTransformer
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms
import numpy as np
from typing import Any, Dict, List, Tuple
from functools import partial

from torch.nn.functional import interpolate


class ChannelAttention(nn.Module):
    """通道注意力模块"""

    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)

class Up(nn.Module):
    def __init__(self, scale_factor, mode, align_corners=True):
        super(Up, self).__init__()
        self.interp = interpolate
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        return self.interp(x, scale_factor=self.scale_factor, mode=self.mode, align_corners=self.align_corners)

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_planes, out_planes,
                      kernel_size=kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.conv(x)

class Decoder(nn.Module):
    def __init__(self, in1, in2, in3, in4):
        super(Decoder, self).__init__()
        self.bcon4 = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            BasicConv2d(in4, in4, kernel_size=3, stride=1, padding=1)
        )
        self.bcon3 = BasicConv2d(in3, in4, kernel_size=3, stride=1, padding=1)
        self.bcon2 = BasicConv2d(in2, in3, kernel_size=3, stride=1, padding=1)
        self.bcon1 = BasicConv2d(in_planes=in1, out_planes=in2, kernel_size=1, stride=1, padding=0)

        self.bcon4_3 = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            BasicConv2d(in4 * 2, in3, kernel_size=3, stride=1, padding=1)
        )
        self.bcon3_2 = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            BasicConv2d(in3 * 2, in2, kernel_size=3, stride=1, padding=1)
        )
        self.bcon2_1 = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            BasicConv2d(in2 * 2, in1, kernel_size=3, stride=1, padding=1)
        )

        self.conv_d1 = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            BasicConv2d(in3, in2, kernel_size=3, stride=1, padding=1)
        )
        self.conv_d2 = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            BasicConv2d(in2 * 2, in1, kernel_size=3, stride=1, padding=1)
        )
        self.conv_d3 = BasicConv2d(in2, in1, kernel_size=3, stride=1, padding=1)

    def forward(self, f):
        f[3] = self.bcon4(f[3])
        f[2] = self.bcon3(f[2])
        f[1] = self.bcon2(f[1])
        f[0] = self.bcon1(f[0])

        d43 = self.bcon4_3(torch.cat((f[3], f[2]), 1))
        d32 = self.bcon3_2(torch.cat((d43, f[1]), 1))
        d21 = self.bcon2_1(torch.cat((d32, f[0]), 1))
        out = d21

        d43 = self.conv_d1(d43)
        d32 = torch.cat((d43, d32), dim=1)
        d32 = self.conv_d2(d32)
        d21 = torch.cat((d32, d21), dim=1)
        d21 = self.conv_d3(d21)

        return d21, out, d32, d43

class MDSAM(nn.Module):
    def __init__(self, img_size=256):
        super().__init__()

        self.pixel_mean: List[float] = [123.675, 116.28, 103.53]
        self.pixel_std: List[float] = [58.395, 57.12, 57.375]
        self.up1_4 = nn.Upsample(scale_factor=1/4, mode='bilinear')
        # 图像和深度编码器
        self.image_encoder = ImageEncoderViT(
            depth=12,
            embed_dim=768,
            img_size=img_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=12,
            patch_size=16,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=[2, 5, 8, 11],
            window_size=14,
            out_chans=256
        )

        image_embedding_size = img_size // 16
        self.prompt_encoder = PromptEncoder(
            embed_dim=256,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(img_size, img_size),
            mask_in_chans=16,
        )

        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=256,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        )
        self.UD = UM(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=256,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        )

        self.out_sam = nn.Sequential(
            Up(scale_factor=4, mode='bilinear', align_corners=True)
        )

        self.conv = nn.Conv2d(1,256,1)
        self.UN = UncertaintyGeneration(256,16)

        self.up4 = nn.Upsample(scale_factor=1/4, mode='bilinear')

    def forward(self, img,depth,box=None,p=None):
        rgb_list = self.image_encoder(img,box,depth)

        sparse_prompt,dense_prompt,semantic_prompts = self.prompt_encoder(
            points= None,
            boxes = None,
            masks= p,
        )
        dense_prompt = self.up4(dense_prompt)
        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings=rgb_list,
            image_pe=self.prompt_encoder.get_dense_pe(),
            dense_prompt_embeddings=dense_prompt,#dense_prompt torch.Size([2, 256, 16, 16])
            sparse_prompt_embeddings=sparse_prompt,
            multimask_output=False,
        )
        probun,Ut = self.UN(self.conv(low_res_masks))
        UNpre, iou_predictions = self.UD(
            image_embeddings=self.up1_4(self.conv(low_res_masks)),#rgb_list+self.up1_4(self.conv(low_res_masks)),
            image_pe=self.prompt_encoder.get_dense_pe(),
            dense_prompt_embeddings=self.up1_4(Ut),#+dense_prompt,#self.up4(low_res_masks)
            sparse_prompt_embeddings=sparse_prompt,
            semantic_prompts_embeddings= semantic_prompts,
            multimask_output=False,
        )
        # loss_hubcd = self.hucd(UNpre,rgb_list,Ut)
        return F.sigmoid(self.out_sam(UNpre+low_res_masks)), F.sigmoid(self.out_sam(low_res_masks)),UNpre,rgb_list,Ut



def reshapePos(pos_embed, img_size):
    token_size = int(img_size // 16)
    if pos_embed.shape[1] != token_size:
        # resize pos embedding
        pos_embed = pos_embed.permute(0, 3, 1, 2)  # [b, c, h, w]
        pos_embed = F.interpolate(pos_embed, (token_size, token_size), mode='bilinear', align_corners=False)
        pos_embed = pos_embed.permute(0, 2, 3, 1)  # [b, h, w, c]
    return pos_embed


def reshapeRel(k, rel_pos_params, img_size):
    if not ('2' in k or '5' in k or '8' in k or '11' in k):
        return rel_pos_params

    token_size = int(img_size // 16)
    h, w = rel_pos_params.shape
    rel_pos_params = rel_pos_params.unsqueeze(0).unsqueeze(0)
    rel_pos_params = F.interpolate(rel_pos_params, (token_size * 2 - 1, w), mode='bilinear', align_corners=False)
    return rel_pos_params[0, 0, ...]


def load(net, ckpt, img_size):
    ckpt = torch.load(ckpt, map_location='cpu')
    from collections import OrderedDict
    dict = OrderedDict()
    # for k, v in ckpt.items():
    #     if 'pe_layer' in k:
    #         dict[k[15:]] = v
    #         continue
    #     if 'pos_embed' in k:
    #         dict[k] = reshapePos(v, img_size)
    #         continue
    #     if 'rel_pos' in k:
    #         dict[k] = reshapeRel(k, v, img_size)
    #     else:
    #         dict[k] = v
    for k, v in ckpt.items():
        if 'pe_layer' in k:
            dict[k[15:]] = v
            continue
        if 'pos_embed' in k:
            dict[k] = reshapePos(v, img_size)
            continue
        if 'rel_pos' in k:
            dict[k] = reshapeRel(k, v, img_size)
        elif "image_encoder" in k:
            dict[k] = v
        # if "prompt_encoder" in k:
        #     dict[k] = v
        # if "mask_decoder" in k:
        #     dict[k] = v

    # 加载权重
    # net.load_state_dict(dict, strict=False)
    # state1, state2 = net.load_state_dict(dict, strict=False)
    # print("----------------------:", state1)
    # print("----------------------:", state2)

    return "TRUE"
#
class UncertaintyGeneration(nn.Module):
    def __init__(self, dim, imgsize):
        super(UncertaintyGeneration, self).__init__()
        self.imgsize = imgsize
        self.patch_size = 4  # patch 大小
        self.num_tokens = (imgsize // self.patch_size) ** 2

        # 多尺度卷积预测均值
        self.mean_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim, dim, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(dim, 1, 1)
        )

        # 标准差卷积
        self.std_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim, 1, 1)
        )

    def reparameterize(self, mu, logvar, k=1):
        """VAE 风格采样"""
        std = logvar.mul(0.5).exp_()
        batch, c, h, w = mu.size()
        eps = torch.randn(batch, c, h, w, device=mu.device)
        sample = eps * std + mu
        if k == 1:
            return sample
        else:
            samples = [eps * std + mu for _ in range(k)]
            return torch.cat(samples, dim=1)

    def forward(self, x):
        """
        x: [B, C, H, W]
        return:
            - prob: 单次采样概率 [B, 1, H, W]
            - uncertainty: 不确定性加权特征 [B, C, H, W]
        """
        # 卷积预测均值和方差
        mean = self.mean_conv(x)
        logvar = self.std_conv(x)

        # 单次采样概率
        prob = self.reparameterize(mean, logvar, k=1)

        # 多次采样计算方差 -> 不确定性
        prob_samples = self.reparameterize(mean, logvar, k=50)
        prob_samples = torch.sigmoid(prob_samples)
        uncertainty_map = prob_samples.var(dim=1, keepdim=True).detach()

        # 归一化到 [0,1]
        uncertainty_map = (uncertainty_map - uncertainty_map.min()) / (uncertainty_map.max() - uncertainty_map.min() + 1e-8)

        # u_min = uncertainty_map.min()
        # u_max = uncertainty_map.max()
        # u_range = u_max - u_min
        #  # 如果范围过小，说明整张图几乎没有不确定性差异<br/>
        # if u_range < 1e-6:
        # # 直接用全零或均值替代，避免除0<br/>
        #     uncertainty_map = torch.zeros_like(uncertainty_map)
        # else:    # 正常归一化<br/>
        #      uncertainty_map = (uncertainty_map - u_min) / (u_range + 1e-8)
        # 用不确定性加权原始特征
        uncertainty_weighted = (1 - uncertainty_map) * x

        return prob, uncertainty_weighted
# class UncertaintyGeneration(nn.Module):
#     def __init__(self, dim, imgsize, num_classes=2):
#         super(UncertaintyGeneration, self).__init__()
#         self.imgsize = imgsize
#         self.num_classes = num_classes
#
#         # 证据预测网络（替代原来的mean_conv和std_conv）
#         self.evidence_net = nn.Sequential(
#             nn.Conv2d(dim, dim, 3, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(dim, dim, 5, padding=2),
#             nn.ReLU(),
#             nn.Conv2d(dim, num_classes, 1)  # 输出每个类别的证据
#         )
#
#         # 特征融合网络
#         self.feature_fusion = nn.Sequential(
#             nn.Conv2d(dim + 1, dim, 3, padding=1),  # +1是不确定性图
#             nn.ReLU(),
#             nn.Conv2d(dim, dim, 1)
#         )
#
#         # 存储中间结果用于计算loss
#         self.alpha = None
#         self.prob = None
#         self.uncertainty = None
#
#     def forward(self, x):
#         """
#         统一接口：训练和推理都用这个
#
#         Args:
#             x: [B, C, H, W] 输入特征
#
#         Returns:
#             prob: [B, K, H, W] 预测概率
#             uncertainty_weighted: [B, C, H, W] 加权特征
#         """
#         # 1. 预测证据
#         evidence_logits = self.evidence_net(x)
#         evidence = F.softplus(evidence_logits)  # 确保非负
#
#         # 2. 计算Dirichlet参数
#         self.alpha = evidence + 1.0  # [B, K, H, W]
#         S = torch.sum(self.alpha, dim=1, keepdim=True)  # [B, 1, H, W]
#
#         # 3. 预测概率和不确定性
#         self.prob = self.alpha / S  # [B, K, H, W]
#         self.uncertainty = self.num_classes / S  # [B, 1, H, W]
#
#         # 4. 不确定性加权特征
#         fusion_input = torch.cat([x, self.uncertainty], dim=1)
#         uncertainty_weighted = self.feature_fusion(fusion_input)
#
#         return self.prob, uncertainty_weighted
#
#     def get_loss(self, target, epoch=None, annealing_step=10):
#         """
#         在forward之后调用，计算损失
#
#         Args:
#             target: [B, 1, H, W] or [B, H, W] 真实标签
#             epoch: 当前epoch（用于退火）
#             annealing_step: KL退火步数
#
#         Returns:
#             loss: 标量损失
#         """
#         if self.alpha is None:
#             raise RuntimeError("必须先调用forward()再调用get_loss()")
#
#         # 处理target维度
#         if target.dim() == 4:
#             target = target.squeeze(1)  # [B, H, W]
#         target = target.long()
#
#         # 下采样target到和alpha相同的尺寸
#         B, K, H, W = self.alpha.shape
#         if target.shape[-2:] != (H, W):
#             target = F.interpolate(
#                 target.unsqueeze(1).float(),
#                 size=(H, W),
#                 mode='nearest'
#             ).squeeze(1).long()
#
#         # 转换为one-hot
#         target_onehot = F.one_hot(target, num_classes=self.num_classes)
#         target_onehot = target_onehot.permute(0, 3, 1, 2).float()  # [B, K, H, W]
#
#         # 1. MSE损失
#         mse_loss = torch.sum((target_onehot - self.prob) ** 2, dim=1)
#         mse_loss = torch.mean(mse_loss)
#
#         # 2. KL散度
#         alpha_tilde = target_onehot + (1 - target_onehot) * self.alpha
#         S = torch.sum(self.alpha, dim=1, keepdim=True)
#         S_tilde = torch.sum(alpha_tilde, dim=1, keepdim=True)
#
#         kl_loss = torch.lgamma(S) - torch.sum(torch.lgamma(self.alpha), dim=1, keepdim=True) \
#                   - torch.lgamma(S_tilde) + torch.sum(torch.lgamma(alpha_tilde), dim=1, keepdim=True) \
#                   + torch.sum((alpha_tilde - self.alpha) *
#                               (torch.digamma(alpha_tilde) - torch.digamma(S_tilde)),
#                               dim=1, keepdim=True)
#         kl_loss = torch.mean(kl_loss)
#
#         # 3. 退火系数
#         if epoch is not None and annealing_step > 0:
#             annealing_coef = min(1.0, epoch / annealing_step)
#         else:
#             annealing_coef = 1.0
#
#         # 4. 总损失
#         total_loss = mse_loss + annealing_coef * kl_loss
#
#         return total_loss
class CBAM(nn.Module):
    """轻量级CBAM注意力模块"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x

class FPN(nn.Module):
    """简化的特征金字塔网络"""
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_c, out_channels, 1) for in_c in in_channels_list
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for _ in in_channels_list
        ])
        self.attention = CBAM(out_channels)
        self.attention1 = CBAM(128)
        self.attention2 = CBAM(64)
        self.attention3 = CBAM(512)
        self.proj2 = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.proj3 = nn.Sequential(
            nn.Conv2d(256, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.proj4 = nn.Sequential(
            nn.Conv2d(1024, 512, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        self.UP2 =nn.Upsample(scale_factor=2, mode='bilinear')
        self.UP4 = nn.Upsample(scale_factor=4, mode='bilinear')
        self.UP1_2 = nn.Upsample(scale_factor=1/2, mode='bilinear')
        self.decoder_f1 = Decoder(64, 128, 256, 512)
        self.pre1_best = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 1, 3, 1, 1)
        )
        self.pre2_best = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 1, 3, 1, 1)
        )
        self.pre3_best = nn.Sequential(
            Up(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 1, 3, 1, 1)
        )
        self.pre4_best = nn.Sequential(
            Up(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 1, 3, 1, 1)
        )
    def forward(self, features):
        """
        Args:
            features: list of (B, C, H, W), 从低分辨率到高分辨率
        Returns:
            融合后的特征
        """
        # Lateral connections
        # for i in features:
        #     print("f",i.shape)
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i-1] = laterals[i-1] + F.interpolate(
                laterals[i], size=laterals[i-1].shape[-2:],
                mode='bilinear', align_corners=False
            )

        # Apply convolutions
        outputs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]
        # for i in outputs:
        #     print("outputs",i.shape)
        # 使用最高分辨率的特征并应用注意力
        # outputs
        # torch.Size([2, 256, 16, 16])
        # outputs
        # torch.Size([2, 256, 16, 16])
        # outputs
        # torch.Size([2, 256, 16, 16])
        # output0 = self.UP1_2(self.attention3(self.proj4(features[0])))
        output = self.attention(outputs[0])#[2, 256, 16, 16]
        # output1 = self.UP2(self.attention1(self.proj2(outputs[1])))#[2, 128, 32, 32]
        # output2 = self.UP4(self.attention2(self.proj3(outputs[2])))#64,64,64
        # out = [output0,output,output1,output2]


        # out0 = self.pre1_best(pre1)+self.pre2_best(pre2)+self.pre3_best(pre3)+self.pre4_best(pre4)
        # print("outputs", outout0put.shape)
        return output

        # return output

class ImprovedSimpleDetector(nn.Module):
    """改进的小目标检测器"""
    def __init__(self, dinov3_backbone, num_classes=1, freeze_backbone=False,
                 img_size=256, stride=16, use_fpn=True, upsample_factor=1):
        """
        Args:
            dinov3_backbone: DINOv3模型
            num_classes: 类别数
            freeze_backbone: 是否冻结backbone
            img_size: 图像尺寸
            stride: 特征图stride
            use_fpn: 是否使用FPN多尺度特征
            upsample_factor: 上采样因子（1=不上采样，2=上采样2倍）
        """
        super().__init__()
        self.backbone = dinov3_backbone
        self.num_classes = num_classes
        self.img_size = img_size
        self.stride = stride // upsample_factor  # 考虑上采样
        self.use_fpn = use_fpn
        self.upsample_factor = upsample_factor

        # 冻结backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"✓ Backbone已冻结")

        backbone_dim = 1024

        if use_fpn:
            # 使用FPN，从多个层级提取特征
            # DINOv3 Large有24层，我们提取几个中间层
            self.extract_layers = [8, 16, 23]  # 早期、中期、后期特征

            # FPN输入通道都是1024（DINOv3的hidden dim）
            self.fpn = FPN(
                in_channels_list=[backbone_dim] * len(self.extract_layers),
                out_channels=256
            )
            print(f"✓ 使用FPN，提取层: {self.extract_layers}")
        else:
            # 不使用FPN，只用最后一层特征
            self.proj = nn.Sequential(
                nn.Conv2d(backbone_dim, 512, 1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                CBAM(512, reduction=16),
                nn.Conv2d(512, 256, 1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )

        # 可选的上采样模块（获得更细粒度特征）
        if upsample_factor > 1:
            self.upsample = nn.Sequential(
                nn.ConvTranspose2d(256, 256, kernel_size=upsample_factor*2,
                                   stride=upsample_factor, padding=upsample_factor//2),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )
            print(f"✓ 使用{upsample_factor}x上采样")
        else:
            self.upsample = None

        # 改进的检测头
        self.head = MultiScaleDetectionHead(in_channels=256, num_classes=num_classes)
        self.UP16 = nn.Upsample(scale_factor=16, mode='bilinear')
        self.conv1 = nn.Conv2d(256,1,1)
        print(f"✓ ImprovedSimpleDetector初始化完成")
        print(f"  - 图像尺寸: {img_size}x{img_size}")
        print(f"  - 有效Stride: {self.stride}")
        print(f"  - 特征图尺寸: {img_size//self.stride}x{img_size//self.stride}")

    def _extract_intermediate_features(self, x):
        """提取DINOv3的中间层特征"""
        B = x.size(0)

        # 获取中间层输出
        outputs = self.backbone.get_intermediate_layers(
            x, n=self.extract_layers, reshape=False,
            return_class_token=False, norm=True
        )

        # 重塑为spatial features
        features = []
        for output in outputs:
            # output shape: (B, num_patches, C)
            num_patches = output.shape[1]
            H = W = int(num_patches ** 0.5)
            C = output.shape[2]
            feat = output.reshape(B, H, W, C).permute(0, 3, 1, 2)
            features.append(feat)

        return features

    def forward(self, x):
        """前向传播"""
        B = x.size(0)

        if self.use_fpn:
            # 提取多层特征
            with torch.no_grad() if not self.training else torch.enable_grad():
                features = self._extract_intermediate_features(x)

            # FPN融合（从低分辨率到高分辨率顺序）
            features = self.fpn(features[::-1])  # 反转列表，从高层到低层
        else:
            # 只使用最后一层特征
            with torch.no_grad() if not self.training else torch.enable_grad():
                features_dict = self.backbone.forward_features(x)

            patch_tokens = features_dict['x_norm_patchtokens']
            B, num_patches, C = patch_tokens.shape
            H = W = int(num_patches ** 0.5)
            features = patch_tokens.reshape(B, H, W, C).permute(0, 3, 1, 2)
            features = self.proj(features)

        # 可选上采样
        if self.upsample is not None:
            features = self.upsample(features)
        # print("fea",features.shape)
        # 检测头
        cls_pred, reg_pred = self.head(features)
        box_p = torch.cat([self.UP16(cls_pred),self.UP16(reg_pred),self.UP16(cls_pred),self.UP16(reg_pred)],dim=1)
        box_results = self.decode_predictions(self.UP16(cls_pred),box_p)
        # if box_results:
        #     box1 = box_results[0]["boxes"]
        # else:
        #     box1 = torch.empty(0, 4, device=box_p.device)
        # # print("box1", box1.shape)  # 调试信息

        return F.sigmoid(self.UP16(cls_pred)), F.sigmoid(self.UP16(reg_pred)),self.conv1(self.UP16(features)),box_results

    def decode_predictions(self, cls_pred, reg_pred, conf_threshold=0.05, nms_threshold=0.5):
        """
        从分类和回归预测解码出边界框，并为每个batch选择最佳框（最高分的一个）

        Args:
            cls_pred: [B, num_classes, H, W]
            reg_pred: [B, 4, H, W]
        """
        B, _, H, W = cls_pred.shape
        device = cls_pred.device
        best_boxes = torch.zeros(B, 4, device=device)  # 默认零框，如果没有检测到

        for b in range(B):
            # 分类分数 - 假设二分类，取正类分数
            scores = cls_pred[b, 0].sigmoid().reshape(-1)  # [H*W]

            # 回归预测
            reg_b = reg_pred[b].reshape(4, -1).permute(1, 0)  # [H*W, 4]

            # 生成锚点中心
            y_indices, x_indices = torch.meshgrid(
                torch.arange(H, device=device),
                torch.arange(W, device=device),
                indexing='ij'
            )
            x_centers = (x_indices.float() + 0.5) * self.stride
            y_centers = (y_indices.float() + 0.5) * self.stride
            x_centers_flat = x_centers.reshape(-1)
            y_centers_flat = y_centers.reshape(-1)

            # 解码bbox
            dx = reg_b[:, 0]
            dy = reg_b[:, 1]
            dw = reg_b[:, 2].clamp(max=10).exp()
            dh = reg_b[:, 3].clamp(max=10).exp()

            cx = x_centers_flat + dx * self.stride
            cy = y_centers_flat + dy * self.stride
            x1 = cx - dw / 2
            y1 = cy - dh / 2
            x2 = cx + dw / 2
            y2 = cy + dh / 2

            boxes = torch.stack([x1, y1, x2, y2], dim=1)  # [H*W, 4]

            # 裁剪到图像范围
            boxes[:, 0::2].clamp_(min=0, max=self.img_size)
            boxes[:, 1::2].clamp_(min=0, max=self.img_size)

            # 过滤低分和无效框
            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            valid = (widths > 1) & (heights > 1) & (scores > conf_threshold)
            boxes = boxes[valid]
            scores = scores[valid]

            if len(boxes) == 0:
                continue  # 使用默认零框

            # NMS
            keep = nms(boxes, scores, nms_threshold)
            boxes = boxes[keep]
            scores = scores[keep]

            if len(boxes) > 0:
                # 选择最高分的框
                best_idx = scores.argmax()
                best_boxes[b] = boxes[best_idx]

        # 归一化到[0,1]
        best_boxes /= self.img_size
        return best_boxes

class MultiScaleDetectionHead(nn.Module):
    """多尺度检测头 - 针对小目标优化"""
    def __init__(self, in_channels=256, num_classes=1):
        super().__init__()
        self.num_classes = num_classes

        # 共享特征提取（更深的网络以提取更丰富的特征）
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            CBAM(256, reduction=8),  # 添加注意力
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # 分类分支 - 增加深度
        self.cls_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1)
        )

        # 回归分支 - 增加深度
        self.reg_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 分类头bias初始化
        bias_value = -np.log(9)
        nn.init.constant_(self.cls_head[-1].bias, bias_value)

        print(f"✓ 多尺度检测头初始化完成")

    def forward(self, x):
        feat = self.shared(x)
        cls_pred = self.cls_head(feat)
        reg_pred = self.reg_head(feat)
        return cls_pred, reg_pred
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        # 创建backbone
        REPO_DIR = '/media/pc12/data/LYQ/SAM/COD_LYQ/DINO/dinov3_pretrained/dinov3'
        dinov3_backbone = torch.hub.load(
            REPO_DIR, 'dinov3_vitl16',
            source='local',
            weights='/media/pc12/data/LYQ/SAM/COD_LYQ/DINO/dinov3_pretrained/DINOv3 ViT LVD-1689M/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
        )
        # 创建SOD网络
        print("Creating SOD Network...")
        self.DINO = ImprovedSimpleDetector(
            dinov3_backbone=dinov3_backbone,
            num_classes=2,
            freeze_backbone=True,
            img_size=640,
            stride=16,
            use_fpn=True,
            upsample_factor=1
        )


        self.SAM = MDSAM()

    def forward(self, img,depth):
        # pre1_1,pre1_2,pre1_3,pre1_4 =self.P(img,depth)
        # pre2_1,pre2_2,pre2_3,pre2_4= self.M(img, depth)
        pre1_1, pre1_2,pre1_3,box= self.DINO(img)
        # pro= torch.cat([pre1_1,pre2_1],dim=1)
        # pro = self.adf(pre1_1,pre2_1)
        # print("box1",box1.shape)
        load(self.SAM,
                     "/media/pc12/data/LYQ/SAM/COD_LYQ/SAM_Box/sam_vit_b_01ec64.pth", 256)

        out1,out2,outt,outs,outu = self.SAM(img, depth,box=box,p=(pre1_1+pre1_2))#self.conv2_1(pro)
        return (out1,out2,
                F.sigmoid(pre1_1), F.sigmoid(pre1_2),F.sigmoid(pre1_3),outt,outs,outu,box)


if __name__ == '__main__':
    model = Net().cuda()

    right = torch.randn(2, 3, 256, 256).cuda()
    left = torch.randn(2, 3, 256, 256).cuda()
    out = model(right,left)
    for i in out:
        print(i.shape)


#
# if __name__ == '__main__':
#     a = torch.randn(2, 3, 256, 256).cuda()
#     b = torch.randn(2, 3, 256, 256).cuda()
#     model = Net().cuda()
#     #
#     out = model(a,b)
#     from FLOP import CalParams
#     # flops, params = profile(model, inputs=(a,b))
#     # flops, params = clever_format([flops, params], "%.2f")
#     #  22.27M 15.20G
#     CalParams(model,a,b)
#     tp = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     print(f"tp:{tp:,}")
#     print('Total params %.2f'%(sum(p.numel() for p in model.parameters()) / 1000000.0))
#     print(out.shape)
#     Params: 334.650M
#     ####################
#     tp: 33M