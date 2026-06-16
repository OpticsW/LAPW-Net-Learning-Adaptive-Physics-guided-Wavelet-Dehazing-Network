# Fusion_Up_Block.py —— Performance Optimized Version
import torch
import torch.nn as nn
import torch.nn.functional as F
from act_utils import build_act


class LightPixelAttention(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        pad = k_size // 2
        self.attn = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=k_size,
                      padding=pad, padding_mode='reflect',
                      groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attn(x)


class LightResidualRefineBlock(nn.Module):
    """Standard residual refinement block for low-resolution stages (up1/up2/up3)"""
    def __init__(self, channels, bias=False, act_type="silu"):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                      padding_mode='reflect', groups=channels, bias=bias),
            nn.Conv2d(channels, channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(channels, affine=True),
            build_act(act_type),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                      padding_mode='reflect', groups=channels, bias=bias),
            nn.Conv2d(channels, channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(channels, affine=True)
        )
        self.act = build_act(act_type)

    def forward(self, x):
        return self.act(self.conv_block(x) + x)


class LightResidualRefineBlock_Tiny(nn.Module):
    """
    Ultra-light refinement block for highest-resolution stage up4
    Original: 2 DSConv + 2 BN layers
    Optimized: 1 DSConv + 1 BN layer
    Computational cost reduced by ~50%
    """
    def __init__(self, channels, bias=False, act_type="silu"):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                      padding_mode='reflect', groups=channels, bias=bias),
            nn.Conv2d(channels, channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(channels, affine=True),
            build_act(act_type),
        )

    def forward(self, x):
        return self.conv(x) + x


class LightFusionConv(nn.Module):
    def __init__(self, cat_channels, mid_channels,
                 shuffle_channels, bias=False, act_type="silu"):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cat_channels, mid_channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(mid_channels, eps=1e-6),
            build_act(act_type),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3,
                      padding=1, padding_mode='reflect',
                      groups=mid_channels, bias=bias),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(mid_channels, eps=1e-6),
            build_act(act_type),
            nn.Conv2d(mid_channels, shuffle_channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(shuffle_channels, eps=1e-6),
            build_act(act_type),
        )

    def forward(self, x):
        return self.conv(x)


class LightChannelAdjust(nn.Module):
    def __init__(self, in_channels, out_channels,
                 bias=False, act_type="silu"):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3,
                      padding=1, padding_mode='reflect',
                      groups=in_channels, bias=bias),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=bias),
            nn.InstanceNorm2d(in_channels, eps=1e-6, affine=True),
            build_act(act_type),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias),
            nn.InstanceNorm2d(out_channels, eps=1e-6, affine=True),
            build_act(act_type),
        )

    def forward(self, x):
        return self.conv(x)


class LightChannelAttn(nn.Module):
    def __init__(self, channels, bias=False, act_type="silu"):
        super().__init__()
        r = max(channels // 8, 4)
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, r, kernel_size=1, bias=bias),
            build_act(act_type),
            nn.Conv2d(r, channels, kernel_size=1, bias=bias),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attn(x)


class Fusion_Up(nn.Module):
    def __init__(self, in_channels, out_channels,
                 scale_factor=2, bias=False, act_type="silu",
                 tiny_refine=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale_factor = scale_factor
        self.shuffle_in_channels = out_channels * (scale_factor ** 2)

        # Concatenate down feature (in_channels) and fused low-high feature (in_channels)
        self.fusion_conv = LightFusionConv(
            cat_channels=in_channels * 2,
            mid_channels=in_channels,
            shuffle_channels=self.shuffle_in_channels,
            bias=bias, act_type=act_type
        )
        self.channel_attn = LightChannelAttn(
            self.shuffle_in_channels, bias=bias, act_type=act_type
        )
        self.pixel_attn = LightPixelAttention(self.shuffle_in_channels, k_size=3)
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)

        if tiny_refine:
            self.refine_block = LightResidualRefineBlock_Tiny(out_channels, bias=bias, act_type=act_type)
        else:
            self.refine_block = LightResidualRefineBlock(out_channels, bias=bias, act_type=act_type)

    def forward(self, x_down, x_prev_lf, x_pre_hf):
        x_fused = x_prev_lf + x_pre_hf
        x_concat = torch.cat([x_down, x_fused], dim=1)
        x_strengthened = self.fusion_conv(x_concat)
        x_attended = self.channel_attn(x_strengthened)
        x_attended = self.pixel_attn(x_attended)
        x_up = self.pixel_shuffle(x_attended)
        return self.refine_block(x_up)


class Fusion_Up_L(nn.Module):
    """
    Fusion and upsampling block only for low-frequency + high-frequency feature maps
    Applied to up1 (bottom stage with minimal resolution)
    """
    def __init__(self, in_channels, out_channels,
                 scale_factor=2, bias=False, act_type="silu",
                 tiny_refine=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale_factor = scale_factor
        self.shuffle_in_channels = out_channels * (scale_factor ** 2)

        self.fusion_conv = LightFusionConv(
            cat_channels=in_channels,
            mid_channels=in_channels,
            shuffle_channels=self.shuffle_in_channels,
            bias=bias, act_type=act_type
        )
        self.channel_attn = LightChannelAttn(
            self.shuffle_in_channels, bias=bias, act_type=act_type
        )
        self.pixel_attn = LightPixelAttention(self.shuffle_in_channels, k_size=3)
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)

        if tiny_refine:
            self.refine_block = LightResidualRefineBlock_Tiny(out_channels, bias=bias, act_type=act_type)
        else:
            self.refine_block = LightResidualRefineBlock(out_channels, bias=bias, act_type=act_type)

    def forward(self, x_prev_lf, x_pre_hf):
        x_fused = x_prev_lf + x_pre_hf
        x_strengthened = self.fusion_conv(x_fused)
        x_attended = self.channel_attn(x_strengthened)
        x_attended = self.pixel_attn(x_attended)
        x_up = self.pixel_shuffle(x_attended)
        return self.refine_block(x_up)