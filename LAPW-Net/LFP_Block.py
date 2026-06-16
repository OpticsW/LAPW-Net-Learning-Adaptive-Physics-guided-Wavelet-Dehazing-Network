# LFP_Block.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from Dehaze_Block1 import NonUniformDehaze, NonUniformDehaze_SR
from DoubleConv_Block import *
import Attention_Block
from act_utils import build_act


class FEAB(nn.Module):
    """
    Standard FEAB with Attention_Block
    Applied to low-resolution stages lfp3/lfp4 where attention overhead is acceptable
    """
    def __init__(self, in_channels=32, out_channels=32,
                 k_size=3, bias=False, act_type="silu"):
        super().__init__()
        assert k_size % 2 == 1

        self.pad_base = nn.ReflectionPad2d(padding=k_size // 2)
        self.conv_base = nn.Conv2d(
            in_channels, out_channels, k_size,
            stride=1, padding=0, bias=bias
        )
        self.act = build_act(act_type)
        self.attn = Attention_Block.Attn_Block(
            channel=out_channels, k_size=k_size
        )
        self.conv_fuse = nn.Conv2d(
            2 * out_channels, out_channels,
            kernel_size=1, stride=1, padding=0, bias=bias
        )
        self.norm_residual = nn.InstanceNorm2d(
            in_channels, eps=1e-6, affine=True
        )
        self.conv_residual_adjust = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, bias=bias
        ) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        residual = self.conv_residual_adjust(self.norm_residual(x))
        x_main = self.act(self.conv_base(self.pad_base(x)))
        x_main = self.conv_fuse(self.attn(x_main))
        return x_main + residual


class FEAB_Light(nn.Module):
    """
    Lightweight FEAB without Attention_Block
    Applied to high-resolution stages lfp1/lfp2

    Reserved modules: feature enhancement + residual shortcut to preserve representation ability
    Removed module: Attention_Block (excessive computational cost at 256×256 resolution)
    Speed gain: ~60% faster than standard FEAB
    """
    def __init__(self, in_channels=32, out_channels=32,
                 k_size=3, bias=False, act_type="silu"):
        super().__init__()

        self.conv = nn.Sequential(
            # Main branch standard convolution
            nn.Conv2d(in_channels, out_channels, k_size,
                      padding=k_size // 2,
                      padding_mode='reflect', bias=bias),
            nn.InstanceNorm2d(out_channels, eps=1e-6, affine=True),
            build_act(act_type),
            # Depthwise separable convolution for further feature extraction
            nn.Conv2d(out_channels, out_channels, k_size,
                      padding=k_size // 2,
                      padding_mode='reflect',
                      groups=out_channels, bias=bias),
            nn.Conv2d(out_channels, out_channels, 1, bias=bias),
            nn.InstanceNorm2d(out_channels, eps=1e-6, affine=True),
        )
        self.act = build_act(act_type)
        self.shortcut = nn.Conv2d(
            in_channels, out_channels, 1, bias=bias
        ) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))


class LFP(nn.Module):
    """
    Low Frequency Processing Block

    New configurable parameters:
      light_feab   : Toggle lightweight FEAB for high-resolution stages
      dehaze_scale : Spatial downsampling ratio for physical haze estimation
                     =1 full resolution (low-resolution stages)
                     =2 half resolution estimation (high-resolution stages)
                     Physical scattering formula still applied on full resolution with negligible precision loss
    """
    def __init__(self, in_channels=32, out_channels=32,
                 k_size=3, bias=False, feab_num=1,
                 use_global_residual=False,
                 act_type="silu",
                 light_feab=False,
                 dehaze_scale=1):
        super().__init__()
        assert feab_num >= 1
        assert k_size % 2 == 1
        assert in_channels > 0 and out_channels > 0
        assert dehaze_scale in (1, 2, 4)

        # Select FEAB variant based on config flag
        feab_cls = FEAB_Light if light_feab else FEAB

        self.feab_blocks = nn.ModuleList([
            feab_cls(
                in_channels=in_channels,
                out_channels=in_channels,
                k_size=k_size, bias=bias,
                act_type=act_type
            ) for _ in range(feab_num)
        ])

        self.pad_expand = nn.ReflectionPad2d(padding=k_size // 2)
        self.conv_expand = nn.Conv2d(
            in_channels, 2 * in_channels,
            kernel_size=k_size, stride=1, padding=0, bias=bias
        )

        # Select downsampled or full-resolution dehaze module by scale factor
        if dehaze_scale > 1:
            self.dehaze = NonUniformDehaze_SR(
                in_channels=in_channels,
                out_channels=in_channels,
                act_type=act_type,
                spatial_scale=dehaze_scale
            )
        else:
            self.dehaze = NonUniformDehaze(
                in_channels=in_channels,
                out_channels=in_channels,
                act_type=act_type
            )

        self.pad_final = nn.ReflectionPad2d(1)
        self.conv_final = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=1, padding=0, bias=False
        )

        self.use_global_residual = use_global_residual
        self.conv_global_residual = nn.Conv2d(
            in_channels, out_channels, 1, bias=bias
        ) if (use_global_residual and in_channels != out_channels) else nn.Identity()

    def forward(self, x):
        global_residual = self.conv_global_residual(x) if self.use_global_residual else 0.0

        # 1. Feature enhancement via stacked FEAB blocks
        x_feab = x
        for feab in self.feab_blocks:
            x_feab = feab(x_feab)

        # 2. Channel expansion
        x_expand = self.pad_expand(x_feab)
        x_expand = self.conv_expand(x_expand)

        # 3. Physical dehazing pipeline
        x_dehaze = self.dehaze(x_expand, x)

        # 4. Final projection convolution
        x_out = self.pad_final(x_dehaze)
        x_out = self.conv_final(x_out)

        if self.use_global_residual:
            x_out = x_out + global_residual

        return x_out