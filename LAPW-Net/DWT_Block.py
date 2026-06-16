# DWT_Block.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from act_utils import build_act


class LearnableWaveletTransform(nn.Module):
    """Learnable wavelet transform, linear operation independent of value range"""
    def __init__(self, in_channels):
        super().__init__()
        self.alpha_ll = nn.Parameter(torch.ones(1, in_channels, 1, 1))
        self.alpha_hl = nn.Parameter(torch.ones(1, in_channels, 1, 1))
        self.alpha_lh = nn.Parameter(torch.ones(1, in_channels, 1, 1))
        self.alpha_hh = nn.Parameter(torch.ones(1, in_channels, 1, 1))

    def forward(self, x):
        _, _, H, W = x.shape
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        x01 = x[:, :, 0::2, :] / 2.0
        x02 = x[:, :, 1::2, :] / 2.0
        x1  = x01[:, :, :, 0::2]
        x2  = x02[:, :, :, 0::2]
        x3  = x01[:, :, :, 1::2]
        x4  = x02[:, :, :, 1::2]

        x_LL = self.alpha_ll * (x1 + x2 + x3 + x4)
        x_HL = self.alpha_hl * (-x1 - x2 + x3 + x4)
        x_LH = self.alpha_lh * (-x1 + x2 - x3 + x4)
        x_HH = self.alpha_hh * (x1 - x2 - x3 + x4)
        return x_LL, x_HL, x_LH, x_HH


class LightDirectionalHighFreq(nn.Module):
    """
    Ultra-light directional-aware high-frequency processing
    Note:
        High-frequency components (HL/LH/HH) naturally contain positive and negative values
        Output is linearly transformed via out_conv, value range controlled by subsequent normalization
    """
    def __init__(self, in_channels, out_channels, act_type="silu"):
        super().__init__()
        # Vertical high frequency (HL)
        self.hl_dw = nn.Sequential(
            nn.ReflectionPad2d((0, 0, 1, 1)),
            nn.Conv2d(in_channels, in_channels, kernel_size=(3, 1),
                      padding=0, groups=in_channels, bias=False)
        )
        # Horizontal high frequency (LH)
        self.lh_dw = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 0, 0)),
            nn.Conv2d(in_channels, in_channels, kernel_size=(1, 3),
                      padding=0, groups=in_channels, bias=False)
        )
        # Diagonal high frequency (HH)
        self.hh_dw = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3,
                      padding=0, groups=in_channels, bias=False)
        )
        # Direction attention weights
        self.dir_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * 3, 3, kernel_size=1, bias=True),
            nn.Softmax(dim=1)
        )
        self.out_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )

    def forward(self, x_HL, x_LH, x_HH):
        f_hl = self.hl_dw(x_HL)
        f_lh = self.lh_dw(x_LH)
        f_hh = self.hh_dw(x_HH)

        cat_feat = torch.cat([f_hl, f_lh, f_hh], dim=1)
        weights  = self.dir_attn(cat_feat)   # (B,3,1,1)

        out = (f_hl * weights[:, 0:1, :, :] +
               f_lh * weights[:, 1:2, :, :] +
               f_hh * weights[:, 2:3, :, :])
        return self.out_conv(out)


class LightFreqAdaptive(nn.Module):
    """
    Ultra-light frequency adaptive feature modulation
    Modification:
        Low-frequency excitation switched from Tanh to configurable act_type
        Silu/Sigmoid recommended for input normalized to [0,1]
        High-frequency excitation remains Sigmoid to guarantee non-negative gate weights
    """
    def __init__(self, channels, act_type="silu"):
        super().__init__()
        r = max(channels // 16, 4)

        self.shared_squeeze = nn.Conv2d(
            channels, r, kernel_size=1, bias=False
        )
        self.act = build_act(act_type)

        # Configurable activation for low-frequency excitation
        self.low_excite = nn.Sequential(
            nn.Conv2d(r, channels, kernel_size=1, bias=False),
            build_act(act_type)
        )
        # Sigmoid gate for high-frequency (output range [0,1])
        self.high_excite = nn.Sequential(
            nn.Conv2d(r, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x_low, x_high):
        # Residual enhancement for low-frequency feature
        low_s  = self.shared_squeeze(
            x_low.mean(dim=(-2, -1), keepdim=True)
        )
        low_g  = self.low_excite(self.act(low_s))
        x_low  = x_low + low_g

        # Multiplicative gating for high-frequency feature
        high_s  = self.shared_squeeze(
            x_high.mean(dim=(-2, -1), keepdim=True)
        )
        high_g  = self.high_excite(self.act(high_s))
        x_high  = x_high * (1.0 + high_g)

        return x_low, x_high


class DWT_Block(nn.Module):
    """
    Ultra-lightweight DWT Block optimized for input normalized to [0,1]
    Modifications:
      1. Low-frequency excitation of LightFreqAdaptive uses configurable act_type instead of Tanh
      2. Pass unified act_type to LightDirectionalHighFreq
      3. InstanceNorm reserved for spatial convolution, effective for [0,1] input range
      4. All activation functions controlled by single act_type argument

    Input:
        x       (B, in_channels,  H,   W)  value range ∈ [0,1]
    Output:
        x2_low  (B, out_channels, H/2, W/2)
        x2_high (B, out_channels, H/2, W/2)
    """
    def __init__(self, in_channels, out_channels,
                 sampling=2, act_type="silu"):
        super().__init__()

        self.learnable_dwt  = LearnableWaveletTransform(in_channels)
        self.dir_high_freq  = LightDirectionalHighFreq(
            in_channels, out_channels, act_type=act_type
        )
        self.conv1x1_low    = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, padding=0
        )
        self.freq_adaptive  = LightFreqAdaptive(
            out_channels, act_type=act_type
        )

        # Spatial branch: strided conv downsampling + InstanceNorm
        self.pad_spatial    = nn.ReflectionPad2d(1)
        self.spatial_conv   = nn.Sequential(
            nn.Conv2d(in_channels, out_channels,
                      stride=sampling, kernel_size=3, padding=0),
            nn.InstanceNorm2d(out_channels, eps=1e-6, affine=True)
        )

    def forward(self, x):
        # Spatial downsampling branch
        x1 = self.pad_spatial(x)
        x1 = self.spatial_conv(x1)

        # Learnable wavelet decomposition
        x_LL, x_HL, x_LH, x_HH = self.learnable_dwt(x)

        # Channel projection for low-frequency component
        x2_low  = self.conv1x1_low(x_LL)

        # Direction-aware high-frequency feature extraction
        x2_high = self.dir_high_freq(x_HL, x_LH, x_HH)

        # Resize alignment to handle odd input resolution
        if x1.shape[-2:] != x2_low.shape[-2:]:
            x1 = F.interpolate(
                x1, size=x2_low.shape[-2:],
                mode='bilinear', align_corners=False
            )

        # Frequency adaptive modulation
        x2_low, x2_high = self.freq_adaptive(x2_low, x2_high)

        # Fuse spatial branch feature into low-frequency map
        x2_low = x2_low + x1

        return x2_low, x2_high