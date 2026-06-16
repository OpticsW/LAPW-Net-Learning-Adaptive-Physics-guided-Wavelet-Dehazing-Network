# HFP_Block.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from act_utils import build_act


class LightweightPixelAttention(nn.Module):
    """
    Lightweight pixel attention implemented via depthwise separable convolution
    Agnostic to input value range, gating weights constrained to [0,1] by Sigmoid
    """
    def __init__(self, channels, k_size=3):
        super().__init__()
        pad = k_size // 2
        self.attn = nn.Sequential(
            nn.ReflectionPad2d(pad),
            nn.Conv2d(channels, channels, kernel_size=k_size,
                      padding=0, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.Sigmoid()  # Gate weight range [0,1]
        )

    def forward(self, x):
        return x * self.attn(x)


class HFP(nn.Module):
    """
    High Frequency Processing Block optimized for input normalized to [0,1]

    Modifications:
      1. Replace hard-coded SiLU with configurable build_act(act_type)
      2. channel_scale initialized to 0.2, stable for [0,1] normalized input
      3. InstanceNorm remains effective for zero-mean normalization on [0,1] data

    Value range flow:
      Input x ∈ [0,1] → high-frequency residual with positive/negative values
      → InstanceNorm normalization → activation function
      → pixel attention gating → scaled residual connection → output constrained near [0,1]
    """
    def __init__(self, in_channels, out_channels=None,
                 k_size=3, bias=False, act_type="silu"):
        super().__init__()
        self.out_channels = out_channels if out_channels is not None else in_channels
        assert in_channels > 0 and self.out_channels > 0

        # Multi-scale depthwise convolution for high-frequency feature extraction
        self.dw_conv1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3,
                      padding=0, groups=in_channels, bias=bias)
        )
        self.dw_conv2 = nn.Sequential(
            nn.ReflectionPad2d(2),
            nn.Conv2d(in_channels, in_channels, kernel_size=5,
                      padding=0, groups=in_channels, bias=bias)
        )
        self.fuse_conv = nn.Conv2d(
            2 * in_channels, in_channels, kernel_size=1, bias=bias
        )

        # High-frequency residual normalization + configurable activation
        self.insnorm = nn.InstanceNorm2d(in_channels, affine=True, eps=1e-6)
        self.act = build_act(act_type)

        # Lightweight pixel attention module
        self.attention = LightweightPixelAttention(in_channels, k_size=k_size)

        # Channel-wise learnable scaling factor initialized to 0.2
        self.channel_scale = nn.Parameter(
            torch.full((1, in_channels, 1, 1), 0.2), requires_grad=True
        )

        # Output channel projection, only activated when input/output channels mismatch
        self.out_proj = nn.Conv2d(
            in_channels, self.out_channels, kernel_size=1, bias=bias
        ) if in_channels != self.out_channels else nn.Identity()

    def forward(self, x):
        """
        Input:  x (B, in_channels, H, W) normalized to range [0,1]
        Output: (B, out_channels, H, W) processed feature map
        """
        residual = x

        # Multi-scale depthwise feature extraction & fusion
        x1 = self.dw_conv1(x)
        x2 = self.dw_conv2(x)
        x_fused = self.fuse_conv(torch.cat([x1, x2], dim=1))

        # Generate high-frequency residual with positive/negative values
        x_high = x_fused - residual
        x_high = self.act(self.insnorm(x_high))

        # Pixel attention weighting
        x_high = self.attention(x_high)

        # Channel scaling + residual shortcut connection
        x_out = x_high * self.channel_scale + residual

        # Adjust output channel dimension
        x_out = self.out_proj(x_out)

        return x_out