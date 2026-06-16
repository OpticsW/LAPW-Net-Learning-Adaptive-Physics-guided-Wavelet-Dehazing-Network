import torch
from torch import nn
import numpy as np
from act_utils import build_act


class DSConv(nn.Module):
    """
    Depthwise separable convolution block with configurable normalization and activation
    Args:
        in_channels: input feature channels
        out_channels: output feature channels
        act_type: activation function type, passed to build_act
        use_norm: whether to insert normalization layer
        norm_type: normalization option, available: bn / in / none
    """
    def __init__(self, in_channels, out_channels,
                 act_type='relu',
                 use_norm=True,
                 norm_type='bn'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        layers = [
            # Depthwise convolution
            nn.Conv2d(in_channels, in_channels,
                      kernel_size=3, padding=1,
                      padding_mode='reflect',
                      groups=in_channels, bias=False),
            # Pointwise convolution
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=1, bias=False),
        ]

        # Add specified normalization layer if enabled
        if use_norm:
            if norm_type == 'bn':
                layers.append(
                    nn.BatchNorm2d(out_channels,
                                   eps=1e-6, affine=True))
            elif norm_type == 'in':
                layers.append(
                    nn.InstanceNorm2d(out_channels,
                                      eps=1e-6, affine=True))
            # Skip normalization when norm_type = 'none'

        layers.append(build_act(act_type))
        self.conv1 = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv1(x)