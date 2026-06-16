import torch
from torch import nn
from Batchnorm2d import ForceFloat32BatchNorm2d as BatchNorm2d


def doubleConv(in_channels, out_channels, mid_channels=None):
    """
    Double stacked 3x3 convolution block with reflection padding, BN and SiLU activation
    """
    if mid_channels is None:
        mid_channels = out_channels
    layers = []
    # First conv stage
    layers.append(nn.ReflectionPad2d(1))
    layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=0, bias=False))
    layers.append(BatchNorm2d(mid_channels, affine=True))
    layers.append(nn.SiLU(inplace=True))
    # Second conv stage
    layers.append(nn.ReflectionPad2d(1))
    layers.append(nn.Conv2d(mid_channels, out_channels, kernel_size=3, stride=1, padding=0, bias=False))
    layers.append(BatchNorm2d(out_channels, affine=True))
    layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers)


def SimpleConv(in_channels, out_channels, mid_channels=None):
    """
    Single lightweight 3x3 convolution layer with reflection padding
    (InstanceNorm and ReLU layers commented out for optional use)
    """
    if mid_channels is None:
        mid_channels = out_channels
    layers = []
    layers.append(nn.ReflectionPad2d(1))
    layers.append(nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=0, bias=False))
    # layers.append(nn.InstanceNorm2d(mid_channels))
    # layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)