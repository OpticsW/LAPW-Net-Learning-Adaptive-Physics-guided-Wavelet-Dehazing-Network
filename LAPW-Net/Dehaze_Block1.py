# Dehaze_Block1.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from act_utils import build_act


class DSConv(nn.Module):
    """
    Depthwise Separable Convolution
    Support input range [0,1], activation configurable externally
    Parameter count reduced by approx k×k times (9x for 3×3 kernel)
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, bias=False):
        super().__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.net = nn.Sequential(
            nn.ReflectionPad2d(pad),
            # Depthwise conv: independent filter per channel
            nn.Conv2d(in_ch, in_ch, kernel_size, padding=0, dilation=dilation, groups=in_ch, bias=bias),
            # Pointwise conv: cross-channel feature fusion
            nn.Conv2d(in_ch, out_ch, 1, bias=bias),
        )

    def forward(self, x):
        return self.net(x)


class LightMultiScale(nn.Module):
    def __init__(self, in_ch, out_ch, act_type="silu"):
        super().__init__()
        mid = max(in_ch // 4, 1)

        # Original dilation: 1, 3, 5
        # Modified dilation: 1, 2, 4 → Larger receptive field with identical param count
        self.b1 = nn.Sequential(
            DSConv(in_ch, mid, 3, dilation=1),  # Local fine details
            nn.InstanceNorm2d(mid, eps=1e-6, affine=True),
            build_act(act_type)
        )
        self.b2 = nn.Sequential(
            DSConv(in_ch, mid, 3, dilation=2),
            nn.InstanceNorm2d(mid, eps=1e-6, affine=True),
            build_act(act_type)
        )
        self.b3 = nn.Sequential(
            DSConv(in_ch, mid, 3, dilation=4),
            nn.InstanceNorm2d(mid, eps=1e-6, affine=True),
            build_act(act_type)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 3, out_ch, 1, bias=False),
            nn.InstanceNorm2d(out_ch, eps=1e-6, affine=True),
            build_act(act_type)
        )

    def forward(self, x):
        """
        Input: x (B, in_ch, H, W)
        Output: (B, out_ch, H, W)
        """
        f1 = self.b1(x)
        f2 = self.b2(x)
        f3 = self.b3(x)
        return self.fuse(torch.cat([f1, f2, f3], dim=1))


class SpatialVaryingAtmLight(nn.Module):
    def __init__(self, channels, act_type="silu"):
        super().__init__()

        # Global base atmospheric light: Sigmoid ensures non-negative value
        self.global_A = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1, bias=True),
            nn.Sigmoid()  # A_base range [0,1]
        )

        # Local residual delta: Tanh outputs [-1,1] for intuitive positive/negative offset
        # Previous Sigmoid requires shifting by 0.5, less straightforward
        self.local_delta = nn.Sequential(
            DSConv(channels, channels, 3),
            nn.InstanceNorm2d(channels, eps=1e-6, affine=True),
            nn.Tanh()  # delta range [-1,1]
        )

        self.density = nn.Sequential(
            DSConv(channels, max(channels // 2, 1), 3, dilation=1),
            nn.InstanceNorm2d(max(channels // 2, 1), eps=1e-6, affine=True),
            build_act(act_type),
            nn.Conv2d(max(channels // 2, 1), 1, 1, bias=False),
            nn.Sigmoid()
        )

        # Reduced scale from 0.3 to 0.15 for slight spatial variation of haze light in remote sensing
        self.scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, feat):
        A_base = self.global_A(feat)
        delta = self.local_delta(feat)
        density = self.density(feat)

        # Controlled amplitude offset without extra shift term
        A = A_base + self.scale * delta * density
        A = torch.clamp(A, 0.0, 1.0)

        return A, density


class NonUniformDehaze(nn.Module):
    """
    Lightweight non-uniform dehaze block optimized for input range [0,1]

    Atmospheric scattering physical formula (self-consistent within [0,1] space):
      J(x) = (I(x) - A(x)) * W(x) + A(x)
      W(x) = 1/t(x) ∈ [1, w_max]

    Value range constraints:
      haze ∈ [0,1]  → Physical normalized brightness
      A    ∈ [0,1]  → Non-negative atmospheric light
      W    ∈ [1,20] → Reciprocal of transmission map
      J    ∈ [0,1]  → Clamped clean output
    """
    def __init__(self, in_channels, out_channels, act_type="silu"):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.t_min = 0.05
        self.w_max = 1.0 / self.t_min

        # Shared multi-scale feature extractor for atmospheric light & gain map
        self.feat_A = LightMultiScale(in_channels, in_channels, act_type)
        self.feat_W = LightMultiScale(in_channels, in_channels, act_type)

        # Spatial-variant atmospheric light estimator for [0,1] normalized input
        self.atm_light = SpatialVaryingAtmLight(in_channels, act_type)

        # Dehaze gain map W(x) prediction head
        self.W_head = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels, 1, bias=False),
            nn.InstanceNorm2d(in_channels, eps=1e-6, affine=True),
            build_act(act_type),
            DSConv(in_channels, in_channels, 3),
            nn.InstanceNorm2d(in_channels, eps=1e-6, affine=True),
        )

        # Residual refinement branch
        # Modified activation from Tanh to Sigmoid, residual constrained to [0,1]
        self.refine = nn.Sequential(
            DSConv(in_channels * 2, in_channels, 3),
            nn.InstanceNorm2d(in_channels, eps=1e-6, affine=True),
            build_act(act_type),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.refine_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, haze):
        """
        Inputs:
            x:    (B, 2*in_channels, H, W) upstream concatenated features
            haze: (B, in_channels,   H, W) hazy image normalized to [0,1]
        Output:
            recover: (B, out_channels, H, W) dehazed image in [0,1]
        """
        # Split dual branches for A and W estimation
        a_feat, w_feat = torch.split(x, self.in_channels, dim=1)

        # Multi-scale feature extraction
        a_ms = self.feat_A(a_feat)
        w_ms = self.feat_W(w_feat)

        # Predict spatially varying atmospheric light and haze density
        A, density = self.atm_light(a_ms)

        # Predict gain map W bounded [1, w_max]
        w_in = torch.cat([w_ms, density], dim=1)
        W_raw = self.W_head(w_in)
        W = torch.clamp(F.softplus(W_raw) + 1.0, 1.0, self.w_max)

        # Physical dehaze reconstruction with value clamping
        J_physics = (haze - A) * W + A
        J_physics = torch.clamp(J_physics, 0.0, 1.0)

        # Fine residual refinement
        residual = self.refine(torch.cat([J_physics, haze], dim=1))
        recover = J_physics + residual * self.refine_scale

        return torch.clamp(recover, 0.0, 1.0)


class NonUniformDehaze_SR(nn.Module):
    """
    Downsampling version of dehaze module with complete physical pipeline

    Pipeline strategy:
      ① Estimate A and W at 1/spatial_scale lower resolution
      ② Upsample predicted A & W back to original resolution
      ③ Apply physical scattering formula on full-resolution hazy input
      ④ Residual refinement runs on full resolution to preserve fine details

    Physical properties preserved:
      ✅ Spatial variation of A & W still modeled at reduced resolution
      ✅ Pixel-wise physical formula applied on original image resolution
      ✅ Detail refinement operates on full resolution feature map
    """
    def __init__(self, in_channels, out_channels, act_type="silu", spatial_scale=2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_scale = spatial_scale
        self.t_min = 0.05
        self.w_max = 1.0 / self.t_min

        # Physical estimation subnetworks (identical structure as original)
        self.feat_A = LightMultiScale(in_channels, in_channels, act_type)
        self.feat_W = LightMultiScale(in_channels, in_channels, act_type)
        self.atm_light = SpatialVaryingAtmLight(in_channels, act_type)

        self.W_head = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels, 1, bias=False),
            nn.InstanceNorm2d(in_channels, eps=1e-6, affine=True),
            build_act(act_type),
            DSConv(in_channels, in_channels, 3),
            nn.InstanceNorm2d(in_channels, eps=1e-6, affine=True),
        )

        # Refinement branch executed on full resolution for detail recovery
        self.refine = nn.Sequential(
            DSConv(in_channels * 2, in_channels, 3),
            nn.InstanceNorm2d(in_channels, eps=1e-6, affine=True),
            build_act(act_type),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.refine_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, haze):
        B, C2, H, W = x.shape
        H = int(H)
        W = int(W)
        s = self.spatial_scale

        # Downsample input feature and hazy image
        x_small = F.avg_pool2d(x, s)
        haze_small = F.avg_pool2d(haze, s)

        # Physical parameter estimation at low resolution
        a_feat, w_feat = torch.split(x_small, self.in_channels, dim=1)
        a_ms = self.feat_A(a_feat)
        w_ms = self.feat_W(w_feat)
        A, density = self.atm_light(a_ms)

        w_in = torch.cat([w_ms, density], dim=1)
        W_raw = self.W_head(w_in)
        W_map = torch.clamp(F.softplus(W_raw) + 1.0, 1.0, self.w_max)

        # Upsample atmospheric light and gain map to original size
        A = F.interpolate(A, size=(H, W), mode='bilinear', align_corners=False)
        W_map = F.interpolate(W_map, size=(H, W), mode='bilinear', align_corners=False)

        # Full resolution physical reconstruction
        J_physics = torch.clamp((haze - A) * W_map + A, 0.0, 1.0)

        # Full resolution residual refinement
        residual = self.refine(torch.cat([J_physics, haze], dim=1))
        recover = J_physics + residual * self.refine_scale

        return torch.clamp(recover, 0.0, 1.0)