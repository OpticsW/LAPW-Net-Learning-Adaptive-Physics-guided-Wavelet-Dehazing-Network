import torch
import torch.nn.functional as F
from math import exp


def gaussian(window_size, sigma):
    """Generate 1D Gaussian kernel vector"""
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel=1, device=None, dtype=torch.float32):
    """
    Create 2D Gaussian blur kernel, support custom device and data type for mixed precision training
    """
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window.to(device=device, dtype=dtype)


def ssim(img1, img2, window_size=11, window=None, size_average=True, full=False, val_range=None, eps=1e-8):
    """
    Calculate Structural Similarity Index Measure (SSIM)
    Optimizations:
        1. Add epsilon term to avoid division by zero
        2. Clamp variance to non-negative values for numerical stability
        3. Compatible with mixed precision training
    """
    # Automatically determine pixel value range
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255.0
        else:
            max_val = 1.0 if torch.min(img1) >= 0 else 2.0
        min_val = -1.0 if torch.min(img1) < -0.5 else 0.0
        L = max_val - min_val
    else:
        L = val_range

    padd = window_size // 2
    _, channel, height, width = img1.size()

    # Initialize or synchronize kernel device & dtype with input images
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel, device=img1.device, dtype=img1.dtype)
    else:
        window = window.to(device=img1.device, dtype=img1.dtype)

    # Compute local means via Gaussian convolution
    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    # Compute local variances and covariance
    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2

    # Prevent negative variance caused by numerical noise
    sigma1_sq = torch.clamp(sigma1_sq, min=0.0)
    sigma2_sq = torch.clamp(sigma2_sq, min=0.0)

    # Fixed SSIM constants based on dynamic value range L
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2

    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2 + eps)

    # Restrict SSIM map to valid [0, 1] interval
    ssim_map = torch.clamp(numerator / denominator, min=0.0, max=1.0)

    # Aggregate results
    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(dim=[1, 2, 3])

    if full:
        return ret, sigma12.mean()
    return ret


class SSIM(torch.nn.Module):
    """SSIM loss module compatible with mixed precision training"""
    def __init__(self, window_size=11, size_average=True, val_range=None, eps=1e-8):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range
        self.eps = eps
        self.channel = 1
        self.window = None

    def forward(self, img1, img2):
        _, channel, _, _ = img1.size()

        # Recreate kernel if channel count, device or dtype mismatches
        if (self.window is None) or (channel != self.channel) or \
                (self.window.device != img1.device) or (self.window.dtype != img1.dtype):
            self.window = create_window(
                self.window_size,
                channel=channel,
                device=img1.device,
                dtype=img1.dtype
            )
            self.channel = channel

        return ssim(
            img1, img2,
            window=self.window,
            window_size=self.window_size,
            size_average=self.size_average,
            val_range=self.val_range,
            eps=self.eps
        )