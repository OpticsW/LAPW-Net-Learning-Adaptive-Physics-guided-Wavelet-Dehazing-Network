import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from SSIM_method import SSIM


def dwt_init(x):
    """Wavelet transform, reflect padding to handle odd input resolution and preserve boundary details"""
    B, C, H, W = x.shape
    pad_h = (2 - H % 2) % 2
    pad_w = (2 - W % 2) % 2

    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

    x01 = x[:, :, 0::2, :] / 2.0
    x02 = x[:, :, 1::2, :] / 2.0
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]

    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4
    return x_LL, x_HL, x_LH, x_HH


def wavelet_loss(pred, target, charbonnier_eps=1e-3):
    """Adaptive wavelet loss: dynamically adjust high-frequency subband weight based on target edge density"""
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("pred and target must be torch.Tensor instances")
    pred = pred.to(target.device)

    pred_LL, pred_HL, pred_LH, pred_HH = dwt_init(pred)
    target_LL, target_HL, target_LH, target_HH = dwt_init(target)

    # Extract edge density from ground truth using Sobel kernel
    target_gray = torch.mean(target, dim=1, keepdim=True)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=target.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=target.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    edge_x = F.conv2d(target_gray, sobel_x, padding=1)
    edge_y = F.conv2d(target_gray, sobel_y, padding=1)
    edge_density = torch.mean(torch.sqrt(edge_x ** 2 + edge_y ** 2))
    edge_weight = torch.clamp(edge_density * 2, 1.0, 1.5)

    def _charbonnier_loss(pred_map, target_map):
        diff = pred_map - target_map
        loss = torch.sqrt(diff ** 2 + charbonnier_eps ** 2)
        return loss.mean()

    loss = (
        _charbonnier_loss(pred_LL, target_LL)
        + edge_weight * _charbonnier_loss(pred_HL, target_HL)
        + edge_weight * _charbonnier_loss(pred_LH, target_LH)
        + edge_weight * _charbonnier_loss(pred_HH, target_HH)
    )
    return loss


class CombinedLoss(nn.Module):
    """Compound loss module integrating multiple loss functions with optional automatic weight normalization"""
    def __init__(self, alpha=0.15, beta=0.2, gamma=0, delta=0, epsilon=0, zeta=0,
                 num_channels=3, input_range="[0,1]", loss_clip_value=1e4,
                 edge_weight=5.0, device='cuda', charbonnier_eps=1e-3,
                 print_at_epoch_start=True, auto_normalize=False):
        super().__init__()

        self.raw_weights = {
            "alpha": alpha,    # Charbonnier loss
            "beta": beta,      # SSIM loss
            "gamma": gamma,    # FFT frequency loss
            "delta": delta,    # Wavelet multi-scale loss
        }

        weight_sum = sum(max(w, 0.0) for w in self.raw_weights.values())
        if weight_sum < 1e-12:
            raise ValueError("All loss weights cannot be zero; assign positive weight to at least one loss term")

        if auto_normalize:
            self.alpha = max(alpha, 0.0) / weight_sum
            self.beta = max(beta, 0.0) / weight_sum
            self.gamma = max(gamma, 0.0) / weight_sum
            self.delta = max(delta, 0.0) / weight_sum
            self.normalize_info = f"Auto-normalized, raw weight sum = {weight_sum:.6f}"
        else:
            self.alpha = max(alpha, 0.0)
            self.beta = max(beta, 0.0)
            self.gamma = max(gamma, 0.0)
            self.delta = max(delta, 0.0)
            self.normalize_info = f"No auto-normalization, current weight sum = {weight_sum:.6f}"

        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIM(window_size=11, size_average=True)

        self.charbonnier_eps = charbonnier_eps
        self.device = device
        self.num_channels = num_channels
        self.input_range = input_range
        self.loss_clip_value = loss_clip_value
        self.print_at_epoch_start = print_at_epoch_start
        self._should_print = False

        print(f"Loss weight initialization complete | {self.normalize_info}")
        print(f"Normalized weights: alpha={self.alpha:.6f}, beta={self.beta:.6f}, gamma={self.gamma:.6f}, delta={self.delta:.6f}")
        print(f"Sum of normalized weights: {self.alpha + self.beta + self.gamma + self.delta:.6f}")

    def _charbonnier_loss(self, pred, target):
        """Smooth L1 loss variant"""
        diff = pred - target
        loss = torch.sqrt(diff ** 2 + self.charbonnier_eps ** 2)
        return loss.mean()

    def _normalize_to_01(self, x):
        """Map input tensor into fixed [0,1] value range"""
        if self.input_range == "[-1,1]":
            return ((x + 1.0) / 2.0).clamp(0.0, 1.0)
        elif self.input_range == "[0,1]":
            return x.clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unsupported input range: {self.input_range}. Valid options: [-1,1] / [0,1]")

    def trigger_epoch_start_print(self):
        """Enable loss detail logging at the beginning of each epoch"""
        if self.print_at_epoch_start:
            self._should_print = True

    def forward(self, pred, target):
        if isinstance(pred, dict):
            pred = pred.get("out", pred)
        if isinstance(target, dict):
            target = target.get("out", target)

        pred = pred.to(self.device).float()
        target = target.to(self.device).float()
        assert pred.shape == target.shape, f"Shape mismatch: pred {pred.shape}, target {target.shape}"
        assert pred.dim() == 4, f"Prediction must be 4D tensor, got {pred.dim()}D"
        assert pred.shape[1] == self.num_channels, f"Channel mismatch: expected {self.num_channels}, got {pred.shape[1]}"

        pred_01 = self._normalize_to_01(pred)
        target_01 = self._normalize_to_01(target)

        # Charbonnier loss
        charbonnier_raw = self.l1_loss(pred, target) if self.alpha > 0 else torch.tensor(0.0, device=self.device)
        charbonnier_weighted = self.alpha * charbonnier_raw

        # SSIM loss
        ssim_raw = (1 - self.ssim_loss(pred_01, target_01)).clamp(min=0.0) if self.beta > 0 else torch.tensor(0.0, device=self.device)
        ssim_weighted = self.beta * ssim_raw

        # FFT frequency loss
        if self.gamma > 0:
            pred_fft = torch.fft.fft2(pred_01, dim=(-2, -1))
            target_fft = torch.fft.fft2(target_01, dim=(-2, -1))
            fft_raw = self.l1_loss(torch.abs(pred_fft), torch.abs(target_fft))
        else:
            fft_raw = torch.tensor(0.0, device=self.device)
        fft_weighted = self.gamma * fft_raw

        # Wavelet multi-scale loss
        wavelet_raw = wavelet_loss(pred_01, target_01, self.charbonnier_eps) if self.delta > 0 else torch.tensor(0.0, device=self.device)
        wavelet_weighted = self.delta * wavelet_raw

        total_loss = charbonnier_weighted + ssim_weighted + fft_weighted + wavelet_weighted
        total_loss_clipped = total_loss.clamp(min=0.0, max=self.loss_clip_value)

        if self.print_at_epoch_start and self._should_print:
            print("=" * 80)
            print(f"                 Full Loss Breakdown | {self.normalize_info}")
            print("=" * 80)
            print(f"1. Charbonnier Loss (α={self.alpha:.6f})")
            print(f"   Raw value: {charbonnier_raw.item():.6f} | Weighted value: {charbonnier_weighted.item():.6f}")
            print(f"2. SSIM Loss (β={self.beta:.6f})")
            print(f"   Raw value: {ssim_raw.item():.6f} | Weighted value: {ssim_weighted.item():.6f}")
            print(f"3. FFT Frequency Loss (γ={self.gamma:.6f})")
            print(f"   Raw value: {fft_raw.item():.6f} | Weighted value: {fft_weighted.item():.6f}")
            print(f"4. Wavelet Multi-Scale Loss (δ={self.delta:.6f})")
            print(f"   Raw value: {wavelet_raw.item():.6f} | Weighted value: {wavelet_weighted.item():.6f}")
            print(f"\nClipped Total Loss: {total_loss_clipped.item():.6f}")
            print("=" * 80)
            self._should_print = False

        return total_loss_clipped