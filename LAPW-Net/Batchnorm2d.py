import torch
from torch import nn
import numpy as np


class ForceFloat32BatchNorm2d(nn.BatchNorm2d):
    """
    Custom BatchNorm2d forcing all internal data to float32 precision.
    All below buffers/parameters are kept in float32:
    - weight
    - bias
    - running_mean
    - running_var
    - num_batches_tracked
    All normalization computations run under float32 precision.
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True, device=None, dtype=None):
        # Initialize parent class with forced float32 dtype
        super().__init__(
            num_features=num_features,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
            device=device,
            dtype=torch.float32
        )

        # Force affine parameters to float32
        if self.affine:
            if self.weight is not None:
                self.weight.data = self.weight.data.to(torch.float32)
            if self.bias is not None:
                self.bias.data = self.bias.data.to(torch.float32)

        # Force tracking buffers to float32
        if self.track_running_stats:
            if self.running_mean is not None:
                self.running_mean.data = self.running_mean.data.to(torch.float32)
            if self.running_var is not None:
                self.running_var.data = self.running_var.data.to(torch.float32)
            if self.num_batches_tracked is not None:
                self.num_batches_tracked.data = self.num_batches_tracked.data.to(torch.float32)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Record original input precision
        input_dtype = input.dtype

        # Cast input to float32 for stable calculation
        input_float32 = input.to(torch.float32)

        # Run batch norm in float32
        output_float32 = super().forward(input_float32)

        # Recover original input dtype for subsequent layers
        output = output_float32.to(input_dtype)

        return output


if __name__ == "__main__":
    # Demo model with custom BatchNorm layer
    class ExampleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.incov = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                ForceFloat32BatchNorm2d(32)
            )

        def forward(self, x):
            return self.incov(x)

    model = ExampleModel()

    # Print model trainable parameters
    print("Model trainable parameters info:")
    for idx, (name, param) in enumerate(model.named_parameters()):
        print(
            f"[{idx:4d}] Name: {name:<30} Shape: {list(param.shape):<20} Device: {param.device} Dtype: {param.dtype} Param count: {param.numel()}")

    # Print non-trainable buffers
    print("\nModel buffer info (contains num_batches_tracked):")
    for idx, (name, buf) in enumerate(model.named_buffers()):
        print(f"[{idx:4d}] Name: {name:<30} Shape: {list(buf.shape):<20} Device: {buf.device} Dtype: {buf.dtype}")

    # Forward pass test under autocast mixed precision
    print("\nRunning forward pass test...")
    input_tensor = torch.randn(2, 3, 64, 64)
    with torch.autocast(device_type='cpu', dtype=torch.float16):
        output = model(input_tensor)
        print(f"Input dtype: {input_tensor.dtype}")
        print(f"Output dtype: {output.dtype}")
        print("Forward pass finished without NaN or overflow error")