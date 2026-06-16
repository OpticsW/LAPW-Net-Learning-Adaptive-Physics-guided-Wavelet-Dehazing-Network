# act_utils.py
import torch.nn as nn


def build_act(act_type="silu", inplace=True, negative_slope=0.1):
    """
    Activation function factory

    Supported types:
      relu        → ReLU          Fast, suitable for hidden layers
      gelu        → GELU          Widely used in Transformer
      silu        → SiLU/Swish    Smooth, balanced performance (default)
      leaky_relu  → LeakyReLU     Avoid dead negative neurons
      identity    → Identity     No activation transformation
      mish        → Mish          Smooth but computationally slower
      sigmoid     → Sigmoid       Output range [0,1], for gate control
      tanh        → Tanh          Output range [-1,1]

    Args:
        act_type (str): Activation function name (case-insensitive)
        inplace (bool): In-place operation to save GPU memory, default True
        negative_slope (float): Negative slope for LeakyReLU, default 0.1

    Returns:
        nn.Module: Initialized activation module
    """
    act_type = act_type.lower()
    if act_type == "relu":
        return nn.ReLU(inplace=inplace)
    elif act_type == "gelu":
        return nn.GELU()
    elif act_type == "silu":
        return nn.SiLU(inplace=inplace)
    elif act_type == "leaky_relu":
        return nn.LeakyReLU(negative_slope=negative_slope, inplace=inplace)
    elif act_type == "identity":
        return nn.Identity()
    elif act_type == "mish":
        return nn.Mish(inplace=inplace)
    elif act_type == "sigmoid":
        return nn.Sigmoid()
    elif act_type == "tanh":
        return nn.Tanh()
    else:
        raise ValueError(
            f"Unsupported activation: '{act_type}', "
            f"Available: relu/gelu/silu/leaky_relu/identity/mish/sigmoid/tanh"
        )