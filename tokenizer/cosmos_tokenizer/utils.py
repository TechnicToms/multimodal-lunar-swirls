# Adapted from: https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/modules/utils.py
import torch


def Normalize(in_channels: int, num_groups: int=32) -> torch.nn.GroupNorm:
    """Creates a group normalization layer.

    Args:
        in_channels (int): Number of input channels.
        num_groups (int, optional): Number of groups. Defaults to 32.

    Returns:
        torch.nn.GroupNorm: Group normalization layer.
    """
    return torch.nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)


def nonlinearity(x: torch.Tensor) -> torch.Tensor:
    """Computes `x * sigmoid(x)` element-wise.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Output tensor.
    """
    return x * torch.sigmoid(x)