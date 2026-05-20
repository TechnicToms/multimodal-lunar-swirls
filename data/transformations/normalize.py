from typing import Any
import torch


class MinMaxScaler(object):
    def __init__(self, scale2max: float=1.0) -> None:
        """Min-Max Scaler. Scales the input to the range: `[0, scale2max]`

        Args:
            scale2max (float, optional): Maximum to scale to. Defaults to 1.0.
        """
        self.scale2max = scale2max
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # (N, C, H, W) format
        if len(x.shape) == 4:
            minimum_values = torch.amin(x, dim=(1, 2, 3), keepdim=True)
            maximum_values = torch.amax(x, dim=(1, 2, 3), keepdim=True)
            difference = maximum_values - minimum_values
            return self.scale2max * (x - minimum_values) / difference
        # (C, H, W) format
        minimum_values = torch.amin(x, keepdim=True)
        maximum_values = torch.amax(x, keepdim=True)
        difference = maximum_values - minimum_values
        return self.scale2max * (x - minimum_values) / difference
    
    
class MeanScaler(object):
    def __init__(self) -> None:
        super().__init__()
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x - torch.mean(x)
    
    
if __name__ == "__main__":
    batch = torch.rand(32, 1, 224, 224)
    scaler = MinMaxScaler()
    
    out = scaler(batch)