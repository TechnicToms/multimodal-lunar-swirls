import torch
import torchvision


class PerceptualLoss(torch.nn.Module):
    def __init__(self, num_features_layer_vgg: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).eval()
        for param in self.vgg.parameters():
            param.requires_grad = False

        if num_features_layer_vgg < 1:
            raise ValueError("num_features_layer_vgg must be greater than 0")
        if num_features_layer_vgg > len(self.vgg.features):
            raise ValueError(f"num_features_layer_vgg must be less than or equal to {len(self.vgg.features)}")
        self.num_features_layer_vgg = num_features_layer_vgg
    
    @torch.no_grad()
    def forward(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        if c == 1:
            x = torch.stack([x[:, 0,...], x[:, 0,...], x[:, 0,...]], dim=1)
            x_hat = torch.stack([x_hat[:, 0,...], x_hat[:, 0,...], x_hat[:, 0,...]], dim=1)
        if c == 4:
            # TODO: Random mix of channels
            x = x[:, (0, 2, 3),...]
            x_hat = x_hat[:, (0, 2, 3),...]
        if c != 3 and c != 1 and c != 4:
            raise ValueError("Input tensor must have 1, 3 or 4 channels")

        vgg_features = self.vgg.features[:36].eval()  # Using features up to relu5_4
        x_features = vgg_features(x)
        x_hat_features = vgg_features(x_hat)
        return torch.nn.functional.mse_loss(x_features, x_hat_features)


if __name__ == '__main__':
    perceptual_loss = PerceptualLoss(num_features_layer_vgg=36)
    
    img_size = 96
    channels = 3    # 1 or 3

    x = torch.rand((1, channels, img_size, img_size))
    x_hat = torch.rand((1, channels, img_size, img_size))

    loss = perceptual_loss(x, x_hat)

    print("done!")
    