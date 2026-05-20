import torch

from collections import OrderedDict
from functools import partial

from .VectorQuantizer import VectorQuantizer

import math

from typing import Tuple, Dict, List, Optional, Callable


class MLP(torch.nn.Sequential):
    """This block implements the multi-layer perceptron (MLP) module.
    """
    def __init__(self, in_channels: int, hidden_channels: List[int], norm_layer: Optional[Callable[..., torch.nn.Module]] = None, activation_layer: Optional[Callable[..., torch.nn.Module]] = torch.nn.ReLU,
                 inplace: Optional[bool] = None, bias: bool = True, dropout: float = 0.0):
        """This block implements the multi-layer perceptron (MLP) module.

        Args:
            in_channels (int):  Number of channels of the input
            hidden_channels (List[int]): List of the hidden channel dimensions
            norm_layer (Optional[Callable[..., torch.nn.Module]], optional): Norm layer that will be stacked on top of the linear layer. If ``None`` this layer won't be used. Defaults to ``None``. 
            activation_layer (Optional[Callable[..., torch.nn.Module]], optional): Activation function which will be stacked on top of the normalization layer (if not None), otherwise on top of the linear layer. If ``None`` this layer won't be used. Defaults to ``torch.nn.ReLU``.
            inplace (Optional[bool], optional): Parameter for the activation layer, which can optionally do the operation in-place. Default is ``None``, which uses the respective default values of the ``activation_layer`` and Dropout layer.
            bias (bool, optional): Whether to use bias in the linear layer. Defaults to True.
            dropout (float, optional): The probability for the dropout layer. Defaults to 0.0.
        """
        # The addition of `norm_layer` is inspired from the implementation of TorchMultimodal:
        # https://github.com/facebookresearch/multimodal/blob/5dec8a/torchmultimodal/modules/layers/mlp.py
        params = {} if inplace is None else {"inplace": inplace}

        layers = []
        in_dim = in_channels
        for hidden_dim in hidden_channels[:-1]:
            layers.append(torch.nn.Linear(in_dim, hidden_dim, bias=bias))
            if norm_layer is not None:
                layers.append(norm_layer(hidden_dim))
            layers.append(activation_layer(**params))
            layers.append(torch.nn.Dropout(dropout, **params))
            in_dim = hidden_dim

        layers.append(torch.nn.Linear(in_dim, hidden_channels[-1], bias=bias))
        layers.append(torch.nn.Dropout(dropout, **params))

        super().__init__(*layers)


class MLPBlock(MLP):
    """Transformer MLP block."""

    _version = 2

    def __init__(self, in_dim: int, mlp_dim: int, dropout: float):
        """Transformer MPL block

        Args:
            in_dim (int): Input dimension.
            mlp_dim (int): Multi-Layer-Perceptron dimension.
            dropout (float): Dropout percentage.
        """
        super().__init__(in_dim, [mlp_dim, in_dim], activation_layer=torch.nn.GELU, inplace=None, dropout=dropout)

        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.normal_(m.bias, std=1e-6)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        version = local_metadata.get("version", None)

        if version is None or version < 2:
            # Replacing legacy MLPBlock with MLP. See https://github.com/pytorch/vision/pull/6053
            for i in range(2):
                for type in ["weight", "bias"]:
                    old_key = f"{prefix}linear_{i+1}.{type}"
                    new_key = f"{prefix}{3*i}.{type}"
                    if old_key in state_dict:
                        state_dict[new_key] = state_dict.pop(old_key)

        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)


class SingleEncoderBlock(torch.nn.Module):
    """Single transformer encoder block."""

    def __init__(self, num_heads: int, hidden_dim: int, mlp_dim: int, dropout: float, attention_dropout: float,
                 norm_layer: Callable[..., torch.nn.Module] = partial(torch.nn.LayerNorm, eps=1e-6)):
        """Single transformer encoder block.

        Args:
            num_heads (int): Number of heads for Multi-head Attention.
            hidden_dim (int): Hidden dimension of Multi-head Attention.
            mlp_dim (int): Dimension of MLP. 
            dropout (float): Dropout percentage. 
            attention_dropout (float): Attention dropout percentage. 
            norm_layer (Callable[..., torch.nn.Module], optional): Normalization layer to use in front of attention. Defaults to partial(torch.nn.LayerNorm, eps=1e-6).
        """
        super().__init__()
        self.num_heads = num_heads

        # Attention block
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = torch.nn.MultiheadAttention(hidden_dim, num_heads, dropout=attention_dropout, batch_first=True)
        self.dropout = torch.nn.Dropout(dropout)

        # MLP block
        self.ln_2 = norm_layer(hidden_dim)
        self.mlp = MLPBlock(hidden_dim, mlp_dim, dropout)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        torch._assert(input.dim() == 3, f"Expected (batch_size, seq_length, hidden_dim) got {input.shape}")
        x = self.ln_1(input)
        x, _ = self.self_attention(x, x, x, need_weights=False)
        x = self.dropout(x)
        x = x + input

        y = self.ln_2(x)
        y = self.mlp(y)
        return x + y


class TranformerEncoder(torch.nn.Module):
    """Transformer Model Encoder for sequence to sequence translation."""

    def __init__(self, seq_length: int, num_layers: int, num_heads: int, hidden_dim: int, mlp_dim: int, dropout: float,
                 attention_dropout: float, norm_layer: Callable[..., torch.nn.Module] = partial(torch.nn.LayerNorm, eps=1e-6)):
        """Transformer Model Encoder for sequence to sequence translation.

        Args:
            seq_length (int): Sequence length that should be used. 
            num_layers (int): Number of layers (EncoderBlocks) that should be used.
            num_heads (int): Number of heads in each Multi-head Attention.
            hidden_dim (int): Input dimension of each EncoderBlock (Embedding dimension).
            mlp_dim (int): Internally used dimension of MLPs.
            dropout (float): Dropout percentage.
            attention_dropout (float): Attention dropout percentage.
            norm_layer (Callable[..., torch.nn.Module], optional): Normalization layer, thats used in each encoder block. Defaults to partial(torch.nn.LayerNorm, eps=1e-6).
        """
        super().__init__()
        # Note that batch_size is on the first dim because
        # we have batch_first=True in nn.MultiAttention() by default
        self.pos_embedding = torch.nn.Parameter(torch.empty(1, seq_length, hidden_dim).normal_(std=0.02))  # from BERT
        self.dropout = torch.nn.Dropout(dropout)
        layers: OrderedDict[str, torch.nn.Module] = OrderedDict()
        for i in range(num_layers):
            layers[f"encoder_layer_{i}"] = SingleEncoderBlock(num_heads, hidden_dim, mlp_dim, dropout, attention_dropout, norm_layer)
        self.layers = torch.nn.Sequential(layers)
        self.ln = norm_layer(hidden_dim)

    def forward(self, input: torch.Tensor):
        torch._assert(input.dim() == 3, f"Expected (batch_size, seq_length, hidden_dim) got {input.shape}")
        input = input + self.pos_embedding
        return self.ln(self.layers(self.dropout(input)))


class ViTEncoder(torch.nn.Module):
    """Vision Transformer (ViT) encoder module."""
    def __init__(self, img_size: int, in_channels: int, patch_size: int, num_layers: int, hidden_dim: int, num_heads: int, mlp_dim: int=2048, 
                 dropout: float=0.0, attention_dropout: float=0.0, norm_layer: Callable[..., torch.nn.Module] = partial(torch.nn.LayerNorm, eps=1e-6), **kwargs) -> None:
        """Implements a vision transformer (ViT) encoder. 

        Args:
            img_size (int): Image size of input images.
            in_channels (int): Number of channels each input image has.
            patch_size (int): Patch size, that should be used.
            num_layers (int): Number of layers, that the encoder should have.
            hidden_dim (int): Input dimensionality of each encoder block (embedding dim).
            num_heads (int): Number of heads, that each multi-head attention has.
            mlp_dim (int, optional): Internal dimension of mlp. Defaults to 2048.
            dropout (float, optional): Dropout percentage. Defaults to 0.0.
            attention_dropout (float, optional): Attention dropout percentage. Defaults to 0.0.
            norm_layer (Callable[..., torch.nn.Module], optional): Normalization layer. Defaults to partial(torch.nn.LayerNorm, eps=1e-6).
        """
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.img_size = img_size
        self.hidden_dim = hidden_dim
        
        # Create Projection layer
        self.conv_proj = torch.nn.Conv2d(in_channels=in_channels, out_channels=hidden_dim, kernel_size=patch_size, stride=patch_size)
        # Init the patchify stem
        fan_in = self.conv_proj.in_channels * self.conv_proj.kernel_size[0] * self.conv_proj.kernel_size[1]
        torch.nn.init.trunc_normal_(self.conv_proj.weight, std=math.sqrt(1 / fan_in))
        if self.conv_proj.bias is not None:
            torch.nn.init.zeros_(self.conv_proj.bias)
        
        seq_length = (self.img_size // patch_size) ** 2

        self.class_token = torch.nn.Parameter(torch.zeros(1, 1, hidden_dim))
        
        seq_length += 1
        self.encoder = TranformerEncoder(seq_length, num_layers, num_heads, hidden_dim, mlp_dim, dropout, attention_dropout, norm_layer)
        self.seq_length = seq_length
    
    def _forward_input(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        p = self.patch_size
        torch._assert(h == self.img_size, f"Wrong image height! Expected {self.img_size} but got {h}!")
        torch._assert(w == self.img_size, f"Wrong image width! Expected {self.img_size} but got {w}!")
        n_h = h // p
        n_w = w // p

        # (n, c, h, w) -> (n, hidden_dim, n_h, n_w)
        x = self.conv_proj(x)
        # (n, hidden_dim, n_h, n_w) -> (n, hidden_dim, (n_h * n_w))
        x = x.reshape(n, self.hidden_dim, n_h * n_w)

        # (n, hidden_dim, (n_h * n_w)) -> (n, (n_h * n_w), hidden_dim)
        # The self attention layer expects inputs in the format (N, S, E)
        # where S is the source sequence length, N is the batch size, E is the
        # embedding dimension
        x = x.permute(0, 2, 1)

        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape and permute the input tensor
        x: torch.Tensor = self._forward_input(x)
        n, n_seq, embed_dim = x.shape
                
        # Expand the class token to the full batch
        batch_class_token = self.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)

        x = self.encoder(x)
        
        # Reshaping into a block
        ## Resulting shape (n, embed_dim, img_size//patch_size, img_size//patch_size)
        ## Throw away cls token
        x = x[:, 1:, ...].reshape(n, int(math.sqrt(n_seq)), int(math.sqrt(n_seq)), embed_dim).permute(0, 3, 1, 2)
        
        return x


class Decoder(torch.nn.Module):
    """Decoder network"""
    def __init__(self, out_channels: int, patch_size: int, embedding_dim: int, conv_dim: int) -> None:
        """Decoder convolutional neural network. 

        (ONLY SUPPORTS `patch_sizes` WHICH ARE A POWER OF 2)

        Args:
            out_channels (int): Number of output channels. 
            patch_size (int): Used patch size for encoder. 
            embedding_dim (int): Embedding dim, that Encoder outputs. 
            conv_dim (int): Internally used convolution dim of decoder.
        """
        super().__init__()
        
        self.up_conv = torch.nn.Sequential()
        num_upsampling_layers = int(math.log2(patch_size))
        
        input_channels = embedding_dim
        output_channels = conv_dim
        
        # All layers from beginning to one before last. 
        for up_idx in range(num_upsampling_layers):
            if up_idx > 0:
                input_channels = conv_dim
                        
            self.up_conv.add_module(f"UpConv{up_idx}", 
                torch.nn.Sequential(*[
                    torch.nn.ConvTranspose2d(in_channels=input_channels, out_channels=output_channels, kernel_size=5, stride=2, padding=0),
                    torch.nn.Conv2d(in_channels=output_channels, out_channels=output_channels, kernel_size=4, padding="valid"),
                    torch.nn.BatchNorm2d(num_features=output_channels),
                    torch.nn.LeakyReLU(negative_slope=1e-3)
                ])
            )
            
        self.lastLayer = torch.nn.Sequential(*[
            torch.nn.Conv2d(in_channels=conv_dim, out_channels=conv_dim//2, kernel_size=3, padding="same"),
            torch.nn.LeakyReLU(negative_slope=1e-3),
            torch.nn.Conv2d(in_channels=conv_dim//2, out_channels=out_channels, kernel_size=3, padding="same"),
            torch.nn.LeakyReLU(negative_slope=0.2)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up_conv(x)
        x = self.lastLayer(x)
        return x
    
    
class TransformerVQVAE(torch.nn.Module):
    """Vision Transformer VQ-VAE."""
    def __init__(self, img_Size: int, in_channels: int, patch_size: int, enc_num_heads: int, enc_num_layers: int, 
                 embedding_dim: int, num_embeddings: int, dec_conv_dim: int, use_ema: bool, decay: float, epsilon: float) -> None:
        """Creates a Vision transformer as encoder and a convolutional neural network as Decoder paired with a VQ-VAE as bottleneck layer.

        Args:
            img_Size (int): Used image size. 
            in_channels (int): Number of input channels each image has.
            patch_size (int): Patch size, that should be used for the encoder. 
            enc_num_heads (int): Number of heads each Multi-head Attention layer should have in the encoder.  
            enc_num_layers (int): Number of layers (encoder blocks), that are used.
            embedding_dim (int): Embedding dimensionally of bottleneck vectors. 
            num_embeddings (int): Number of embeddings the bottleneck should have (Vocabulary size). 
            dec_conv_dim (int): Dimension of features for decoder layers.
            use_ema (bool): If ema should be used.
            decay (float): Weight for the exponential moving average of VQ.
            epsilon (float): Small constant to avoid numerical instability in embedding updates in VQ.
        """
        super().__init__()
        
        self.encoder = ViTEncoder(img_size=img_Size, in_channels=in_channels, patch_size=patch_size, num_layers=enc_num_layers, 
                                  hidden_dim=embedding_dim, num_heads=enc_num_heads, mlp_dim=embedding_dim * 2)
        
        self.pre_vq_conv = torch.nn.Conv2d(in_channels=embedding_dim, out_channels=embedding_dim, kernel_size=1)
        
        self.vq = VectorQuantizer(embedding_dim, num_embeddings, use_ema, decay, epsilon)
        
        self.decoder = Decoder(out_channels=in_channels, patch_size=patch_size, embedding_dim=embedding_dim, conv_dim=dec_conv_dim)
        
    def quantize(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantizes the given input feature cube `x` using the VQ Module.

        Args:
            x (torch.Tensor): Input features (cube).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: `z_quantized`, `dictionary_loss`, `commitment_loss`, `tokens`
        """
        z = self.pre_vq_conv(self.encoder(x))
        (z_quantized, dictionary_loss, commitment_loss, tokens) = self.vq(z)
        return (z_quantized, dictionary_loss, commitment_loss, tokens)
    
    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """Tokenize the input using the trained model. 

        Args:
            x (torch.Tensor): Input image batch. 

        Returns:
            tuple(torch.Tensor): `tokens`
        """
        z = self.pre_vq_conv(self.encoder(x))
        z_quantized, _, _, tokens = self.vq(z)
        return tokens
    
    def detokenize(self, tokens: torch.Tensor) -> torch.Tensor:
        """Generates an image out of a given quantized cube from tokens.

        Args:
            tokens (torch.Tensor): Tokens of shape (batch_size, n_seq)

        Returns:
            torch.Tensor: Image
        """
        z_quantized: torch.Tensor = self.vq.e_i_ts[:, tokens]    # Shape (embed_dim, batch_size, num_tokens)
        embed_dim, batch_size, num_tokens = z_quantized.shape
        z_quantized = z_quantized.permute(1, 0, 2).reshape(batch_size, embed_dim, int(math.sqrt(num_tokens)), int(math.sqrt(num_tokens)))
        x_recon = self.decoder(z_quantized)
        return x_recon
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        (z_quantized, dictionary_loss, commitment_loss, _) = self.quantize(x)
        x_recon = self.decoder(z_quantized)
        return {
            "dictionary_loss": dictionary_loss,
            "commitment_loss": commitment_loss,
            "x_recon": x_recon,
        }
        

if __name__ == "__main__":
    model_args = {
        "img_Size": 64, 
        "in_channels": 1, 
        "patch_size": 8, 
        "enc_num_heads": 6, 
        "enc_num_layers": 6, 
        "embedding_dim": 120, 
        "num_embeddings": 65535, 
        "dec_conv_dim": 64,
        "use_ema": False, 
        "decay": 0.99, 
        "epsilon": 1e-5
    }
    
    model = TransformerVQVAE(**model_args)
    
    
    test_img = torch.rand((1, 1, 224, 224))
    with torch.no_grad():
        out = model(test_img)
        
    test_tokens = torch.randint(0, 65535, (784,))[None, ...]
    model.detokenize(test_tokens)    
    
    print("finished!")
