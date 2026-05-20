import torch
import torchvision

from typing import Dict, List, Tuple, Union

from .model_utils import Block, DecoderBlock


class Encoder(torch.nn.Module):
    """Encoder module
    """
    def __init__(self, encoder_depth: int=12, decoder_depth: int = 12, dim: int=768, num_heads: int=12, mlp_ratio: float=4., qkv_bias: bool=True, 
                 proj_bias: bool=True, mlp_bias: bool=True, shared_drop_path: bool = False, drop_path_rate_encoder: float = 0.0, act_layer=torch.nn.GELU, 
                 norm_layer=torch.nn.LayerNorm, gated_mlp: bool=False, qk_norm: bool=False) -> None:
        """Encoder block (transformer). 

        Args:
            encoder_depth (int, optional): Depth of Encoder (Number of blocks). Defaults to 12.
            decoder_depth (int, optional): Only needed if shared dropout path is given (`shared_drop_path=True`). Defaults to 12.
            dim (int, optional): Head dimension of attention mechanism (embed dimension). Defaults to 768.
            num_heads (int, optional): Number of heads used for attention.. Defaults to 12.
            mlp_ratio (float, optional): Multiple of `dim` parameter for hidden dimension. Defaults to 4..
            qkv_bias (bool, optional): Wether qkv product should use a bias. Defaults to True.
            proj_bias (bool, optional): Wether projection should use a bias. Defaults to True.
            mlp_bias (bool, optional): Wether feed forward network should use bias. Defaults to True.
            shared_drop_path (bool, optional): Wether to use a shared dropout rate for encoder and decoder. Defaults to False.
            drop_path_rate_encoder (float, optional): Dropout path probability. Defaults to 0.0.
            act_layer (torch activation, optional): Activation layer for feed forward network. Defaults to torch.nn.GELU.
            norm_layer (torch activation, optional): Normalizing layer for normalized attention if `qk_norm` is True. Defaults to torch.nn.LayerNorm.
            gated_mlp (bool, optional): If a gated feed forward network should be used. Defaults to False.
            qk_norm (bool, optional): If the normalized attention should be used. Defaults to False.
        """
        super().__init__()
        # If using shared dropout or not
        if shared_drop_path:
            dpr_encoder = [x.item() for x in torch.linspace(0, drop_path_rate_encoder, encoder_depth + decoder_depth)][:encoder_depth]
        else:
            dpr_encoder = [x.item() for x in torch.linspace(0, drop_path_rate_encoder, encoder_depth)] # stochastic depth decay rule

        # Transformer encoder
        self.transformer = torch.nn.ModuleList([
            Block(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, proj_bias=proj_bias, mlp_bias=mlp_bias,
                 drop_path=dpr_encoder[i], act_layer=act_layer, norm_layer=norm_layer, gated_mlp=gated_mlp, qk_norm=qk_norm)
            for i in range(encoder_depth)
        ])
        
        # encoder norm layer
        self.encoder_norm = norm_layer(dim)
         
    def forward(self, x: torch.Tensor, encoder_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass for the encoder.
        
        Args:
            x (torch.Tensor): Encoder input tokens. Shape (B, N, D) where N is the number of encoder tokens.
            encoder_mask (torch.Tensor): Encoder mask indicating which tokens are valid (set to 0 for valid tokens, 1 otherwise). Shape (B, 1, N)
            
        Returns:
            torch.Tensor: Encoder output. Shape (B, N, D)
        """

        for blk in self.transformer:
            x = blk(x, mask=encoder_mask)
            
        x = self.encoder_norm(x)
        
        return x


class Decoder(torch.nn.Module):
    """Decoder module
    """
    def __init__(self, encoder_depth: int=12, decoder_depth: int = 12, dim: int=768, num_heads: int=12, mlp_ratio: float=4., qkv_bias: bool=True, 
                 proj_bias: bool=True, mlp_bias: bool=True, shared_drop_path: bool = False, drop_path_rate_encoder: float = 0.0, act_layer=torch.nn.GELU, 
                 norm_layer=torch.nn.LayerNorm, gated_mlp: bool=False, qk_norm: bool=False) -> None:
        """Decoder block (transformer). 

        Args:
            encoder_depth (int, optional): Depth of Encoder (only needed if `shared_drop_path=True`). Defaults to 12.
            decoder_depth (int, optional): Depth of Decoder (Number of blocks). Defaults to 12.
            dim (int, optional): Head dimension of attention mechanism (embed dimension). Defaults to 768.
            num_heads (int, optional): Number of heads used for attention.. Defaults to 12.
            mlp_ratio (float, optional): Multiple of `dim` parameter for hidden dimension. Defaults to 4..
            qkv_bias (bool, optional): Wether qkv product should use a bias. Defaults to True.
            proj_bias (bool, optional): Wether projection should use a bias. Defaults to True.
            mlp_bias (bool, optional): Wether feed forward network should use bias. Defaults to True.
            shared_drop_path (bool, optional): Wether to use a shared dropout rate for encoder and decoder. Defaults to False.
            drop_path_rate_encoder (float, optional): Dropout path probability. Defaults to 0.0.
            act_layer (torch activation, optional): Activation layer for feed forward network. Defaults to torch.nn.GELU.
            norm_layer (torch activation, optional): Normalizing layer for normalized attention if `qk_norm` is True. Defaults to torch.nn.LayerNorm.
            gated_mlp (bool, optional): If a gated feed forward network should be used. Defaults to False.
            qk_norm (bool, optional): If the normalized attention should be used. Defaults to False.
        """
        super().__init__()
        # If using shared dropout or not
        if shared_drop_path:
            dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate_encoder, encoder_depth + decoder_depth)][:encoder_depth]
        else:
            dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate_encoder, encoder_depth)] # stochastic depth decay rule
            
        # Build transformer
        self.transformer = torch.nn.ModuleList([
            DecoderBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, proj_bias=proj_bias, mlp_bias=mlp_bias, 
                         drop_path=dpr_decoder[i], act_layer=act_layer, norm_layer=norm_layer, gated_mlp=gated_mlp, qk_norm=qk_norm)
            for i in range(decoder_depth)
        ])
        
        # Create layer norm
        self.decoder_norm = norm_layer(dim)
        
    def forward(self, y: torch.Tensor, context: torch.Tensor, decoder_attention_mask: torch.Tensor, encoder_mask: torch.Tensor) -> torch.Tensor:
        for blk in self.transformer:
            y = blk(y, context, sa_mask=decoder_attention_mask, xa_mask=encoder_mask)

        y = self.decoder_norm(y)
        return y


if __name__ == '__main__':
    print('finished!')