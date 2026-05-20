# Parts modified from https://github.com/apple/ml-4m/blob/main/fourm/models/fm_utils.py
import torch
import torch.nn.functional as F
from einops import rearrange

#########################
#   Helper functions    #
#########################
def softmax1(tensor: torch.Tensor) -> torch.Tensor:
    """Corrected softmax from https://www.evanmiller.org/attention-is-off-by-one.html

    Args:
        tensor (torch.Tensor): input tensor

    Returns:
        torch.Tensor: softmax applied tensor
    """
    return F.pad(tensor, (0,1)).softmax(dim=-1)[...,:-1]

def drop_path(x: torch.Tensor, drop_prob: float = 0., training: bool = False) -> torch.Tensor:
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks). 
    Implementation from timm: https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py

    Args:
        x (torch.Tensor): Input tensor
        drop_prob (float, optional): dropout probability. Defaults to 0..
        training (bool, optional): If in training mode or not. Defaults to False.

    Returns:
        torch.Tensor: Output tensor
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(torch.nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob: float=None):
        """Dropout path layer. 

        Args:
            drop_prob (float, optional): Dropout probability. Defaults to None.
        """
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self) -> str:
        return 'p={}'.format(self.drop_prob)


#############################
#   Feed forward networks   #
#############################
class Mlp(torch.nn.Module):
    """Simple two layer mlp
    """
    def __init__(self, in_features: int, hidden_features: int=None, out_features: int=None, act_layer=torch.nn.GELU, drop: float=0., bias: bool=True):
        """Simple feed forward network. 

        Args:
            in_features (int): Number of input features
            hidden_features (int, optional): Hidden layer dimension. Defaults to None.
            out_features (int, optional): Number of output features. Defaults to None.
            act_layer (torch Activation, optional): Activation layer. Defaults to torch.nn.GELU.
            drop (float, optional): Dropout probability. Defaults to 0..
            bias (bool, optional): Wether bias should be used or not. Defaults to True.
        """
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = torch.nn.Linear(in_features, hidden_features, bias=bias)
        self.activation = act_layer()
        self.fc2 = torch.nn.Linear(hidden_features, out_features, bias=bias)
        self.dropout = torch.nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class GatedMlp(torch.nn.Module):
    """Implements SwiGLU and other gated feed-forward layers from Noam Shazeer's paper: https://arxiv.org/abs/2002.05202
    """
    def __init__(self, in_features: int, hidden_features: int=None, out_features: int=None, act_layer=torch.nn.SiLU, bias: bool=True):
        """More advanced Mlp: SwiGLU.

        Args:
            in_features (int): Number of input features
            hidden_features (int, optional): Hidden layer dimension. Defaults to None.
            out_features (int, optional): Number of output features. Defaults to None.
            act_layer (torch Activation, optional): Activation layer. Defaults to torch.nn.SiLU.
            bias (bool, optional): Wether bias should be used or not. Defaults to True.
        """
        super().__init__()
        out_features = out_features or in_features
        # If gated, multiply hidden_dim by 2/3 to account for extra matmul
        hidden_features = int(2 * (hidden_features or in_features) / 3) 
        self.fc1 = torch.nn.Linear(in_features, hidden_features, bias=bias)
        self.activation = act_layer()
        self.fc2 = torch.nn.Linear(hidden_features, out_features, bias=bias)
        self.fc3 = torch.nn.Linear(in_features, hidden_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc2(self.activation(self.fc1(x)) * self.fc3(x))
        return x

#############################
#   Attention mechanisms    #
#############################
class Attention(torch.nn.Module):
    """Self Attention
    """
    def __init__(self, dim: int, num_heads: int=8, qkv_bias: bool=False, proj_bias: bool=True, attn_drop: float=0., proj_drop: float=0., allow_zero_attn: bool=False):
        """Self attention mechanism

        Args:
            dim (int): Head dimension
            num_heads (int, optional): Number of heads used. Defaults to 8.
            qkv_bias (bool, optional): Wether qkv product should use a bias or not. Defaults to False.
            proj_bias (bool, optional): Wether projection should use bias or not. Defaults to True.
            attn_drop (float, optional): Probability for attention dropout. Defaults to 0.0.
            proj_drop (float, optional): Probability for projection dropout. Defaults to 0.0.
            allow_zero_attn (bool, optional): If corrected softmax function should be used (softmax is off by one). Defaults to False.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.allow_zero_attn = allow_zero_attn

        self.qkv = torch.nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = torch.nn.Dropout(attn_drop)
        self.proj = torch.nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = torch.nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, mask: torch.Tensor=None):
        B, N, C = x.shape
        qkv: torch.Tensor = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        attn: torch.Tensor = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            # Handle different mask shapes dynamically
            if mask.ndim == 2:
                # Padding mask: (B, M) -> (B, 1, 1, M)
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.ndim == 3:
                # 2D causal mask: (B, M, M) -> (B, 1, M, M)
                mask = mask.unsqueeze(1)
            # If mask is already 4D (B, 1, M, M), it passes through unchanged
            
            attn = attn.masked_fill(mask, -torch.finfo(attn.dtype).max)

        if self.allow_zero_attn:
            attn = softmax1(attn)
        else:
            attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(torch.nn.Module):
    """Cross Attention
    """
    def __init__(self, dim: int, num_heads: int=8, qkv_bias: bool=False, proj_bias: bool=True, attn_drop: float=0., proj_drop: float=0., allow_zero_attn: bool=False):
        """Cross attention mechanism.

        Args:
            dim (int): Head dimension
            num_heads (int, optional): Number of heads used. Defaults to 8.
            qkv_bias (bool, optional): Wether qkv product should use a bias or not. Defaults to False.
            proj_bias (bool, optional): Wether projection should use bias or not. Defaults to True.
            attn_drop (float, optional): Probability for attention dropout. Defaults to 0.0.
            proj_drop (float, optional): Probability for projection dropout. Defaults to 0.0.
            allow_zero_attn (bool, optional): If corrected softmax function should be used (softmax is off by one). Defaults to False.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.allow_zero_attn = allow_zero_attn

        self.q = torch.nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = torch.nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = torch.nn.Dropout(attn_drop)
        self.proj = torch.nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = torch.nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor=None) -> torch.Tensor:
        B, N, C = x.shape
        _, M, _ = context.shape

        q: torch.Tensor = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv: torch.Tensor = self.kv(context).reshape(B, M, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn: torch.Tensor = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            # Handle different mask shapes dynamically for Cross-Attention
            if mask.ndim == 2:
                # Padding mask: (B, M) -> (B, 1, 1, M)
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.ndim == 3:
                # Encoder mask from Merge4Encoder: (B, 1, M) -> (B, 1, 1, M)
                mask = mask.unsqueeze(2)
            
            attn = attn.masked_fill(mask, -torch.finfo(attn.dtype).max)
        
        if self.allow_zero_attn:
            attn = softmax1(attn)
        else:
            attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class NormAttention(torch.nn.Module):
    """Normalized Self Attention
    """
    def __init__(self, dim: int, num_heads: int=8, qkv_bias: bool=False, proj_bias: bool=True,  norm_layer=torch.nn.LayerNorm, attn_drop: float=0., 
                 proj_drop: float=0., allow_zero_attn: bool=False):
        """Same as Attention Module but `q` and `k` are normalized. 

        Args:
            dim (int): Head dimension
            num_heads (int, optional): Number of heads used. Defaults to 8.
            qkv_bias (bool, optional): Wether qkv product should use a bias or not. Defaults to False.
            proj_bias (bool, optional): Wether projection should use bias or not. Defaults to True.
            norm_layer (torch Layer, optional): Normalizing layer. Defaults to torch.nn.LayerNorm.
            attn_drop (float, optional): Probability for attention dropout. Defaults to 0.0.
            proj_drop (float, optional): Probability for projection dropout. Defaults to 0.0.
            allow_zero_attn (bool, optional): If corrected softmax function should be used (softmax is off by one). Defaults to False.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.allow_zero_attn = allow_zero_attn

        self.qkv = torch.nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = torch.nn.Dropout(attn_drop)
        self.proj = torch.nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = torch.nn.Dropout(proj_drop)

        self.q_norm = norm_layer(head_dim)
        self.k_norm = norm_layer(head_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv: torch.Tensor = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        q: torch.Tensor = self.q_norm(q)
        k: torch.Tensor = self.k_norm(k)

        attn: torch.Tensor = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            # Handle different mask shapes dynamically
            if mask.ndim == 2:
                # Padding mask: (B, M) -> (B, 1, 1, M)
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.ndim == 3:
                # 2D causal mask: (B, M, M) -> (B, 1, M, M)
                mask = mask.unsqueeze(1)
            # If mask is already 4D (B, 1, M, M), it passes through unchanged
            
            attn = attn.masked_fill(mask, -torch.finfo(attn.dtype).max)

        if self.allow_zero_attn:
            attn = softmax1(attn)
        else:
            attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class NormCrossAttention(torch.nn.Module):
    """Normalized Cross Attention
    """
    def __init__(self, dim: int, num_heads: int=8, qkv_bias: bool=False, proj_bias: bool=True, norm_layer=torch.nn.LayerNorm, attn_drop: float=0., 
                 proj_drop: float=0., allow_zero_attn: bool=False):
        """Same as Cross-Attention Module but `q` and `k` are normalized. 

        Args:
            dim (int): Head dimension
            num_heads (int, optional): Number of heads used. Defaults to 8.
            qkv_bias (bool, optional): Wether qkv product should use a bias or not. Defaults to False.
            proj_bias (bool, optional): Wether projection should use bias or not. Defaults to True.
            norm_layer (torch Layer, optional): Normalizing layer. Defaults to torch.nn.LayerNorm.
            attn_drop (float, optional): Probability for attention dropout. Defaults to 0.0.
            proj_drop (float, optional): Probability for projection dropout. Defaults to 0.0.
            allow_zero_attn (bool, optional): If corrected softmax function should be used (softmax is off by one). Defaults to False.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.allow_zero_attn = allow_zero_attn

        self.q = torch.nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = torch.nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = torch.nn.Dropout(attn_drop)
        self.proj = torch.nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = torch.nn.Dropout(proj_drop)

        self.q_norm = norm_layer(head_dim)
        self.k_norm = norm_layer(head_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor=None) -> torch.Tensor:
        """Forward normalized attention

        Args:
            x (torch.Tensor): Input embeddings
            context (torch.Tensor): Decoder embeddings
            mask (torch.Tensor, optional): Decoder mask. Defaults to None.

        Returns:
            torch.Tensor: Output embeddings
        """
        B, N, C = x.shape
        _, M, _ = context.shape

        q: torch.Tensor = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv: torch.Tensor = self.kv(context).reshape(B, M, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        q: torch.Tensor = self.q_norm(q)
        k: torch.Tensor = self.k_norm(k)

        attn: torch.Tensor = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            # Handle different mask shapes dynamically for Cross-Attention
            if mask.ndim == 2:
                # Padding mask: (B, M) -> (B, 1, 1, M)
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.ndim == 3:
                # Encoder mask from Merge4Encoder: (B, 1, M) -> (B, 1, 1, M)
                mask = mask.unsqueeze(2)
            
            attn = attn.masked_fill(mask, -torch.finfo(attn.dtype).max)
        
        if self.allow_zero_attn:
            attn = softmax1(attn)
        else:
            attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


##########################
#   Transformer blocks   #
##########################
class Block(torch.nn.Module):
    """Single transformer (encoder) block
    """
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float=4., qkv_bias: bool=True, proj_bias: bool=True, mlp_bias: bool=True, drop: float=0., 
                 attn_drop: float=0., drop_path: float=0., act_layer=torch.nn.GELU, norm_layer=torch.nn.LayerNorm, gated_mlp: bool=False, qk_norm: bool=False, 
                 allow_zero_attn: bool=False):
        """Single transformer block.

        Args:
            dim (int): Head dimension of attention mechanism.
            num_heads (int): Number of heads used for attention.
            mlp_ratio (float, optional): Multiple of `dim` parameter for hidden dimension. Defaults to 4..
            qkv_bias (bool, optional): Wether qkv product should use a bias. Defaults to True.
            proj_bias (bool, optional): Wether projection should use a bias. Defaults to True.
            mlp_bias (bool, optional): Wether feed forward network should use bias. Defaults to True.
            drop (float, optional): Dropout probability . Defaults to 0..
            attn_drop (float, optional): Attention dropout probability. Defaults to 0..
            drop_path (float, optional): Dropout path probability. Defaults to 0..
            act_layer (torch activation, optional): Activation layer for feed forward network. Defaults to torch.nn.GELU.
            norm_layer (torch activation, optional): Normalizing layer for normalized attention if `qk_norm` is True. Defaults to torch.nn.LayerNorm.
            gated_mlp (bool, optional): If a gated feed forward network should be used. Defaults to False.
            qk_norm (bool, optional): If the normalized attention should be used. Defaults to False.
            allow_zero_attn (bool, optional): If corrected softmax function should be used (softmax is off by one). Defaults to False.
        """
        super().__init__()
        self.norm1 = norm_layer(dim)

        if not qk_norm:
            self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, attn_drop=attn_drop, proj_drop=drop, allow_zero_attn=allow_zero_attn)
        else:
            self.attn = NormAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, norm_layer=norm_layer, attn_drop=attn_drop, proj_drop=drop, allow_zero_attn=allow_zero_attn)
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else torch.nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        
        if not gated_mlp:
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, bias=mlp_bias, drop=drop)
        else:
            self.mlp = GatedMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, bias=mlp_bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor=None) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class DecoderBlock(torch.nn.Module):
    """Single Decoder Block
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True, proj_bias=True, mlp_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=torch.nn.GELU, norm_layer=torch.nn.LayerNorm, gated_mlp=False, qk_norm=False, allow_zero_attn=False):
        """Single decoder block of transformer

        Args:
            dim (int): Head dimension of attention mechanism.
            num_heads (int): Number of heads used for attention.
            mlp_ratio (float, optional): Multiple of `dim` parameter for hidden dimension. Defaults to 4..
            qkv_bias (bool, optional): Wether qkv product should use a bias. Defaults to True.
            proj_bias (bool, optional): Wether projection should use a bias. Defaults to True.
            mlp_bias (bool, optional): Wether feed forward network should use bias. Defaults to True.
            drop (float, optional): Dropout probability . Defaults to 0..
            attn_drop (float, optional): Attention dropout probability. Defaults to 0..
            drop_path (float, optional): Dropout path probability. Defaults to 0..
            act_layer (torch activation, optional): Activation layer for feed forward network. Defaults to torch.nn.GELU.
            norm_layer (torch activation, optional): Normalizing layer for normalized attention if `qk_norm` is True. Defaults to torch.nn.LayerNorm.
            gated_mlp (bool, optional): If a gated feed forward network should be used. Defaults to False.
            qk_norm (bool, optional): If the normalized attention should be used. Defaults to False.
            allow_zero_attn (bool, optional): If corrected softmax function should be used (softmax is off by one). Defaults to False.
        """
        super().__init__()
        self.norm1 = norm_layer(dim)

        if not qk_norm:
            self.self_attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, attn_drop=attn_drop, proj_drop=drop, allow_zero_attn=allow_zero_attn)
            self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, attn_drop=attn_drop, proj_drop=drop, allow_zero_attn=allow_zero_attn)
        else:
            self.self_attn = NormAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, norm_layer=norm_layer, attn_drop=attn_drop, proj_drop=drop, allow_zero_attn=allow_zero_attn)
            self.cross_attn = NormCrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, norm_layer=norm_layer, attn_drop=attn_drop, proj_drop=drop, allow_zero_attn=allow_zero_attn)

        
        self.query_norm = norm_layer(dim)
        self.context_norm = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else torch.nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        if not gated_mlp:
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, bias=mlp_bias, drop=drop)
        else:
            self.mlp = GatedMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, bias=mlp_bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor, sa_mask: torch.Tensor=None, xa_mask: torch.Tensor=None) -> torch.Tensor:
        x = x + self.drop_path(self.self_attn(self.norm1(x), sa_mask))
        x = x + self.drop_path(self.cross_attn(self.query_norm(x), self.context_norm(context), xa_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


if __name__ == '__main__':
    print('finished!')