import torch
from einops import repeat
from typing import Dict, List, Tuple, Union, Optional
from .embedding_utils import *


class ImageTokenEncoderEmbedding(torch.nn.Module):
    """Embedding module for tokenized spatial inputs.
    """
    def __init__(self, vocab_size: int, patch_size: Union[int, Tuple[int,int]]=16, dim_tokens: int=None, sincos_pos_emb: bool=True, image_size: Union[int, Tuple[int]]=256, **kwargs):
        """Embedding module for tokenized spatial inputs.

        Args:
            vocab_size (int): Vocabulary size
            patch_size (int | tuple[int,int], optional): Int or tuple of the patch size over the full image size. Defaults to 16.
            dim_tokens (int, optional): Dimension of output tokens. Can be set using init method.. Defaults to None.
            sincos_pos_emb (bool, optional): Set to True (default) to use fixed 2D sin-cos positional embeddings. Defaults to True.
            image_size (int | tuple[int], optional): Default image size. Used to initialize size of positional embeddings. Defaults to 256.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.patch_size = pair(patch_size)
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb
        self.image_size = pair(image_size)
        self.num_patches = (self.image_size[0] // patch_size) * (self.image_size[1] // patch_size)

        if self.dim_tokens is not None:
            self.init(dim_tokens=dim_tokens)

    def init(self, dim_tokens: int=768, init_std=0.02):
        """
        Initialize parts of module that are dependent on dimension of tokens.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        self.dim_tokens = dim_tokens

        # Task embedding identifying from which task a given token comes from
        # Fixed-size positional embeddings. Can be interpolated to different input sizes
        h_posemb = self.image_size[0] // self.patch_size[0]
        w_posemb = self.image_size[1] // self.patch_size[1]
        if self.sincos_pos_emb:
            pos_emb = build_2d_sincos_posemb(h=h_posemb, w=w_posemb, embed_dim=self.dim_tokens)
            self.register_buffer("pos_emb", pos_emb) # self.pos_emb is now a buffer for FSDP
        else:
            self.pos_emb = torch.nn.Parameter(torch.zeros(1, (h_posemb * w_posemb), self.dim_tokens))
            torch.nn.init.normal_(self.pos_emb, std=init_std)

        self.mod_emb = torch.nn.Parameter(torch.zeros(1, 1, self.dim_tokens))
        torch.nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding
        self.token_emb = torch.nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.dim_tokens)

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming image tokens to a sequence of embeddings.
        Creates corresponding modality and positional embeddings and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following key:
                - 'tokens' (torch.Tensor): Input image tokens for each batch. Shape (B, H, W) where B is the batch size, and H, W are height and width of the tokenized image.                
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dictionary with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, H*W, D).
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the input sequence. Shape (B, H*W, D).
        """
        ids = d['tokens']
        B = ids.shape[0]
        ids = ids.reshape(B, -1)

        # Map to embedding
        x = self.token_emb(ids)

        # Create positional embedding + modality embedding
        x_emb = repeat(self.pos_emb + self.mod_emb, '() n d -> b n d', b=B)

        d['x'] = x
        d['emb'] = x_emb

        return d


class SequenceEncoderEmbedding(torch.nn.Module):
    def __init__(self, vocab_size: int, max_length: int, dim_tokens: Optional[int] = None, sincos_pos_emb: bool = True, max_sincos_pos_emb: int = 512, padding_idx: int = 0,):
        """Embedding module for encoding sequence inputs, like captions or a sequence of objects.

        Args:
            vocab_size: Vocabulary size
            max_length: Maximum number of tokens in the sequence
            dim_tokens: Dimension of output tokens. Can be set using init method.
            sincos_pos_emb: Set to True (default) to use fixed 1D sin-cos positional embeddings
            max_sincos_pos_emb: Maximum allowed length for sin-cos positional embeddings
            padding_idx: Padding index for word embedding
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb
        self.padding_idx = padding_idx
        self.max_sincos_pos_emb = max_sincos_pos_emb

        if self.dim_tokens is not None:
            self.init(dim_tokens=dim_tokens)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of embedding module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

        Args:
            dim_tokens: Dimension of tokens
            init_std: Standard deviation of init
        """
        self.dim_tokens = dim_tokens

        # Task embedding identifying from which task a given token comes from
        # Fixed-size positional embeddings. Can be interpolated to different input sizes
        if self.sincos_pos_emb:
            if self.max_length > self.max_sincos_pos_emb:
                raise ValueError(f"Max length ({self.max_length}) is greater than the number of posembs ({self.max_sincos_pos_emb}")
            pos_emb = build_1d_sincos_posemb(max_len=self.max_sincos_pos_emb, embed_dim=self.dim_tokens)[:self.max_length]
            self.register_buffer("pos_emb", pos_emb) # self.pos_emb is now a buffer for FSDP
        else:
            self.pos_emb = torch.nn.Parameter(torch.zeros(1, self.max_length, self.dim_tokens))
            torch.nn.init.normal_(self.pos_emb, std=init_std)

        self.mod_emb = torch.nn.Parameter(torch.zeros(1, 1, self.dim_tokens))
        torch.nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding
        self.token_emb = torch.nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.dim_tokens,
                                     padding_idx=self.padding_idx)
    
    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward(self, d : Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming sequence of ids to sequence of embeddings.
        Creates corresponding modality and positional embeddings and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict with at least the following keys:
                - 'tokens' (torch.Tensor): Input token sequence for each batch. Shape (B, L) where B is the batch size and L is the sequence length.
                - 'input_mask' (torch.Tensor): Mask for valid tokens in the input sequence (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dict with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, L, D) where D is the embedding dimension.
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the input sequence. Shape (B, L, D).
        """
        ids = d['tokens']
        B = ids.shape[0]
        assert self.dim_tokens is not None, 'Need to call init(dim_tokens) function first'

        # Map to embedding
        x = self.token_emb(ids)

        expanded_pos_emb = repeat(self.pos_emb, "() n d -> b n d", b=B)
        # Input pos encoding
        input_mask = d['input_mask']
        input_pos_id = (~input_mask).int().cumsum(dim=1) - 1
        input_pos_id[input_mask] = 0
        input_pos_emb = torch.gather(expanded_pos_emb, dim=1, index=repeat(input_pos_id, "b n -> b n d", d=expanded_pos_emb.shape[2]))
        input_pos_emb[input_mask] = 0

        x_emb = input_pos_emb + self.mod_emb

        d['x'] = x
        d['emb'] = x_emb
        return d


class Merge4Encoder(torch.nn.Module):
    def __init__(self, modality_info: Dict[str, Dict[str, int]], encoder_embeddings: torch.nn.ModuleDict, num_register_tokens: int=0, dim: int=768, init_std: float=0.02) -> None:
        """Merges all modalities into one stream for the encoder dictionary.

        Args:
            modality_info (dict[str, dict[str, int]]):  Used modality infos
            encoder_embeddings (torch.nn.ModuleDict): Dict of embedding modules, that should be used for encoder
            num_register_tokens (int, optional): If larger than zero: register additional tokens that can be used by the encoder during fine-tuning
            dim (int, optional): Embedding dim. Defaults to 768.
            init_std (float, optional): Std to init the embedding module with. Defaults to 0.02.
        """
        super(Merge4Encoder, self).__init__()
        self.modality_info = modality_info
        
        # Additional register tokens that can be used by the encoder during fine-tuning
        self.num_register_tokens = num_register_tokens
        if self.num_register_tokens > 0:
            self.register_tokens = torch.nn.Parameter(torch.zeros(1, self.num_register_tokens, dim))
            torch.nn.init.normal_(self.register_tokens, std=init_std)
        else:
            self.register_tokens = None
        
        self.encoder_embeddings = encoder_embeddings
    
    def concatenate_tensors(self, mod_dict: Dict[str, Dict[str, torch.Tensor]]) -> Tuple[torch.Tensor]:
        """Concatenates tensors from a dictionary of modalities.

        Args:
            mod_dict (dict[str, dict[str, torch.Tensor]]): Dictionary of modalities with tensors. With following needed parameters:
                - "x": input tokens
                - "emb": embeddings
                - "input_mask": input mask


        Returns:
            tuple[torch.Tensor]: Concatenated tensors. 
                Tuple: 
                    - all_token (torch.Tensor): Concatenated encoder tokens from all modalities. Shape (B, O, D) where O is the total number of all encoder tokens.
                    - all_embeddings (torch.Tensor): Concatenated encoder embeddings from all modalities. Shape (B, O, D)
                    - all_masks (torch.Tensor): Concatenated boolean masks indicating which tokens are part of the encoder input (set to 0 for valid tokens, 1 otherwise). Shape (B, O)
                    - all_modality_mask (torch.Tensor): Concatenated integer mask marking the modality type for each encoder token. Shape (B, O)
        """
        # Init all variables
        all_tokens, all_embeddings, all_masks, all_modality_mask = [], [], [], []
        
        # Iterate over all modalities and append tensors
        for mod, d in mod_dict.items():
            all_tokens.append(d["x"])
            all_embeddings.append(d["emb"])
            all_masks.append(d["input_mask"])
            all_modality_mask.append(torch.full_like(d['input_mask'], self.modality_info[mod]['id'], dtype=torch.int16))
            
        # Concatenate list
        all_tokens = torch.cat(all_tokens, dim=1)
        all_embeddings = torch.cat(all_embeddings, dim=1)
        all_masks = torch.cat(all_masks, dim=1)
        all_modality_mask = torch.cat(all_modality_mask, dim=1)

        return all_tokens, all_embeddings, all_masks, all_modality_mask
    
    def forward(self, encoder_mod_dict: Dict[str, Dict[str, torch.Tensor]], num_tokens: int) -> Dict:
        """Embed tokens, concatenate tensors, and apply masks.

        Args:
            encoder_mod_dict (dict[str, dict[str, torch.Tensor]]): Input dictionary of tensors.
            num_tokens (int): Number of tokens to keep.

        Returns:
            tuple: encoder_tokens, encoder_emb, encoder_mask, mod_mask
        """
        # Get batch size
        batch_size = next(iter(encoder_mod_dict.values()))['tensor'].shape[0]

        # Concatenate tensors
        all_tokens, all_embeddings, all_masks, all_modality_mask = self.concatenate_tensors(encoder_mod_dict)

        # Add arange multiplied by small constant to mask for deterministic sorting
        mask_arange = torch.arange(all_masks.shape[1], device=all_masks.device).unsqueeze(0) * 1e-6
        ids_shuffle = torch.argsort(all_masks + mask_arange, dim=1)
        ids_keep = ids_shuffle[:, :num_tokens]

        # Gather tensors using ids_keep
        encoder_tokens = torch.gather(all_tokens, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, all_tokens.shape[2]))
        encoder_emb = torch.gather(all_embeddings, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, all_embeddings.shape[2]))
        encoder_mask = torch.gather(all_masks, dim=1, index=ids_keep)
        mod_mask = torch.gather(all_modality_mask, dim=1, index=ids_keep)

        # Add register tokens if necessary
        if self.num_register_tokens > 0:
            register_tokens = self.register_tokens.unsqueeze(0).expand(batch_size, -1, -1)
            encoder_tokens = torch.cat([register_tokens, encoder_tokens], dim=1)
            encoder_emb = torch.cat([torch.zeros_like(register_tokens), encoder_emb], dim=1)
            encoder_mask = torch.cat([torch.zeros((batch_size, register_tokens.shape[1]), dtype=torch.bool, device=encoder_mask.device), encoder_mask], dim=1)
            mod_mask = torch.cat([torch.full((batch_size, register_tokens.shape[1]), -1, dtype=torch.int16, device=mod_mask.device), mod_mask], dim=1)

        # Apply masks
        encoder_tokens = encoder_tokens.masked_fill(encoder_mask.unsqueeze(-1), 0.)
        encoder_emb = encoder_emb.masked_fill(encoder_mask.unsqueeze(-1), 0.)
        mod_mask = mod_mask.masked_fill(encoder_mask, -1)

        # Rearrange encoder_mask for decoder cross-attention
        encoder_mask = encoder_mask.unsqueeze(1)

        return encoder_tokens, encoder_emb, encoder_mask, mod_mask

    def forward_predict(self, encoder_mod_dict: Dict[str, Dict[str, torch.Tensor]]) ->  Dict[str, Dict[str, torch.Tensor]]:
        """Modification of the ``forward()`` function to adapted for prediction, with support for batching

        Args:
            encoder_mod_dict (Dict[str, Dict[str, torch.Tensor]]): Encoder dictionary

        Returns:
            Dict[str, Dict[str, torch.Tensor]]: Updated encoder dictionary
        """
        # Form input
        B = list(encoder_mod_dict.values())[0]['tokens'].shape[0]

        encoder_tokens_all, emb_all, encoder_mask_all, mod_mask_all = self.concatenate_tensors(encoder_mod_dict)
        # Take max num encoder of tokens (although assuming it's the same everywhere would be better)
        num_encoder_tokens = (~encoder_mask_all.reshape(B, -1)).sum(dim=1).max()

        # Add arange multiplied by small constant to mask so they get sorted in a deterministic way
        mask_arange = torch.arange(encoder_mask_all.shape[1], device=encoder_mask_all.device).unsqueeze(0) * 1e-6
        ids_shuffle = torch.argsort(encoder_mask_all + mask_arange, dim=1)
        # ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :num_encoder_tokens]

        encoder_tokens = torch.gather(encoder_tokens_all, dim=1,
                                        index=repeat(ids_keep, "b n -> b n d", d=encoder_tokens_all.shape[2]))
        encoder_emb = torch.gather(emb_all, dim=1, index=repeat(ids_keep, "b n -> b n d", d=emb_all.shape[2]))
        encoder_mask = torch.gather(encoder_mask_all, dim=1, index=ids_keep)
        mod_mask = torch.gather(mod_mask_all, dim=1, index=ids_keep)

        encoder_tokens[encoder_mask] = 0.
        encoder_emb[encoder_mask] = 0.
        mod_mask[encoder_mask] = -1
        # Mask could be of shape 'b n1 n2' but not needed for masked_fill
        # This means this mask can then be re-used for decoder cross-attention
        encoder_mask = rearrange(encoder_mask, 'b n2 -> b 1 n2')

        return encoder_tokens, encoder_emb, encoder_mask, mod_mask


if __name__ == '__main__':
    single_mod = {"tensor": torch.rand(1, 128, 128), "tokens": torch.randint(0, 65536, (1, 8, 8))}
    test_mod_dict = {"iron": single_mod, "titan": single_mod}
    
    imgTokEmb = ImageTokenEncoderEmbedding(vocab_size=65536, patch_size=16, dim_tokens=768)
    out_dict = imgTokEmb(single_mod)
    print('finished!')