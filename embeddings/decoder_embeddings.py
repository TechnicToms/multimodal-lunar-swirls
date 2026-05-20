import torch
from einops import repeat
import random
from typing import Dict, List, Tuple, Union, Optional
from .embedding_utils import *


class ImageTokenDecoderEmbedding(torch.nn.Module):
    """Embedding module for tokenized spatial inputs.
    """
    def __init__(self, vocab_size: int, patch_size: Union[int, Tuple[int,int]] = 16, dim_tokens: int = None, sincos_pos_emb: bool = True,
                 image_size: Union[int, Tuple[int]] = 256, share_embedding: bool = True, **kwargs):
        """Embedding module for tokenized spatial inputs.

        Args:
            vocab_size (int): Vocabulary size
            patch_size (int | tuple[int,int], optional): Int or tuple of the patch size over the full image size.. Defaults to 16.
            dim_tokens (int, optional): Dimension of output tokens. Can be set using init method.. Defaults to None.
            sincos_pos_emb (bool, optional): Set to True (default) to use fixed 2D sin-cos positional embeddings. Defaults to True.
            image_size (int | tuple[int], optional): Default image size. Used to initialize size of positional embeddings.. Defaults to 256.
            share_embedding (bool, optional): Set to True to share input and output embedding weights. Defaults to True.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.patch_size = pair(patch_size)
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb
        self.image_size = pair(image_size)
        self.num_patches = (self.image_size[0] // self.patch_size[0]) * (self.image_size[1] // self.patch_size[1])
        self.share_embedding = share_embedding

        if self.dim_tokens is not None:
            self.init(dim_tokens=dim_tokens)

    def init(self, dim_tokens: int = 768, init_std=0.02):
        """
        Initialize parts of module that are dependent on dimension of tokens.
        Should be called when setting up FourM.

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
            self.register_buffer("pos_emb", pos_emb)
        else:
            self.pos_emb = torch.nn.Parameter(torch.zeros(1, (h_posemb * w_posemb), self.dim_tokens))
            torch.nn.init.normal_(self.pos_emb, std=init_std)

        self.mod_emb = torch.nn.Parameter(torch.zeros(1, 1, self.dim_tokens))
        torch.nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding (not needed if only masked tokens are given as input, but can be useful to train Token Critic)
        self.token_emb = torch.nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.dim_tokens)

        # Output projection layer
        self.to_logits = torch.nn.Linear(self.dim_tokens, self.vocab_size, bias=False)

        if self.share_embedding:
            # Share input and output embedding weights
            self.to_logits.weight = self.token_emb.weight

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward_embed(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the embedding module, transforming tokenized spatial inputs to embeddings.
        Creates corresponding modality and positional embeddings and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict, with at least the following key:
                - 'tokens' (torch.Tensor): Modality tokens for each batch (e.g. from tokenized images). Shape (B, H, W) where B is the batch size, H and W are height and width after tokenization.


        Returns:
            Dict[str, torch.Tensor]: Modality dict with added keys:
                - 'x' (torch.Tensor): Embedded token sequence, which is replaced by mask tokens in the 4M decoder. Shape (B, H*W, D) where D is the embedding dimension.
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the token sequence. Shape (B, H*W, D).
                - 'ids' (torch.Tensor): Reshaped token sequence from input dict, flattened in the spatial dimensions. Shape (B, H*W).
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
        d['ids'] = ids
        return d

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through output projection layer, transforming sequence of embeddings to logits.

        Args:
            x (torch.Tensor): Output tokens from the decoder. Shape (B, M, D)
        
        Returns:
            torch.Tensor: Logits for each token in the sequence. Shape (B, M, V)
        """
        logits = self.to_logits(x)
        return logits


class SequenceDecoderEmbedding(torch.nn.Module):
    def __init__(self, vocab_size: int, max_length: int, dim_tokens: Optional[int] = None, sincos_pos_emb: bool = True, max_sincos_pos_emb: int = 512, padding_idx: int = 0, share_embedding: bool = True,**kwargs):
        """Embedding module for sequence inputs, like captions or a sequence of objects.

        Args:
            vocab_size: Vocabulary size
            max_length: Maximum number of tokens in the sequence
            dim_tokens: Dimension of output tokens. Can be set using init method.
            sincos_pos_emb: Set to True (default) to use fixed 1D sin-cos positional embeddings
            padding_idx: Padding index for word embedding
            share_embedding: Set to True to share input and output embedding weights
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.dim_tokens = dim_tokens
        self.sincos_pos_emb = sincos_pos_emb
        self.padding_idx = padding_idx
        self.max_sincos_pos_emb = max_sincos_pos_emb
        self.share_embedding = share_embedding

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
            # Get all posembs, than truncate up to max length
            pos_emb = build_1d_sincos_posemb(max_len=self.max_sincos_pos_emb, embed_dim=self.dim_tokens)[:self.max_length]
            self.register_buffer("pos_emb", pos_emb)
        else:
            self.pos_emb = torch.nn.Parameter(torch.zeros(1, self.max_length, self.dim_tokens))
            torch.nn.init.normal_(self.pos_emb, std=init_std)

        self.mod_emb = torch.nn.Parameter(torch.zeros(1, 1, self.dim_tokens))
        torch.nn.init.normal_(self.mod_emb, std=init_std)

        # Token embedding
        self.token_emb = torch.nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.dim_tokens, padding_idx=self.padding_idx)

        # Output projection layer
        self.to_logits = torch.nn.Linear(self.dim_tokens, self.vocab_size, bias=False)

        if self.share_embedding:
            # Share input and output embedding weights
            self.to_logits.weight = self.token_emb.weight
    
    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward_embed(self, d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through embedding module, transforming sequence of ids to sequence of embeddings.
        Creates corresponding modality and positional embeddings and adds them to the dict.

        Args:
            d (Dict[str, torch.Tensor]): Modality dict, with at least the following keys:
                - 'tokens' (torch.Tensor): Token sequence for each batch. Shape (B, L) where B is the batch size and L is the sequence length.
                - 'target_mask' (torch.Tensor): Mask for valid tokens in the target sequence (set to 0 for valid tokens and 1 otherwise). Shape (B, L).

        Returns:
            Dict[str, torch.Tensor]: Modality dict with added keys:
                - 'x' (torch.Tensor): Embedded token sequence. Shape (B, L, D) where D is the embedding dimension.
                - 'emb' (torch.Tensor): Sum of positional and modality embeddings for the target sequence. Shape (B, L, D).
                - 'ids' (torch.Tensor): Original token sequence from input dict. Shape (B, L).
        """
        ids = d['tokens']
        B = ids.shape[0]
        assert self.dim_tokens is not None, 'Need to call init(dim_tokens) function first'

        # Map to embedding
        x = self.token_emb(ids)

        expanded_pos_emb = repeat(self.pos_emb, "() n d -> b n d", b=B)

        # Target pos encoding
        target_mask = d['target_mask']
        target_pos_id = (~target_mask).int().cumsum(dim=1) - 1
        target_pos_id[target_mask] = 0
        # Sometimes target sequence is over max length, it will be truncated in decoder
        target_pos_id[target_pos_id >= self.max_length] = 0
        target_pos_emb = torch.gather(expanded_pos_emb, dim=1, index=repeat(target_pos_id, "b n -> b n d", d=expanded_pos_emb.shape[2]))
        target_pos_emb[target_mask] = 0

        x_emb = target_pos_emb + self.mod_emb

        d['x'] = x
        d['emb'] = x_emb
        
        # Shift targets left for next-token prediction, protecting against empty sequences
        if d['tokens'].shape[1] > 0:
            shifted_ids = torch.roll(d['tokens'], shifts=-1, dims=1)
            shifted_ids[:, -1] = self.padding_idx
            d['ids'] = shifted_ids
        else:
            d['ids'] = d['tokens'].clone()

        return d

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through output projection layer, transforming sequence of embeddings to logits.

        Args:
            x (torch.Tensor): Output tokens from the decoder. Shape (B, M, D)
        
        Returns:
            torch.Tensor: Logits for each token in the sequence. Shape (B, M, V)
        """
        logits = self.to_logits(x)
        return logits


class Merge4Decoder(torch.nn.Module):
    def __init__(self, modality_info: Dict[str, Dict[str, int]], decoder_embeddings: torch.nn.ModuleDict, decoder_causal_mask: bool = False,
                 decoder_sep_mask: bool = True, dim: int=768) -> None:
        """Merges all modalities into one stream for the decoder dictionary.
        
        Args:
            modality_info (dict[str, dict[str, int]]): Used modality infos
            decoder_embeddings (torch.nn.ModuleDict): Dict of embedding modules, that should be used for decoder
            decoder_causal_mask (bool, optional): If causal mask should be used. Defaults to False.
            decoder_sep_mask (bool, optional): If separation mask should be used. Defaults to True.
            dim (int, optional): Embedding dim. Defaults to 768.
        """
        super(Merge4Decoder, self).__init__()
        self.modality_info = modality_info
        self.decoder_causal_mask = decoder_causal_mask
        self.decoder_sep_mask = decoder_sep_mask
        
        self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, dim))
        
        self.decoder_embeddings = decoder_embeddings

    def concatenate_tensors(self, mod_dict: Dict[str, Dict[str, torch.Tensor]]) -> Tuple[torch.Tensor]:
        """ Concatenate tensors from different modalities.

        Args:
            mod_dict (dict[str, dict[str, torch.Tensor]]): Dictionary of tensors from different modalities.

        Returns:
            tuple: all_tokens, all_embeddings, all_masks, all_target_ids, all_attention_masks, all_modalities_masks
        """
        all_tokens, all_target_ids, all_embeddings, all_masks, all_attention_masks, all_modalities_masks = [], [], [], [], [], []
        
        # Shuffle order in which modalities are provided (useful for modality causal mask)
        mod_dict = {mod: d for mod, d in random.sample(sorted(mod_dict.items()), len(mod_dict))}
        
        for mod, d in mod_dict.items():
            if self.modality_info[mod]['type'] == 'text':
                # Teacher forcing: feed actual embedded text tokens
                all_tokens.append(d['x']) 
            else:
                # Replace image tokens with the mask token
                all_tokens.append(torch.zeros_like(d['x']) + self.mask_token) 
                
            all_target_ids.append(d['ids'])
            all_embeddings.append(d['emb'])
            all_masks.append(d['target_mask'])
            all_attention_masks.append(d['decoder_attention_mask'])
            all_modalities_masks.append(torch.full_like(d['ids'], self.modality_info[mod]['id'], dtype=torch.int16))

        all_tokens = torch.cat(all_tokens, dim=1)
        all_embeddings = torch.cat(all_embeddings, dim=1)
        all_masks = torch.cat(all_masks, dim=1)
        all_target_ids = torch.cat(all_target_ids, dim=1)
        all_attention_masks = torch.cat(all_attention_masks, dim=1)
        all_modalities_masks = torch.cat(all_modalities_masks, dim=1)

        return all_tokens, all_embeddings, all_masks, all_target_ids, all_attention_masks, all_modalities_masks        

    def adapt_decoder_attention_mask(self, decoder_attention_mask: torch.Tensor, mod_mask: torch.Tensor=None) -> torch.Tensor:
        """
        Transforms the compressed decoder attention mask to a full attention mask based on the specified constraints.

        Args:
            decoder_attention_mask (torch.Tensor): Initial attention mask indicating attention constraints. Shape (B, M) where M is the number of the decoder tokens.
            mod_mask (torch.Tensor, optional): Modality mask to separate attention masks per modality. Shape (B, M)

        Returns:
            torch.Tensor: Adapted attention mask. Shape (B, M, M) where M is the number of the decoder tokens.
        """
        B, N = decoder_attention_mask.shape

        if self.decoder_causal_mask:
            # For causal mode, tokens can only attend to preceding tokens and themselves.
            causal_mask = torch.ones((N, N), dtype=torch.bool, device=decoder_attention_mask.device).triu(1)
            causal_mask = repeat(causal_mask, "n1 n2 -> b n1 n2", b=B)
            adapted_attention_mask = causal_mask
        else:
            # Create a robust Prefix-LM mask
            is_target = (decoder_attention_mask > 0)
            
            # --- FIX: Change triu(0) back to triu(1) ---
            # Query t can now see Key <= t (it needs to see itself to predict the NEXT token)
            strict_causal_mask = torch.ones((N, N), dtype=torch.bool, device=decoder_attention_mask.device).triu(1)
            strict_causal_mask = repeat(strict_causal_mask, "n1 n2 -> b n1 n2", b=B)
            
            # Input sequence tokens can see all other input tokens, but are blocked from target tokens
            input_query_mask = repeat(is_target, "b n2 -> b n1 n2", n1=N) 
            
            # Combine masks: Input tokens use bidirectional mask, Target tokens use causal mask
            is_target_query = rearrange(is_target, "b n1 -> b n1 1")
            adapted_attention_mask = torch.where(is_target_query, strict_causal_mask, input_query_mask)

        if self.decoder_sep_mask:
            # Separate attention between tokens based on their modality using mod_mask.
            sep_mask = repeat(mod_mask, "b n2 -> b n1 n2", n1=N) != repeat(mod_mask, "b n1 -> b n1 n2", n2=N)
            adapted_attention_mask = adapted_attention_mask | sep_mask

        return adapted_attention_mask

    def forward(self, decoder_mod_dict: Dict[str, Dict[str, torch.Tensor]], num_decoder_tokens: int) -> Tuple[torch.Tensor]:
        """Concatenates and mask decoder tensors based on provided modality information.

        This function consolidates decoder tokens from multiple modalities, selects a specified number of them based on modality information, and applies appropriate masking.

        Args:
            decoder_mod_dict (dict): Dictionary containing tensors for different modalities.
                                     It is expected to have keys for each modality and values containing the modalities' associated tensors.
            num_decoder_tokens (int): Number of decoder tokens to retain after masking.

        Returns:
            tuple:
                - decoder_tokens (torch.Tensor): Selected decoder tokens from all modalities. Shape (B, M, D) where M is the number of selected decoder tokens.
                - decoder_emb (torch.Tensor): Corresponding embeddings for decoder tokens. Shape (B, M, D)
                - decoder_mask (torch.Tensor): A boolean mask indicating which decoder tokens are valid (set to 0 for valid tokens, 1 otherwise). Shape (B, 1, M)
                - target_ids (torch.Tensor): IDs of the target tokens corresponding to the decoder tokens. Shape (B, M)
                - decoder_attention_mask (torch.Tensor): Mask for the decoder self-attention layers. Shape (B, M, M)
                - mod_mask (torch.Tensor): An integer mask marking the modality type for each decoder token (with -1 indicating unassigned pad tokens). Shape (B, M)
        """        
        # decoder_mask and target_mask are equivalent, we rename it here to harmonize with forward_mask_encoder
        decoder_tokens_all, emb_all, decoder_mask_all, target_ids_all, decoder_attention_mask_all, mod_mask_all = self.concatenate_tensors(decoder_mod_dict)

        # Add arange multiplied by small constant to mask so they get sorted in a deterministic way
        mask_arange = torch.arange(decoder_mask_all.shape[1], device=decoder_mask_all.device).unsqueeze(0) * 1e-6
        ids_shuffle = torch.argsort(decoder_mask_all + mask_arange, dim=1)
        # ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :num_decoder_tokens]

        decoder_tokens = torch.gather(decoder_tokens_all, dim=1, index=repeat(ids_keep, "b n -> b n d", d=decoder_tokens_all.shape[2]))
        decoder_emb = torch.gather(emb_all, dim=1, index=repeat(ids_keep, "b n -> b n d", d=emb_all.shape[2]))
        decoder_mask = torch.gather(decoder_mask_all, dim=1, index=ids_keep)
        target_ids = torch.gather(target_ids_all, dim=1, index=ids_keep)
        decoder_attention_mask = torch.gather(decoder_attention_mask_all, dim=1, index=ids_keep)
        mod_mask = torch.gather(mod_mask_all, dim=1, index=ids_keep)

        decoder_tokens[decoder_mask] = 0.
        decoder_emb[decoder_mask] = 0.
        target_ids[decoder_mask] = 0
        decoder_attention_mask = self.adapt_decoder_attention_mask(decoder_attention_mask, mod_mask)
        mod_mask[decoder_mask] = -1

        # This means this mask can then be re-used for decoder cross-attention
        decoder_mask = rearrange(decoder_mask, 'b n2 -> b 1 n2')
        
        return decoder_tokens, decoder_emb, decoder_mask, target_ids, decoder_attention_mask, mod_mask

    def forward_predict(self, decoder_mod_dict: Dict[str, Dict[str, torch.Tensor]], target_mod: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Modification of the ``forward()`` function for MaskGIT generation, with support for batching.

        Args:
            decoder_mod_dict (Dict[str, Dict[str, torch.Tensor]]): Modality dictionary.
            target_mod (str): Target modality.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: decoder_tokens, decoder_emb, decoder_mask, mod_mask, mod_pos
        """
        d = decoder_mod_dict[target_mod]
        decoder_tokens_all = torch.zeros_like(d['x']) + self.mask_token
        emb_all = d['emb']
        decoder_mask_all = d['target_mask']
        B = decoder_tokens_all.shape[0] # Get batch size
        mod_mask_all = torch.full_like(d['ids'], self.modality_info[target_mod]['id'], dtype=torch.int16)
        mod_pos_all = torch.arange(d['x'].shape[1], device=d['x'].device).unsqueeze(0)
        mod_pos_all = repeat(mod_pos_all, '1 n -> b n', b=B) # Added: Expansion for batching
        num_decoder_tokens = (~decoder_mask_all[0]).sum()  # Adapted for batching / Assumes num_decoder_tokens is the same across the batch


        # Add arange multiplied by small constant to mask so they get sorted in a deterministic way
        mask_arange = torch.arange(decoder_mask_all.shape[1], device=decoder_mask_all.device).unsqueeze(0) * 1e-6
        ids_shuffle = torch.argsort(decoder_mask_all + mask_arange, dim=1)
        # ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :num_decoder_tokens]

        decoder_tokens = torch.gather(decoder_tokens_all, dim=1, index=repeat(ids_keep, "b n -> b n d", d=decoder_tokens_all.shape[2]))
        decoder_emb = torch.gather(emb_all, dim=1, index=repeat(ids_keep, "b n -> b n d", d=emb_all.shape[2]))
        decoder_mask = torch.gather(decoder_mask_all, dim=1, index=ids_keep)
        mod_mask = torch.gather(mod_mask_all, dim=1, index=ids_keep)
        mod_pos = torch.gather(mod_pos_all, dim=1, index=ids_keep)

        decoder_tokens[decoder_mask] = 0.
        decoder_emb[decoder_mask] = 0.
        mod_mask[decoder_mask] = -1

        return decoder_tokens, decoder_emb, decoder_mask, mod_mask, mod_pos


if __name__ == '__main__':
    single_mod = {"tensor": torch.rand(1, 128, 128), "tokens": torch.randint(0, 65536, (1, 8, 8))}
    test_mod_dict = {"iron": single_mod, "titan": single_mod}
    
    imgTokEmb = ImageTokenDecoderEmbedding(vocab_size=65536, patch_size=16, dim_tokens=768, image_size=128)
    out_dict = imgTokEmb.forward_embed(single_mod)
    
    print('finished!')