import torch
import torch.nn.functional as F

from typing import Dict, List, Tuple, Union

from embeddings.decoder_embeddings import ImageTokenDecoderEmbedding

PAD_ID = 0

def modality_loss(y: torch.Tensor, decoder_embeddings: Dict[str, ImageTokenDecoderEmbedding], target_ids: torch.Tensor, decoder_mod_dict: Dict[str, Dict[str, Union[str, int, list]]], decoder_mod_mask: torch.Tensor, modality_info: Dict[str, Dict[str, Union[str, int, list]]]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Computes the modality-wise loss.

    Args:
        y (torch.Tensor): Decoder tokens. Shape (B, M, D).
        decoder_embeddings (dict[str, ImageTokenDecoderEmbedding]): Embedding module for the decoder
        target_ids (torch.Tensor): Ground truth token IDs. Shape (B, M).
        decoder_mod_dict (dict): Dictionary containing tensor information for each modality in the decoder.
        decoder_mod_mask (torch.Tensor): Mask indicating which tokens belong to which modality. Shape (B, M).
        modality_info (dict): Dictionary of used modalities.

    Returns:
        Tuple[torch.Tensor, Dict[str, torch.Tensor]]: Total modality loss and dictionary of loss for each modality.
    """       
    mod_loss = {}
    for mod, d in decoder_mod_dict.items():
        idx = modality_info[mod]["id"]
        logits: torch.Tensor = decoder_embeddings[mod].forward_logits(y[decoder_mod_mask == idx])
        if logits.numel() == 0:
            mod_loss[mod] = torch.tensor(0.0, device=logits.device, dtype=torch.float32)
        else:
            # Add ignore_index=PAD_ID here
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), 
                target_ids[decoder_mod_mask == idx].long().flatten(), 
                reduction='mean', 
                ignore_index=PAD_ID
            )
            mod_loss[mod] = loss

    # Instead of: loss = sum(mod_loss.values()) / len(mod_loss)
    # Try Global Token Normalization:
    total_tokens = decoder_mod_mask.numel()
    total_loss = 0
    for mod, loss in mod_loss.items():
        num_mod_tokens = (decoder_mod_mask == modality_info[mod]["id"]).sum()
        # Weigh the loss by the fraction of tokens it represents
        total_loss += loss * (num_mod_tokens / total_tokens)

    return total_loss, mod_loss

def token_loss(y: torch.Tensor, decoder_embeddings: Dict[str, ImageTokenDecoderEmbedding], target_ids: torch.Tensor, decoder_mod_dict: Dict[str, Dict[str, Union[str, int, list]]], decoder_mod_mask: torch.Tensor, modality_info: Dict[str, Dict[str, Union[str, int, list]]]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Computes the token-wise loss.

    Args:
        y (torch.Tensor): Decoder tokens. Shape (B, M, D).
        decoder_embeddings (dict[str, ImageTokenDecoderEmbedding]): Embedding module for the decoder
        target_ids (torch.Tensor): Ground truth token IDs. Shape (B, M).
        decoder_mod_dict (dict): Dictionary containing tensor information for each modality in the decoder.
        decoder_mod_mask (torch.Tensor): Mask indicating which tokens belong to which modality. Shape (B, M).
        modality_info (dict): Dictionary of used modalities.

    Returns:
        Tuple[torch.Tensor, Dict[str, torch.Tensor]]: Total token loss and dictionary of loss for each modality.
    """        
    mod_loss = {}
    mod_count = {}

    for mod, d in decoder_mod_dict.items():
        idx = modality_info[mod]["id"]
        logits: torch.Tensor = decoder_embeddings[mod].forward_logits(y[decoder_mod_mask == idx])
        if logits.numel() == 0:
            mod_loss[mod] = torch.tensor(0.0, device=logits.device, dtype=torch.float32)
            mod_count[mod] = 0
        else:
            # Add ignore_index=PAD_ID here
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), 
                target_ids[decoder_mod_mask == idx].long().flatten(), 
                reduction='mean', 
                ignore_index=PAD_ID
            )
            mod_loss[mod] = loss
            # Crucial: Only count non-padding tokens for the weighted average!
            valid_tokens = (target_ids[decoder_mod_mask == idx] != PAD_ID).sum().item()
            mod_count[mod] = valid_tokens

    loss = sum([mod_loss[mod] * mod_count[mod] for mod in mod_loss.keys()]) / sum(mod_count.values())

    return loss, mod_loss
