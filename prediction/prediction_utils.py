import torch
from einops import repeat
from typing import Union, Dict


def empty_img_modality(mod_dict: Dict[str, Dict[str, torch.Tensor]], key: str) -> Dict[str, Dict[str, torch.Tensor]]:
    """Creates an full input mask and empty target mask for a given modality key `key`. 

    Args:
        mod_dict (Dict[str, Dict[str, torch.Tensor]]): Modality  dictionary
        key (str): Modality key

    Returns:
        Dict[str, Dict[str, torch.Tensor]]: updated dictionary with new masks
    """
    # Input mask
    mod_dict[key]['input_mask'][:] = True
    
    # Target Mask
    mod_dict[key]['target_mask'][:] = False
    
    return mod_dict

def empty_seq_modality(mod_dict, key, s1_id=2):
    # To create an empty sequence, we suppose an input budget of 1, and the rest assigned to targets

    # Input tensor
    # Input is [S_1], target is [S_1] ...... [S_2]
    # (so [S_1] [S_1] ..... [S_2] when combined)
    mod_dict[key]['tokens'][:] = 0
    mod_dict[key]['tokens'][:,[0,1]] = s1_id # s1_id is id of the first position token ([S_1])
    mod_dict[key]['tokens'][:,-1] = s1_id + 1

    # Input mask
    # Set first token to input (i.e. 0), rest to target (i.e. 1)
    mod_dict[key]['input_mask'][:] = True
    mod_dict[key]['input_mask'][:,0] = False
    
    # Target Mask
    mod_dict[key]['target_mask'] = ~mod_dict[key]['input_mask']

    # Decoder attn mask
    # WARNING: Not needed / used in GenerationSampler, where causal mask is enforced
    # First token is input, not part of target
    mod_dict[key]['decoder_attention_mask'][:] = 1
    mod_dict[key]['decoder_attention_mask'][:, 0] = 0

    return mod_dict

def init_empty_target_modality(mod_dict: Dict[str, Dict[str, torch.Tensor]], modality_info: Dict[str, Dict[str, int]], domain: str, batch_size: int, num_tokens: int) -> Dict[str, Dict[str, torch.Tensor]]:
    """Initializes an empty target modality dictionary for a given domain. 
    Used to initialize target modality dictionaries for generation. 

    Args:
        mod_dict (Dict[str, Dict[str, torch.Tensor]]): Modality dicitonary.
        modality_info (Dict[str, Dict[str, int]]): Modality info.
        domain (str): Modality string.
        batch_size (int): Used batch size.
        num_tokens (int): Number of tokens.

    Raises:
        ValueError: If type of modality is not supported.

    Returns:
        Dict[str, Dict[str, torch.Tensor]]: Updated modality dictionary
    """
    device = mod_dict[domain]['tokens'].device
    if modality_info[domain]['type'] == 'img':
        # Initialize mod dict
        mod_dict[domain] = {
            'tensor': torch.zeros((batch_size, num_tokens), dtype=torch.int64, device=device),
            'tokens': torch.zeros((batch_size, num_tokens), dtype=torch.int64, device=device),
            'input_mask': torch.ones((batch_size, num_tokens), dtype=torch.bool, device=device),
            'target_mask': torch.zeros((batch_size, num_tokens), dtype=torch.bool, device=device),
        }
        # Set it to the correct values
        mod_dict = empty_img_modality(mod_dict, domain)
    elif modality_info[domain]['type'] == 'text':
        # Initialize mod dict
        mod_dict[domain] = {
            'text': [""] * batch_size,
            'tokens': torch.zeros((batch_size, num_tokens), dtype=torch.int32, device=device),
            'input_mask': torch.ones((batch_size, num_tokens), dtype=torch.bool, device=device),
            'target_mask': torch.zeros((batch_size, num_tokens), dtype=torch.bool, device=device),
            'decoder_attention_mask': torch.zeros((batch_size, num_tokens), dtype=torch.bool, device=device),
        }
        # Set it to the correct values 
        mod_dict = empty_seq_modality(mod_dict, domain, modality_info[domain]['vocab_pos_offset'])
    else:
        raise ValueError("At the moment only type 'img' or 'text' is supported!")
        
    return mod_dict

def init_full_input_modality(mod_dict: Dict[str, Dict[str, torch.Tensor]], modality_info: Dict[str, Dict[str, int]], domain: str) -> Dict[str, Dict[str, torch.Tensor]]:
    """Creates an empty input mask, a full target mask, and an empty decoder attention mask.

    Args:
        mod_dict (Dict[str, Dict[str, torch.Tensor]]): Modality dictionary.
        modality_info (Dict[str, Dict[str, int]]): Modality information.
        domain (str): Domain (modality). 

    Returns:
        Dict[str, Dict[str, torch.Tensor]]: Updated modality dictionary. 
    """
    device = mod_dict[domain]['tokens'].device
    # if modality_info[domain]["type"] == "img":
    #     batch_size, H, W = mod_dict[domain]['tokens'].shape
    #     # patch_size = modality_info[domain]['patch_size']
    #     num_tokens = H * W # (H // patch_size) * (W // patch_size)
    #     shape = (batch_size, num_tokens)
    # else:
    shape = mod_dict[domain]['tokens'].shape
    if 'input_mask' not in mod_dict[domain]:
        mod_dict[domain]['input_mask'] = torch.zeros(shape, dtype=torch.bool, device=device)
    if 'target_mask' not in mod_dict[domain]:
        mod_dict[domain]['target_mask'] = torch.ones(shape, dtype=torch.bool, device=device)
    if 'decoder_attention_mask' not in mod_dict[domain]:
        mod_dict[domain]['decoder_attention_mask'] = torch.zeros(shape, dtype=torch.bool, device=device)

    if modality_info[domain]['type'] == 'img':
        mod_dict[domain]['input_mask'][:] = False
        mod_dict[domain]['target_mask'][:] = True

    return mod_dict

def init_both_as_input_and_target(mod_dict: Dict[str, Dict[str, torch.Tensor]], modality_info: Dict[str, Dict[str, int]], domain: str) -> Dict[str, Dict[str, torch.Tensor]]:
    """Initializes the masks of a given ``domain`` modality both as input and target. 

    Args:
        mod_dict (Dict[str, Dict[str, torch.Tensor]]): Modality dictionary.
        modality_info (Dict[str, Dict[str, int]]):  Modality information.
        domain (str): Domain for mask change. 

    Returns:
        Dict[str, Dict[str, torch.Tensor]]: Updated modality dictionary.
    """
    device = mod_dict[domain]['tokens'].device
    # if modality_info[domain]["type"] == "img":
    #     batch_size, H, W = mod_dict[domain]['tokens'].shape
    #     # patch_size = modality_info[domain]['patch_size']
    #     num_tokens = H * W # (H // patch_size) * (W // patch_size)
    #     shape = (batch_size, num_tokens)
    # else:
    shape = mod_dict[domain]['tokens'].shape
    if 'input_mask' not in mod_dict[domain]:
        mod_dict[domain]['input_mask'] = torch.zeros(shape, dtype=torch.bool, device=device)
    if 'target_mask' not in mod_dict[domain]:
        mod_dict[domain]['target_mask'] = torch.zeros(shape, dtype=torch.bool, device=device)
    if 'decoder_attention_mask' not in mod_dict[domain]:
        mod_dict[domain]['decoder_attention_mask'] = None
    
    if modality_info[domain]['type'] == 'img':
        mod_dict[domain]['input_mask'][:] = False
        mod_dict[domain]['target_mask'][:] = False

    return mod_dict
    
def expand_to_batch(mod_dict: Dict[str, Dict[str, torch.Tensor]], batch_size: int) -> Dict[str, Dict[str, torch.Tensor]]:
    """Expands masks to batch.

    Args:
        mod_dict (Dict[str, Dict[str, torch.Tensor]]): Modality dictionary. 
        batch_size (int): Used batch size.

    Raises:
        ValueError: If found batch size differs from given batch size.

    Returns:
        Dict[str, Dict[str, torch.Tensor]]: Updated modality dictionary.
    """
    for mod, d in mod_dict.items():
        for k, v in d.items():
            if k in ['tensor', 'input_mask', 'target_mask', 'decoder_attention_mask', 'mask_valid']:
                B = v.shape[0]
                if B == 1:
                    mod_dict[mod][k] = repeat(v, "1 ... -> b ...", b=batch_size)
                elif B != batch_size:
                    raise ValueError(f"Invalid batch size: {B} instead of {batch_size}")
                
    return mod_dict

