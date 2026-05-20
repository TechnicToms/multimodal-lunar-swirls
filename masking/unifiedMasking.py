import math
import random
from typing import Dict, List, Optional, Tuple, Union, Any
from copy import deepcopy
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch.distributions import Dirichlet


def to_2tuple(x):
    """Convert input to a 2-tuple"""
    if isinstance(x, tuple):
        return x
    return (x, x)

def get_transform_key(mod_name):
    """Get the transformed key name for a modality"""
    # This is a simple implementation - adjust based on your actual transformation logic
    return mod_name

def sample_cosine(min_val: float = 0, max_val: float =1) -> float:
    """Sample a value from a cosine distribution between min_val and max_val

    Args:
        min_val: Minimum value
        max_val: Maximum value

    Returns:
        Sampled value
    """
    return min_val + 0.5 * (max_val - min_val) * (1 + math.cos(math.pi * random.uniform(0, 1)))

def sample_uniform(min_val: float = 0, max_val: float =1) -> float:
    """Sample a value from a uniform distribution between min_val and max_val

    Args:
        min_val: Minimum value
        max_val: Maximum value

    Returns:
        Sampled value
    """
    return random.uniform(min_val, max_val)

def simple_span_masking(sequence: torch.Tensor, keep_prob: float, pos_offset: int = 0) -> Tuple[List[int], List[int]]:
    """Span masking for a sequence

    Args:
        sequence: Sequence to mask
        keep_prob: Probability of keeping a token
        pos_offset: Offset to add to position tokens to avoid vocabulary collision

    Returns:
        Masked input sequence and masked target sequence
    """
    sequence_length = len(sequence.tolist())
    # False for keep, True for mask
    masks = torch.rand(sequence_length) > keep_prob  # True = mask, False = keep
    masks = masks.tolist()

    input_sequence = []
    target_sequence = []

    prev_mask = False
    position_count = 0
    for token, mask in zip(sequence, masks):
        token_val = token.item() if isinstance(token, torch.Tensor) else token
        if not mask:  # Keep this token (not masked)
            input_sequence.append(token_val)
            prev_mask = False
        else:  # Mask this token
            if not prev_mask:  # Start of a new masked span
                position_count += 1
                position_token = pos_offset + position_count  # Use position ID with offset
                input_sequence.append(position_token)
                target_sequence.append(position_token)
            target_sequence.append(token_val)
            prev_mask = True
    
    return input_sequence, target_sequence


class UnifiedMasking(object):
    def __init__(self, modality_info: Dict[str, Dict[str, str]], input_tokens_range: Union[int, Tuple[int, int]], target_tokens_range: Optional[Union[int, Tuple[int, int]]], max_tries: int = 100, sampling_weights: Optional[List[float]] = None):
        """Performs masking on a dict of modalities (image and text modalities only)

        Args:
            modality_info (Dict[str, Dict[str, str]]): Dict with the modalities and their corresponding information Supported types: 'img' and 'text'
            input_tokens_range (Union[int, Tuple[int, int]]): Range of number of tokens to mask in the input
            target_tokens_range (Union[int, Tuple[int, int]]): Range of number of tokens to mask in the target
            max_tries (int): Maximum number of tries to find a valid token budgets
            sampling_weights (Optional[List[float]]): Sampling weights for the mixture of Dirichlet distributions
        """
        self.input_tokens_range = to_2tuple(input_tokens_range)
        self.target_tokens_range = to_2tuple(target_tokens_range) if target_tokens_range is not None else None
        self.modality_info = modality_info
        self.num_modalities = len(modality_info)
        self.max_tries = max_tries
        self.min_tokens = torch.tensor([mod['min_tokens'] for mod in modality_info.values()])
        self.max_tokens = torch.tensor([mod['max_tokens'] for mod in modality_info.values()])
        self.mod_is_img = torch.tensor([mod['type'] == 'img' for mod in modality_info.values()])

        # Dirichlet sampling (supports a mixture of multiple Dirichlet distributions)
        eps = 1e-9
        input_alphas = torch.tensor([mod["input_alphas"] for mod in modality_info.values()])
        input_alphas = rearrange(input_alphas, "nmod nmix -> nmix nmod")
        self.input_dirichlets = [Dirichlet(torch.clamp(input_alpha, min=eps)) for input_alpha in input_alphas]
        target_alphas = torch.tensor([mod["target_alphas"] for mod in modality_info.values()])
        target_alphas = rearrange(target_alphas, "nmod nmix -> nmix nmod")
        self.target_dirichlets = [Dirichlet(torch.clamp(target_alpha, min=eps)) for target_alpha in target_alphas]
        assert(len(self.input_dirichlets) == len(self.target_dirichlets))
        self.num_dirichlets = len(self.input_dirichlets)
        if sampling_weights is not None:
            assert len(sampling_weights) == self.num_dirichlets
            self.sampling_weights = torch.tensor(sampling_weights)
        else:
            self.sampling_weights = None

        # Text masking parameters
        self.keep_prob_decay_factor = 0.9
        self.pad_id = 0
        self.unk_id = 1
        self.eos_id = 2
        self.sos_id = 3
        
    def input_token_budget(self, num_input_tokens, dir_idx=0):
        """Sample a token budget for the input

        Args:
            num_input_tokens: Number of tokens in the input

        Returns:
            Token budget for the input
        """
        # Get the number of tokens for each modality
        for i in range(self.max_tries):
            input_token_budget = (self.input_dirichlets[dir_idx].sample() * num_input_tokens).floor().int()
            diff = num_input_tokens - input_token_budget.sum()
            # Adds the remaining tokens by sampling from the Dirichlet and taking the argmax
            # This avoids adding tokens to modalities that shouldn't be sampled (i.e. with alphas ~=0)
            input_token_budget += torch.bincount(self.input_dirichlets[dir_idx].sample_n(diff).argmax(dim=-1), minlength=len(input_token_budget))

            # If token budget is over max tokens for a given modality, set it to max
            input_token_budget = torch.clamp(input_token_budget, max=self.max_tokens)

            if (input_token_budget >= self.min_tokens).all():
                return input_token_budget.tolist()

        print(f"More than max tries for input!")
        # Force the budget to respect minimum bounds to avoid empty sequences
        input_token_budget = torch.maximum(input_token_budget, self.min_tokens)
        return input_token_budget.tolist()

    def target_token_budget(self, input_token_budget, num_target_tokens, dir_idx=0):
        """Sample a token budget for the target

        Args:
            input_token_budget: Token budget for the input
            num_target_tokens: Number of tokens in the target

        Returns:
            Token budget for the target
        """
        # We don't reduce the number of tokens for sequence based tasks
        max_tokens_remaining = torch.where(self.mod_is_img, self.max_tokens - torch.tensor(input_token_budget), self.max_tokens)
        max_tokens_remaining = torch.max(self.min_tokens, max_tokens_remaining)
        for i in range(self.max_tries):
            target_token_budget = (self.target_dirichlets[dir_idx].sample() * num_target_tokens).floor().int()
            diff = num_target_tokens - target_token_budget.sum()
            # Adds the remaining tokens by sampling from the Dirichlet and taking the argmax
            # This avoids adding tokens to modalities that shouldn't be sampled (i.e. with alphas ~=0)
            target_token_budget += torch.bincount(self.target_dirichlets[dir_idx].sample((diff,)).argmax(dim=-1), minlength=len(target_token_budget))

            # If token budget is over max tokens for a given modality, set it to max
            target_token_budget = torch.clamp(target_token_budget, max=max_tokens_remaining)

            if (target_token_budget >= self.min_tokens).all():
                return target_token_budget.tolist()

        print(f"More than max tries for target!")
        # Force the budget to respect minimum bounds to avoid empty sequences
        target_token_budget = torch.maximum(target_token_budget, self.min_tokens)
        return target_token_budget.tolist()

    def image_mask(self, data_dict: Dict[str, torch.Tensor], num_tokens: int, input_budget: int, target_budget: int) -> Dict[str, torch.Tensor]:
        """Applies input and target masking to an image tensor
        
        Supports batched inputs where masks are generated independently for each sample in the batch.

        Args:
            data_dict: Dictionary containing the image tensor and other relevant information
            num_tokens: Number of tokens in the tensor
            input_budget: Token budget for the input
            target_budget: Token budget for the target

        Returns:
            Dictionary containing the masked image tensor, the input mask, the target mask, and the decoder attention mask
        """
        # Check if we have batched data by looking for 'tokens' key with batch dimension
        # Assume batched if any tensor in data_dict has more than 1 dimension and first dim > 1
        is_batched = False
        batch_size = 1
        
        # Try to infer batch size from data_dict
        for key, value in data_dict.items():
            if isinstance(value, torch.Tensor) and value.dim() >= 2:
                batch_size = value.shape[0]
                is_batched = True
                break
        
        if is_batched:
            # Batched processing: generate independent random shuffles for each sample
            noise = torch.rand(batch_size, num_tokens)
            ids_shuffle = torch.argsort(noise, dim=1)

            input_mask = torch.ones(batch_size, num_tokens, dtype=torch.bool)
            input_mask[:, :input_budget] = 0
            input_mask = torch.gather(input_mask, dim=1, index=ids_shuffle)

            if target_budget is None:
                target_mask = ~input_mask
            else:
                target_mask = torch.ones(batch_size, num_tokens, dtype=torch.bool)
                target_mask[:, input_budget:input_budget + target_budget] = 0
                target_mask = torch.gather(target_mask, dim=1, index=ids_shuffle)

            decoder_attention_mask = torch.zeros(batch_size, num_tokens, dtype=torch.int)
            # For each sample in batch, find first mask token
            for b in range(batch_size):
                first_mask_token = torch.argmin(target_mask[b] + torch.arange(target_mask.shape[1], device=target_mask.device) * 1e-6)
                decoder_attention_mask[b, first_mask_token] = (~target_mask[b]).sum()  # Equiv. to target budget
        else:
            # Unbatched processing (original implementation)
            noise = torch.rand(num_tokens)
            ids_shuffle = torch.argsort(noise, dim=0)

            input_mask = torch.ones(num_tokens, dtype=torch.bool)
            input_mask[:input_budget] = 0
            input_mask = torch.gather(input_mask, dim=0, index=ids_shuffle)

            if target_budget is None:
                target_mask = ~input_mask
            else:
                target_mask = torch.ones(num_tokens, dtype=torch.bool)
                target_mask[input_budget:input_budget + target_budget] = 0
                target_mask = torch.gather(target_mask, dim=0, index=ids_shuffle)

            decoder_attention_mask = torch.zeros(num_tokens, dtype=torch.int)
            first_mask_token = torch.argmin(target_mask + torch.arange(target_mask.shape[0], device=target_mask.device) * 1e-6)
            decoder_attention_mask[first_mask_token] = (~target_mask).sum()  # Equiv. to target budget

        data_dict['input_mask'] = input_mask.to(data_dict['tokens'].device)
        data_dict['target_mask'] = target_mask.to(data_dict['tokens'].device)
        data_dict['decoder_attention_mask'] = decoder_attention_mask.to(data_dict['tokens'].device)
        return data_dict

    def sequence_token_mask(self, data_dict: Dict[str, torch.Tensor], max_tokens: int, input_budget: int, target_budget: int, keep_scheme: str, vocab_offset: int):
        """Applies input and target masking to a sequence of tokens (e.g. position global tokens)
        The keep probability is sampled from a cosine schedule and does not depend on the number of tokens in the sequence.
        If the keep probability results in a sequence that is too long, then it is lowered until the sequence is short enough.
        
        Supports batched inputs where tokens has shape (batch_size, seq_len).

        Args:
            data_dict: Dictionary containing 'tokens' tensor of shape (batch_size, seq_len) or (seq_len,)
            max_tokens: Maximum number of tokens in the sequence
            input_budget: Token budget for the input
            target_budget: Token budget for the target
            keep_scheme: Scheme for sampling the keep probability
            vocab_offset: Offset to avoid overlap with sentinel tokens

        Returns:
            Dictionary containing the masked sequence tensor, the input mask, the target mask, and the decoder attention mask
        """
        seq_ids = data_dict['tokens'].clone()

        # Handle both batched and unbatched inputs
        if seq_ids.dim() == 1:
            seq_ids = seq_ids.unsqueeze(0)
            is_batched = False
        else:
            is_batched = True
        
        batch_size = seq_ids.shape[0]
        # Max length needs to fit: input_budget positions + target_budget positions
        max_length = input_budget + (target_budget if target_budget is not None else max_tokens)
        
        # Initialize output tensors for the entire batch
        tensor = torch.ones(batch_size, max_length, dtype=torch.int) * self.pad_id
        input_mask = torch.ones(batch_size, max_length, dtype=torch.bool)
        target_mask = torch.ones(batch_size, max_length, dtype=torch.bool)
        decoder_attention_mask = torch.zeros(batch_size, max_length, dtype=torch.int)
        
        # Process each sample in the batch
        for b in range(batch_size):
            seq_ids_sample = seq_ids[b]
            
            # If input budget is 0, treat it as if the whole sequence is completely masked
            if input_budget == 0:
                keep_prob = 0.
                input_seq_ids = []
                _, target_seq_ids = simple_span_masking(seq_ids_sample, keep_prob, pos_offset=vocab_offset)
            else:
                if keep_scheme == 'random':
                    # Force a 50% chance to completely mask the sequence so it learns unconditional left-to-right generation
                    keep_prob = 0.0 if random.random() < 0.5 else sample_uniform(0, 1)
                elif keep_scheme == 'all':
                    keep_prob = 1.0
                elif keep_scheme == 'binary':
                    keep_prob = random.choice([0., 1.])
                else:
                    raise ValueError(f"Invalid keep scheme for sequence masking: {keep_scheme}")

                input_seq_ids, target_seq_ids = simple_span_masking(seq_ids_sample, keep_prob, pos_offset=vocab_offset)
                # Keep lowering the keep_prob while we are over-budget
                while len(input_seq_ids) > input_budget:
                    keep_prob = keep_prob * self.keep_prob_decay_factor
                    input_seq_ids, target_seq_ids = simple_span_masking(seq_ids_sample, keep_prob, pos_offset=vocab_offset)

            # Set input and input mask for this sample
            tensor[b, :len(input_seq_ids)] = torch.tensor(input_seq_ids, dtype=torch.int)
            input_mask[b, :len(input_seq_ids)] = 0

            if target_budget is None or len(target_seq_ids) <= target_budget:
                tensor[b, input_budget:input_budget + len(target_seq_ids)] = torch.tensor(target_seq_ids, dtype=torch.int)
                target_mask[b, input_budget:input_budget + len(target_seq_ids)] = 0
                decoder_attention_mask[b, input_budget:input_budget + len(target_seq_ids)] = 1
            else:
                # Randomly choose sentinel token.
                sentinel_indices = [i for i, token_id in enumerate(target_seq_ids)]
                # If there is more than 1 sentinel, avoid sampling the very last one which indicates the end of the sequence
                chosen_sentinel = np.random.randint(max(1, len(sentinel_indices) - 1))
                # If length starting at this token g.t. budget, truncate until budget is reached
                if len(target_seq_ids) - sentinel_indices[chosen_sentinel] >= target_budget:
                    target_seq_ids = target_seq_ids[sentinel_indices[chosen_sentinel]:sentinel_indices[chosen_sentinel] + target_budget]
                # Otherwise, select earliest sentinel token such that we don't go over budget
                # Note: We could also use the randomly chosen sentinel token, but that would waste budget
                else:
                    for idx in sentinel_indices:
                        if len(target_seq_ids) - idx <= target_budget:
                            target_seq_ids = target_seq_ids[idx:]
                            break

                tensor[b, input_budget:input_budget + len(target_seq_ids)] = torch.tensor(target_seq_ids, dtype=torch.int)
                target_mask[b, input_budget:input_budget + len(target_seq_ids)] = 0
                decoder_attention_mask[b, input_budget:input_budget + len(target_seq_ids)] = 1
        
        # If input was unbatched, remove batch dimension
        if not is_batched:
            tensor = tensor.squeeze(0)
            input_mask = input_mask.squeeze(0)
            target_mask = target_mask.squeeze(0)
            decoder_attention_mask = decoder_attention_mask.squeeze(0)

        data_dict['tokens'] = tensor.to(data_dict['tokens'].device)  # Update tokens with the masked sequence
        data_dict['input_mask'] = input_mask.to(data_dict['tokens'].device)
        data_dict['target_mask'] = target_mask.to(data_dict['tokens'].device)
        data_dict['decoder_attention_mask'] = decoder_attention_mask.to(data_dict['tokens'].device)
        return data_dict
    
    def __call__(self, mod_dict: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        """Applies input and target masking to a dictionary of modalities

        Args:
            mod_dict: Dictionary of modalities

        Returns:
            Dictionary containing the masked modalities
        """
        # Create a deep copy to avoid modifying the original dictionary
        mod_dict = deepcopy(mod_dict)
        
        if self.sampling_weights is not None:
            # Sample masking scheme according to a list of weights
            dir_idx = torch.multinomial(self.sampling_weights, 1).item()
        else:
            # Randomly sample masking scheme
            dir_idx = random.randint(0, self.num_dirichlets - 1)

        num_input_tokens = random.randint(*self.input_tokens_range)
        num_target_tokens = random.randint(*self.target_tokens_range) if self.target_tokens_range is not None else None

        input_token_budget = self.input_token_budget(num_input_tokens, dir_idx)

        if num_target_tokens is not None:
            target_token_budget = self.target_token_budget(input_token_budget, num_target_tokens, dir_idx)
        else:
            target_token_budget = [None] * self.num_modalities

        masked_mod_dict = {}
        for (mod_name, mod_info), input_budget, target_budget in zip(self.modality_info.items(), input_token_budget, target_token_budget):
            mod_type = mod_info['type']
            mod_name_load = mod_name if mod_name in mod_dict else get_transform_key(mod_name)
            if mod_type == 'img':
                masked_mod_dict[mod_name] = self.image_mask(mod_dict[mod_name_load], mod_info['max_tokens'], input_budget, target_budget)
            elif mod_type == 'text':
                keep_scheme = 'random' if ('keep' not in mod_info) else mod_info['keep'][dir_idx]
                vocab_offset = mod_info.get('vocab_pos_offset', 0)
                masked_mod_dict[mod_name] = self.sequence_token_mask(mod_dict[mod_name_load], mod_info['max_tokens'], input_budget, target_budget, keep_scheme, vocab_offset=vocab_offset)
            else:
                raise ValueError(f"Invalid modality type: {mod_type}. Only 'img' and 'text' are supported.")

        return masked_mod_dict


if __name__ == '__main__':
    # Test the masking implementation
    print("Testing UnifiedMasking implementation...")
    
    # Define test modality info
    MODALITY_INFO = {
        "wac": {
            "type": "img",
            "max_tokens": 144,
            "min_tokens": 32,
            "input_alphas": [1.0, 10.0],
            "target_alphas": [1.0, 10.0],
        },
        "pos": {
            "type": "text",
            "max_tokens": 24,
            "min_tokens": 12,
            "input_alphas": [1.0, 10.0],
            "target_alphas": [1.0, 10.0],
        },
        "titan": {
            "type": "img",
            "max_tokens": 144,
            "min_tokens": 32,
            "input_alphas": [1.0, 10.0],
            "target_alphas": [1.0, 10.0],
        },
    }
    
    # Create masking object
    masking = UnifiedMasking(
        modality_info=MODALITY_INFO,
        input_tokens_range=100,
        target_tokens_range=100,
        sampling_weights=[0.5, 0.5],
    )
    
    # Create test data
    batch_size = 4
    mod_dict = {
        "wac": {
            "tensor": torch.rand(batch_size, 1, 96, 96),
            "tokens": torch.randint(0, 2048, (batch_size, 144)),
        },
        "pos": {
            "text": ["Sample text"] * batch_size,
            "tokens": torch.randint(0, 63, (batch_size, 34)),
        },
        "titan": {
            "tensor": torch.rand(batch_size, 1, 96, 96),
            "tokens": torch.randint(0, 1024, (batch_size, 144)),
        },
    }
    
    # Apply masking
    masked_dict = masking(mod_dict)
    
    # Verify output
    print("\nMasking applied successfully!")
    for mod_name in masked_dict.keys():
        print(f"\nModality: {mod_name}")
        print(f"  Input mask shape: {masked_dict[mod_name]['input_mask'].shape}")
        print(f"  Target mask shape: {masked_dict[mod_name]['target_mask'].shape}")
        print(f"  Decoder attention mask shape: {masked_dict[mod_name]['decoder_attention_mask'].shape}")
        
        # Count visible/masked tokens
        input_visible = (~masked_dict[mod_name]['input_mask']).sum(dim=1)
        target_visible = (~masked_dict[mod_name]['target_mask']).sum(dim=1)
        print(f"  Input tokens (per sample): {input_visible.tolist()}")
        print(f"  Target tokens (per sample): {target_visible.tolist()}")
    
    print("\n✓ Test completed successfully!")
