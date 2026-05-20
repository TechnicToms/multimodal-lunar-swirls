import torch
# For Debug purposes
# import sys
# sys.path.insert(0, ".")
from trainTokenizerCosmos import CosmosTokenizer

import os
import yaml

from typing import List


def loadCosmosTokenizer(tensorboard_logdir: str, network_name: str, modality_names: List[str], eval: bool=True) -> torch.nn.ModuleDict:
    """Load the tokenizer from the tensorboard logs

    Args:
        tensorboard_logdir (str): The path to the tensorboard logs (e.g. 'tb_logs')
        network_name (str): The name of the network (e.g. 'tokenizerCosmos')
        modality_names (List[str]): The names of the models to load
        eval (bool, optional): Whether to set the model to eval mode. Defaults to True.

    Returns:
        torch.nn.ModuleDict: A dictionary of the loaded models
    """
    model_dict = torch.nn.ModuleDict()
    # Loops over the models and loads the tokenizer
    for model_name in modality_names:
        if model_name == "pos":
            continue
        ## Create the model path and config path
        checkpoint_path = os.path.join(tensorboard_logdir, network_name, model_name, 'checkpoints')
        available_checkpoints = sorted(os.listdir(checkpoint_path))
        full_checkpoint_path = os.path.join(checkpoint_path, available_checkpoints[-1])
        config_path = os.path.join(tensorboard_logdir, network_name, model_name, 'hparams.yaml')

        ## Load configs 
        with open(config_path, 'r') as file:
            config_dict = yaml.safe_load(file)

        ## Load the model
        current_tokenizer = CosmosTokenizer.load_from_checkpoint(full_checkpoint_path, hparams=config_dict)

        if eval:
            current_tokenizer.eval()
            current_tokenizer.requires_grad_(False)
        
        model_dict[model_name] = current_tokenizer
    
    return model_dict


if __name__ == '__main__':
    # Test
    tensorboard_logdir = 'tb_logs'
    network_name = 'tokenizerCosmos'
    modality_names = ['bd1', 'calcium', 'cp-pol']
    tokenizer = loadCosmosTokenizer(tensorboard_logdir=tensorboard_logdir, network_name=network_name, modality_names=modality_names, eval=True)