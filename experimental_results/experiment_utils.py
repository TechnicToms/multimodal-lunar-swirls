import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch
from typing import Dict, Any, List, Tuple
from torch.utils.data import DataLoader

from trainModel import MaeModel
from tokenizer.loadCosmosTokenizer import loadCosmosTokenizer
from embeddings.encoder_embeddings import ImageTokenEncoderEmbedding, SequenceEncoderEmbedding
from embeddings.decoder_embeddings import ImageTokenDecoderEmbedding, SequenceDecoderEmbedding
from data.modalityInfo import MODALITY_INFO
from data.mmAllLoader import mmAllSwirls
from data.transformations.transformation_dict import transformation_dict
from helpers.terminalColor import get_logger

tc = get_logger("experiment_utils", verbosity=1)

DEFAULT_TB_PATH = "/media/hdds/tsa/data/swirl-correlations/.multi-modal-8px/ti-fe-al-ca-wac-px-bt-ibd1-sc-op-pi-pos-v2"


def load_pretraining_state(model: MaeModel, checkpoint_path: str):
    """ Loads the pretraining state of the model from the given checkpoint path. This includes the encoder and decoder weights, as well as the decoder projection context and the embeddings.

    Args:
        model (MaeModel): The model for which the pretraining state should be loaded.
        checkpoint_path (str): The path to the checkpoint file.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Load encoder and decoder
    encoder_weights = {'.'.join(k.split('.')[1:]): v for k, v in checkpoint["state_dict"].items() if k.startswith("encoder.")}
    model.encoder.load_state_dict(encoder_weights)
    decoder_weights = {'.'.join(k.split('.')[1:]): v for k, v in checkpoint["state_dict"].items() if k.startswith("decoder.")}
    model.decoder.load_state_dict(decoder_weights)
    # Load decoder projection context
    decoder_proj_context_weights = {'.'.join(k.split('.')[1:]): v for k, v in checkpoint["state_dict"].items() if k.startswith("decoder_proj_context.")}
    model.decoder_proj_context.load_state_dict(decoder_proj_context_weights)
    # Load embeddings
    encoder_embed_weights = {'.'.join(k.split('.')[1:]): v for k, v in checkpoint["state_dict"].items() if k.startswith("encoder_embeddings.")}
    for name, param in model.encoder_embeddings.named_parameters():
        if not name in encoder_embed_weights.keys():
            continue
        if param.data.shape == encoder_embed_weights[name].shape:
            param.data = encoder_embed_weights[name]
    decoder_embed_weights = {'.'.join(k.split('.')[1:]): v for k, v in checkpoint["state_dict"].items() if k.startswith("decoder_embeddings.")}
    for name, param in model.decoder_embeddings.named_parameters():
        if not name in decoder_embed_weights.keys():
            continue
        if param.data.shape == decoder_embed_weights[name].shape:
            param.data = decoder_embed_weights[name]

def load_pretrained_model(tb_path: str = DEFAULT_TB_PATH, device: torch.device = 'cpu') -> MaeModel:
    """ Loads the pretrained model from the given tensorboard path. This includes loading the model architecture and the pretraining state (weights).

    Args:
        tb_path (str, optional): The path to the tensorboard log directory. Defaults to DEFAULT_TB_PATH.
        device (torch.device, optional): The device on which the model should be loaded. Defaults to 'cpu'.

    Returns:
        MaeModel: The loaded pretrained model.
    """
    checkpoint_path = os.path.join(tb_path, "checkpoints", "mae.ckpt")
    hparams_path = os.path.join(tb_path, "hparams.yaml")

    with open(hparams_path, "r") as f:
        hparams = yaml.unsafe_load(f)

    used_modalities = hparams['used_modalities']
    modality_info = {mod: MODALITY_INFO[mod] for mod in used_modalities}

    # Teacher forcing: only image modalities use the Cosmos tokenizer;
    # text modalities (e.g. 'pos') are tokenized directly from pre-computed tokens.
    img_mods = [mod for mod in used_modalities if MODALITY_INFO[mod].get("type", "img") != "text"]
    tokenizers = loadCosmosTokenizer(tensorboard_logdir="/media/hdds/tsa/data/swirl-correlations", 
                                     network_name=".tokenizerCosmos8px", 
                                     modality_names=img_mods, eval=True)

    encoder_embed = {mod: ImageTokenEncoderEmbedding(modality_info[mod]["vocabSize"], modality_info[mod]["effectivePatchSize"], modality_info[mod]["embed_dim"], image_size=modality_info[mod]["img_size"]) for mod in used_modalities if modality_info[mod]["type"]!="text"}
    decoder_embed = {mod: ImageTokenDecoderEmbedding(modality_info[mod]["vocabSize"], modality_info[mod]["effectivePatchSize"], modality_info[mod]["embed_dim"], image_size=modality_info[mod]["img_size"]) for mod in used_modalities if modality_info[mod]["type"]!="text"}
    if "pos" in modality_info.keys():
        encoder_embed['pos'] = SequenceEncoderEmbedding(vocab_size=modality_info['pos']["vocabSize"], max_length=modality_info['pos']["max_tokens"], dim_tokens=modality_info['pos']["embed_dim"], max_sincos_pos_emb=256)
        decoder_embed['pos'] = SequenceDecoderEmbedding(vocab_size=modality_info['pos']["vocabSize"], max_length=modality_info['pos']["max_tokens"], dim_tokens=modality_info['pos']["embed_dim"], max_sincos_pos_emb=256)

    mae_model = MaeModel(hparams=hparams, modality_info=modality_info, encoder_embeddings=encoder_embed, decoder_embeddings=decoder_embed,
                         pretrained_tokenizers=tokenizers)
    load_pretraining_state(mae_model, checkpoint_path=checkpoint_path)

    return mae_model.to(device).eval()

def get_dataloader(modality_names: List[str], batch_size: int = 1, split: str = 'test') -> DataLoader:
    """Returns the dataloader for the given modalities and split. This is a helper function to easily get the dataloader for the experiments.

    Args:
        modality_names (List[str]): The list of modality names for which the dataloader should be returned.
        batch_size (int, optional): The batch size for the dataloader. Defaults to 1.
        split (str, optional): The split for which the dataloader should be returned. Defaults to 'test'.

    Returns:
        DataLoader: The dataloader for the given modalities and split.
    """
    modality_info = {mod: MODALITY_INFO[mod] for mod in modality_names + ['swirl-mask']}
    dataModule = mmAllSwirls(data_dir='/media/hdds/tsa/data//swirl-correlations', 
                              modality_info=modality_info, 
                              batch_size=batch_size, img_size=128, stride=64, num_workers=4, 
                              transform=transformation_dict)
    
    if split == 'test':
        # Assuming there is a val/test split in mmAllSwirls
        dataModule.setup('test')
        return dataModule.test_dataloader()
    
    dataModule.setup('fit')
    return dataModule.train_dataloader()

