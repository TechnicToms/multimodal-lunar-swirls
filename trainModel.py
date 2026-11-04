import lightning as pl
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

import torchvision

from masking.unifiedMasking import UnifiedMasking
from embeddings.encoder_embeddings import Merge4Encoder, ImageTokenEncoderEmbedding, SequenceEncoderEmbedding
from embeddings.decoder_embeddings import Merge4Decoder, ImageTokenDecoderEmbedding, SequenceDecoderEmbedding
from model.masked_transformer import Encoder, Decoder

from losses.token_modality_loss import token_loss, modality_loss

from prediction.prediction_utils import init_empty_target_modality, init_full_input_modality

from data.transformations.transformation_dict import transformation_dict, ALL_DATA_IDS

from einops import rearrange
import math

from helpers.terminalColor import get_logger
tc = get_logger("Test MaeModel", verbosity=1)
from helpers.shading import lambert_shading
from typing import Dict, List, Tuple, Union

from safetensors import safe_open
import random
import os
import matplotlib
import copy
import json


class MaeModel(pl.LightningModule):
    def __init__(self, hparams: Dict[str, Union[str, float, int]], modality_info: Dict[str, Dict[str, int]],
                 encoder_embeddings: Dict[str, ImageTokenEncoderEmbedding], decoder_embeddings: Dict[str, ImageTokenDecoderEmbedding],
                 pretrained_tokenizers: Dict[str, torch.nn.Module]):
        super(MaeModel, self).__init__()
        for key in hparams.keys():
            self.hparams[key]=hparams[key]

        self.modality_info = modality_info

        #########################
        #   Setup tokenizers    #
        #########################
        self.tokenizers = torch.nn.ModuleDict(pretrained_tokenizers).eval()
        self.tokenizers.requires_grad_(False)

        #####################
        #   Setup masking   #
        #####################
        self.masking = UnifiedMasking(self.modality_info, max_tries=100,
                                      input_tokens_range=int(self.hparams["num_input_tokens"]),
                                      target_tokens_range=int(self.hparams["num_target_tokens"]),
                                      )

        #########################
        #   Set up Embeddings   #
        #########################
        # ---- ENCODER ----
        self.encoderMergerModule = Merge4Encoder(self.modality_info, encoder_embeddings, dim=self.hparams["embed_dim"], init_std=self.hparams["embedding_init_std"])
        # Extract embedding conversion modules
        self.encoder_modalities = set(encoder_embeddings.keys())
        for emb in encoder_embeddings.values():
            emb.init(dim_tokens=self.hparams["embed_dim"], init_std=self.hparams["embedding_init_std"])
        self.encoder_embeddings = torch.nn.ModuleDict(encoder_embeddings)

        # ---- DECODER ----
        self.decoderMergerModule = Merge4Decoder(self.modality_info, decoder_embeddings, dim=self.hparams["embed_dim"])
         # Extract embedding conversion modules
        self.decoder_modalities = set(decoder_embeddings.keys())
        for emb in decoder_embeddings.values():
            emb.init(dim_tokens=self.hparams["embed_dim"], init_std=self.hparams["embedding_init_std"])
        self.decoder_embeddings = torch.nn.ModuleDict(decoder_embeddings)

        ##########################
        #   Set up transformer   #
        ##########################
        self.encoder, self.decoder = self.build_encoder_decoder()
        self.decoder_proj_context = torch.nn.Linear(hparams["embed_dim"], hparams["embed_dim"])

        ##################################################
        #   Optional: load pre trained weights from 4M   #
        ##################################################
        if self.hparams["pretrained4M"]:
            self.load_pretrained_4M_model()
            tc.success("\t -> Loaded pretrained 4M model")

        with open("tokenizer/wordpiece/pos_vocabulary.json") as f:
            self.wordpiece_pos_dict = json.load(f)

    def load_safetensors(self, root: str="/home/tsa/model_weights/4M/", model_name: str="modelB.safetensors") -> Dict[str, torch.Tensor]:
        """Loads a ``safetensors`` file.

        Args:
            root (str, optional): Root to safetensors files. Defaults to "/home/tom96.sander/model_weights/FourM/pretrained4M".
            model_name (str, optional): Model name to load. Defaults to "model4M-B.safetensors".

        Returns:
            Dict[str, torch.Tensor]: Dictionary of keys strings
        """
        tensors = {}
        with safe_open(os.path.join(root, model_name), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        return tensors

    def searchMatchingKeys(self, keys: List[str], string: str) -> List[str]:
        """Searches if the substring ``string`` is somewhere in the keys array.

        Args:
            keys (List[str]): List of all keys to check
            string (str): string to check if inside or as substring inside the keys list

        Returns:
            List[str]: found strings that were found in keys
        """
        return [key for key in keys if string in key]

    def load_pretrained_4M_model(self, verbose: bool=False):
        # Load pretrained checkpoint
        loaded_weights_dictionary = self.load_safetensors()
        found_keys = list(loaded_weights_dictionary.keys())

        all_sub_models = ["encoder_embeddings", "decoder_embeddings", "encoder", "decoder", "decoder_proj_context"]

        # Check for keys
        matching_keys = {cModel: self.searchMatchingKeys(found_keys, cModel) for cModel in all_sub_models}

        # Equivalent modality matching
        ## -> for now: match all to 'rgb@224'
        # mod_mapping_dict = {mod: "det" for mod in self.modality_info.keys()}
        fm_modalities = ["det", "caption", "rgb@224", "tok_clip", "tok_depth", "tok_normal", "tok_rgb@224", "tok_semseg@224"]
        mod_mapping_dict = {mod: random.choice(fm_modalities) for mod in self.modality_info.keys()}

        #####################################
        #   Encoder & Decoder Embeddings    #
        #####################################
        if verbose: print("Loaded modalities:")
        for mod in self.modality_info.keys():
            if verbose: print(f"Current Modality: {mod}")
            if verbose: print("- Encoder Embeddings: ")
            for name, param in self.encoder_embeddings[mod].named_parameters():
                # Build string:
                equivalent_key_string = "encoder_embeddings." + mod_mapping_dict[mod] + "." + name
                if not equivalent_key_string in matching_keys["encoder_embeddings"]:
                    continue
                if param.data.shape == loaded_weights_dictionary[equivalent_key_string].shape:
                    param.data = loaded_weights_dictionary[equivalent_key_string]
                    if verbose: print(f"\t-> {name}")

            if verbose: print("- Decoder Embeddings: ")
            for name, param in self.decoder_embeddings[mod].named_parameters():
                # Build string:
                equivalent_key_string = "decoder_embeddings." + mod_mapping_dict[mod] + "." + name
                if not equivalent_key_string in matching_keys["decoder_embeddings"]:
                    continue
                if param.data.shape == loaded_weights_dictionary[equivalent_key_string].shape:
                    param.data = loaded_weights_dictionary[equivalent_key_string]
                    if verbose: print(f"\t-> {name}")
        if verbose: print("---===###===---")
        if verbose: print("- Encoder:")
        for name, param in self.encoder.named_parameters():
            equivalent_key_string = "encoder." + ".".join(name.split(".")[1:])
            if not equivalent_key_string in matching_keys["encoder"]:
                continue
            if param.data.shape == loaded_weights_dictionary[equivalent_key_string].shape:
                param.data = loaded_weights_dictionary[equivalent_key_string]
                if verbose: print(f"\t-> {name}")
        if verbose: print("- Decoder:")
        for name, param in self.decoder.named_parameters():
            equivalent_key_string = "decoder." + ".".join(name.split(".")[1:])
            if not equivalent_key_string in matching_keys["decoder"]:
                continue
            if param.data.shape == loaded_weights_dictionary[equivalent_key_string].shape:
                param.data = loaded_weights_dictionary[equivalent_key_string]
                if verbose: print(f"\t-> {name}")

        if verbose: print("- Decoder_proj_context:")
        for name, param in self.decoder_proj_context.named_parameters():
            equivalent_key_string = "decoder_proj_context." + name
            if not equivalent_key_string in matching_keys["decoder_proj_context"]:
                continue
            if param.data.shape == loaded_weights_dictionary[equivalent_key_string].shape:
                param.data = loaded_weights_dictionary[equivalent_key_string]
                if verbose: print(f"\t-> {name}")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams["lr"], betas=self.hparams["betas"], weight_decay=self.hparams["weight_decay"])
        scheduler = CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-8)
        return [optimizer], [scheduler]

    def build_encoder_decoder(self) -> Tuple[torch.nn.Module, torch.nn.Module]:
        encoder = Encoder(encoder_depth=self.hparams["encoder_depth"], decoder_depth=self.hparams["decoder_depth"], dim=self.hparams["embed_dim"],
                          num_heads=self.hparams["num_heads"], qkv_bias=self.hparams["qkv_bias"], proj_bias=self.hparams["proj_bias"],
                          gated_mlp=self.hparams["gated_mlp"], mlp_bias=self.hparams["mlp_bias"], drop_path_rate_encoder=0.1, act_layer=torch.nn.SiLU)

        decoder = Decoder(encoder_depth=self.hparams["encoder_depth"], decoder_depth=self.hparams["decoder_depth"], dim=self.hparams["embed_dim"],
                          num_heads=self.hparams["num_heads"], qkv_bias=self.hparams["qkv_bias"], proj_bias=self.hparams["proj_bias"],
                          gated_mlp=self.hparams["gated_mlp"], mlp_bias=self.hparams["mlp_bias"], drop_path_rate_encoder=0.1, act_layer=torch.nn.SiLU)
        return encoder, decoder

    def on_fit_start(self):
        self.logger.log_hyperparams(self.hparams)

    def forward(self, enc_x: torch.Tensor, encoder_mask: torch.Tensor, dec_y: torch.Tensor, encoder_emb: torch.Tensor, decoder_attention_mask: torch.Tensor) -> torch.Tensor:
        # Forward Encoder
        x = self.encoder(enc_x, encoder_mask=encoder_mask)
        context = self.decoder_proj_context(x) + encoder_emb

        # Decoder
        y = self.decoder(dec_y, context, encoder_mask=encoder_mask, decoder_attention_mask=decoder_attention_mask)

        return y

    def forward_loss(self, y: torch.Tensor, target_ids: torch.Tensor, decoder_mod_dict: dict[str], decoder_mod_mask: torch.Tensor, loss_type: str) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Computes the loss given the outputs of the model.

        Args:
            y (torch.Tensor):Predictions of decoder
            target_ids (torch.Tensor): target ids (y_true)
            decoder_mod_dict (dict[str]): decoder modality dict
            decoder_mod_mask (torch.Tensor): decoder modality mask
            loss_type (str): Chosen loss type: Either `"mod" | "token"`

        Raises:
            ValueError: If `loss_type` parameter is invalid

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]: loss, modality loss
        """
        if loss_type in ['mod', 'modality']:
            loss, mod_loss = modality_loss(y=y, decoder_embeddings=self.decoder_embeddings, target_ids=target_ids, decoder_mod_dict=decoder_mod_dict,
                                           decoder_mod_mask=decoder_mod_mask, modality_info=self.modality_info)
        elif loss_type == 'token':
            loss, mod_loss = token_loss(y=y, decoder_embeddings=self.decoder_embeddings, target_ids=target_ids, decoder_mod_dict=decoder_mod_dict,
                                        decoder_mod_mask=decoder_mod_mask, modality_info=self.modality_info)
        else:
            raise ValueError("Invalid loss type")

        return loss, mod_loss

    def forward_logits(self, y: torch.Tensor, decoder_mod_dict: Dict[str, Dict[str, torch.Tensor]], decoder_mod_mask: torch.Tensor, return_all_logits: bool = False) -> Dict[str, torch.Tensor]:
        """Forward computation of logits for each modality.

        Args:
            y (torch.Tensor): Decoder output. Shape (B, M, D).
            decoder_mod_dict (dict): Dictionary containing tensor information for each modality in the decoder.
            decoder_mod_mask (torch.Tensor): Integer mask indicating which tokens belong to which modality. Shape (B, M).
            return_all_samples (bool, optional): If all samples should be returned. Defaults to False.

        Returns:
            Dict[str, torch.Tensor]: Dictionary of logits for each modality.
        """

        mod_logits = {}
        for mod, d in decoder_mod_dict.items():
            idx = self.modality_info[mod]["id"]
            if return_all_logits:
                logits = self.decoder_embeddings[mod].forward_logits(y)
            else:
                logits = self.decoder_embeddings[mod].forward_logits(y[decoder_mod_mask == idx])
            mod_logits[mod] = logits
        return mod_logits

    @torch.no_grad()
    def forward_tokenizers(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        """Tokenize a modality dictionary.

        Args:
            batch (Dict[str, Dict[str, torch.Tensor]]): Modality dictionary with keys `tensor`.

        Returns:
            Dict[str, Dict[str, torch.Tensor]]: Updated modality dictionary with new key `tokens`.
        """
        batch_with_tokens = {
            mod: {**d, "tokens": self.tokenizers[mod].tokenize(d["tensor"].to(torch.float))}
            for mod, d in batch.items() if mod not in ["meta", "pos"] and mod in self.modality_info.keys()
        }
        if "pos" in batch:
            batch_with_tokens["pos"] = {
                "text": batch["pos"]["text"],
                "tokens": batch["pos"]["tokens"].to(torch.int).to(self.device)
            }
        return batch_with_tokens

    def detokenize_mod(self, tokens: torch.Tensor, mod_String: str) -> torch.Tensor:
        """De-tokenizes the given tokens back to the original modality. For example back to an image.

        Args:
            tokens (torch.Tensor): input tokens of format ``(B, SEQ_LENGTH)``.
            mod_String (str): modality string to identify which modality needs to be reconstructed.

        Returns:
            torch.Tensor: From decoder reconstructed image.
        """
        if mod_String == "pos":
            mapping: Dict[str, str] = self.wordpiece_pos_dict["id_to_token"]
            int_mapping = {int(k):v for k,v in mapping.items()}
            SOS_ID = 3
            EOS_ID = 2
            texts = []
            B, seq = tokens.shape
            for b in range(B):
                token_ids = [int(tok) for tok in tokens[b, ...]]

                # Try to extract the slice between [SOS] and [EOS]
                if SOS_ID in token_ids and EOS_ID in token_ids:
                    sos_idx = token_ids.index(SOS_ID)
                    eos_idx = token_ids.index(EOS_ID, sos_idx + 1) if EOS_ID in token_ids[sos_idx + 1:] else -1
                else:
                    sos_idx, eos_idx = -1, -1

                if sos_idx != -1 and eos_idx != -1:
                    token_ids = token_ids[sos_idx + 1 : eos_idx]
                else:
                    # No valid [SOS]…[EOS] pair — fall back to full sequence
                    tc.warning(f"detokenize_mod: no valid [SOS]…[EOS] sequence found for batch item {b}, returning full sequence.")

                string_list = [int_mapping.get(tid, f"<unk:{tid}>") for tid in token_ids]
                string_list = [tok.replace('[', '`[').replace(']', ']`') if tok.startswith('[') and tok.endswith(']') else tok for tok in string_list]
                texts.append("".join(string_list))
            return texts
        decoded_tensor: torch.Tensor = self.tokenizers[mod_String].detokenize(tokens)
        return decoded_tensor

    def training_step(self, batch: Dict[str, Dict[str, torch.Tensor]], batch_idx: list):
        # ----- tokenize -----
        batch_with_tokens = self.forward_tokenizers(batch=batch)

        # ----- masking -----
        masked_batch = self.masking(batch_with_tokens)

        # ----- Embed tokens -----
        encoder_mod_dict = {mod: self.encoder_embeddings[mod](d) for mod, d in masked_batch.items() if mod in self.encoder_embeddings}
        decoder_mod_dict = {mod: self.decoder_embeddings[mod].forward_embed(d) for mod, d in masked_batch.items() if mod in self.decoder_embeddings}

        encoder_tokens, encoder_emb, encoder_mask, mod_mask = self.encoderMergerModule(encoder_mod_dict, self.hparams["num_input_tokens"])
        decoder_tokens, decoder_emb, decoder_mask, target_ids, decoder_attention_mask, decoder_mod_mask = self.decoderMergerModule(decoder_mod_dict, self.hparams["num_target_tokens"])

        enc_x = encoder_tokens + encoder_emb
        dec_y = decoder_tokens + decoder_emb

        # ----- Feed thought network -----
        y = self(enc_x, encoder_mask, dec_y, encoder_emb, decoder_attention_mask)

        # ----- Compute Loss -----
        loss, mod_loss = self.forward_loss(y, target_ids, decoder_mod_dict, decoder_mod_mask, self.hparams["loss_type"])

        # ----- Log metrics and loss -----
        self.log('train_loss', loss, on_step=True, on_epoch=True, logger=True)
        for mod, loss_val in mod_loss.items():
            self.log('train_loss_' + mod, loss_val, on_step=True, on_epoch=True, logger=True)

        if self.global_step % 200 == 0:
            self.trainer.save_checkpoint(filepath=os.path.join(self.logger.log_dir, "checkpoints/mae.ckpt"))
            test_dict = {mod: {k: dk[0, None, ...] for k, dk in d.items()} for mod, d in batch.items() if mod!="pos"}
            test_dict['pos'] = {"tokens": batch['pos']['tokens'][0, None, ...], "text": [batch['pos']['text'][0]]}
            predicted_dict = self.predict_step(test_dict)
            self.save_predicted_dictionary(predicted_dict)

        return {'loss': loss}

    def validation_step(self, batch: Dict[str, Dict[str, torch.Tensor]], batch_idx):
        # ----- tokenize -----
        batch_with_tokens = self.forward_tokenizers(batch=batch)

        # ----- masking -----
        masked_batch = self.masking(batch_with_tokens)

        # ----- Embed tokens -----
        encoder_mod_dict = {mod: self.encoder_embeddings[mod](d) for mod, d in masked_batch.items() if mod in self.encoder_embeddings}
        decoder_mod_dict = {mod: self.decoder_embeddings[mod].forward_embed(d) for mod, d in masked_batch.items() if mod in self.decoder_embeddings}

        encoder_tokens, encoder_emb, encoder_mask, mod_mask = self.encoderMergerModule(encoder_mod_dict, self.hparams["num_input_tokens"])
        decoder_tokens, decoder_emb, decoder_mask, target_ids, decoder_attention_mask, decoder_mod_mask = self.decoderMergerModule(decoder_mod_dict, self.hparams["num_target_tokens"])

        enc_x = encoder_tokens + encoder_emb
        dec_y = decoder_tokens + decoder_emb

        # ----- Feed thought network -----
        y = self(enc_x, encoder_mask, dec_y, encoder_emb, decoder_attention_mask)

        # ----- Compute Loss -----
        loss, mod_loss = self.forward_loss(y, target_ids, decoder_mod_dict, decoder_mod_mask, self.hparams["loss_type"])

        # ----- Log metrics and loss -----
        self.log('val_loss', loss, logger=True)
        for mod, loss_val in mod_loss.items():
            self.log('val_loss_' + mod, loss_val, logger=True)
        return {'val_loss': loss}

    def test_step(self, batch: Dict[str, Dict[str, torch.Tensor]], batch_idx):
        # ----- tokenize -----
        batch_with_tokens = self.forward_tokenizers(batch=batch)

        # ----- masking -----
        masked_batch = self.masking(batch_with_tokens)

        # ----- Embed tokens -----
        encoder_mod_dict = {mod: self.encoder_embeddings[mod](d) for mod, d in masked_batch.items() if mod in self.encoder_embeddings}
        decoder_mod_dict = {mod: self.decoder_embeddings[mod].forward_embed(d) for mod, d in masked_batch.items() if mod in self.decoder_embeddings}

        encoder_tokens, encoder_emb, encoder_mask, mod_mask = self.encoderMergerModule(encoder_mod_dict, self.hparams["num_input_tokens"])
        decoder_tokens, decoder_emb, decoder_mask, target_ids, decoder_attention_mask, decoder_mod_mask = self.decoderMergerModule(decoder_mod_dict, self.hparams["num_target_tokens"])

        enc_x = encoder_tokens + encoder_emb
        dec_y = decoder_tokens + decoder_emb

        # ----- Feed thought network -----
        y = self(enc_x, encoder_mask, dec_y, encoder_emb, decoder_attention_mask)

        # ----- Compute Loss -----
        loss, mod_loss = self.forward_loss(y, target_ids, decoder_mod_dict, decoder_mod_mask, self.hparams["loss_type"])

        # ----- Log metrics and loss -----
        self.log('test_loss', loss, on_step=True, on_epoch=True, logger=True)
        for mod, loss_val in mod_loss.items():
            self.log('test_loss_' + mod, loss_val, on_step=True, on_epoch=True, logger=True)
        return {'test_loss': loss}

    @torch.no_grad()
    def _predict_text_autoregressive(
        self,
        batch: Dict[str, Dict[str, torch.Tensor]],
        target_mod: str,
        conditional_modalities: List[str],
        batch_size: int,
        token_per_target: int,
    ) -> Tuple[torch.Tensor, List[str]]:
        """Autoregressively predicts a text modality token by token."""
        mod_dict = self.forward_tokenizers(batch)
        for cond_mod in conditional_modalities:
            mod_dict = init_full_input_modality(mod_dict, self.modality_info, cond_mod)

        mod_dict = init_empty_target_modality(mod_dict, self.modality_info, target_mod, batch_size, token_per_target)
        tokens = mod_dict[target_mod]["tokens"]
        seq_len = tokens.shape[1]
        device = tokens.device
        
        vocab_offset = self.modality_info[target_mod].get('vocab_pos_offset', 0)
        # 1. Initialize the first token to [POS01]
        tokens[:, 0] = vocab_offset + 1 
        base_input_mask = mod_dict[target_mod]["input_mask"].clone()

        for step in range(1, seq_len):
            input_mask = base_input_mask.clone()
            input_mask[:, :step] = False
            mod_dict[target_mod]["input_mask"] = input_mask

            # Embed Input Modalities
            encoder_mod_dict = {mod: self.encoder_embeddings[mod](d) for mod, d in mod_dict.items() if mod in self.encoder_embeddings}
            encoder_tokens, encoder_emb, encoder_mask, _ = self.encoderMergerModule.forward_predict(encoder_mod_dict)

            # Embed Target Text Modality
            d = self.decoder_embeddings[target_mod].forward_embed(mod_dict[target_mod])
            
            # --- CRITICAL FIX: Use Merge4Decoder to build the attention mask natively ---
            decoder_tokens_all = torch.zeros_like(d['x']) + self.decoderMergerModule.mask_token
            emb_all = d['emb']
            decoder_mask_all = d['target_mask']
            mod_mask_all = torch.full_like(d['ids'], self.modality_info[target_mod]['id'], dtype=torch.int16)
            
            # The text decoder_attention_mask during training is a sequence of 1s
            attn_mask_1d = torch.ones_like(d['ids'])
            
            # Use the adapt function to build the 3D mask (B, M, M) exactly like training
            decoder_attention_mask = self.decoderMergerModule.adapt_decoder_attention_mask(attn_mask_1d, mod_mask_all)

            # Manually inject the known tokens
            known_mask = torch.zeros_like(tokens, dtype=torch.bool)
            known_mask[:, :step] = True
            decoder_tokens_all[known_mask] = d["x"][known_mask]

            enc_x = encoder_tokens + encoder_emb
            dec_y = decoder_tokens_all + emb_all

            # Pass the natively generated mask
            y = self(enc_x, encoder_mask, dec_y, encoder_emb, decoder_attention_mask=decoder_attention_mask)
            
            logits = self.decoder_embeddings[target_mod].forward_logits(y)
            
            # (Also remember to read from step - 1 as discussed previously to avoid the off-by-one bug!)
            next_token = torch.argmax(logits[:, step - 1, :], dim=-1)
            tokens[:, step] = next_token.to(tokens.dtype)

            # --- Early Stopping ---
            eos_token_id = self.modality_info[target_mod].get('eos_id', 2)
            if (next_token == eos_token_id).all():
                break

        decoded_text = self.detokenize_mod(tokens, target_mod)
        return tokens, decoded_text

    @torch.no_grad()
    def predict_step(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        """Predicts each modality given the remaining modalities.

        Args:
            batch (Dict[str, Dict[str, torch.Tensor]]): Batch from dataloader

        Returns:
            Dict[str, Dict[str, torch.Tensor]]: Dictionary with predicted tokens and tensors.
                Resulting dictionary has the following keys:
                - "tensor": Reconstructed image from predicted tokens
                - "tokens": Predicted tokens from decoder
                - "conditional_modalities": List of modality strings, that were used to create current modality
                - "gt_tensor": Expected reconstructed image
                - "gt_tokens": Expected tokens
        """
        ground_truth_dict = copy.deepcopy(batch)    # Save for later comparison
        ground_truth_dict = self.forward_tokenizers(ground_truth_dict)

        all_modalities = [mod for mod in self.modality_info.keys()]

        batch_size = batch[list(batch.keys())[0]]["tensor"].shape[0]

        results_dict = {}

        for target_mod in all_modalities:
            conditional_modalities = [mod for mod in all_modalities if mod != target_mod]

            # -> parameters for schedule
            token_per_target = self.modality_info[target_mod]["max_tokens"]

            if self.modality_info[target_mod]["type"] == "text":
                predicted_tokens, decoded_text = self._predict_text_autoregressive(
                    batch=batch,
                    target_mod=target_mod,
                    conditional_modalities=conditional_modalities,
                    batch_size=batch_size,
                    token_per_target=token_per_target,
                )
                results_dict[target_mod] = {
                    "text": decoded_text,
                    "tokens": predicted_tokens,
                    "conditional_modalities": conditional_modalities,
                    "gt_text": ground_truth_dict[target_mod]["text"],
                    "gt_tokens": ground_truth_dict[target_mod]["tokens"],
                }
                continue

            # Tokenize images
            mod_dict = self.forward_tokenizers(batch)
            for cond_mod in conditional_modalities:
                mod_dict = init_full_input_modality(mod_dict, self.modality_info, cond_mod)

            # Initialize target modalities
            mod_dict = init_empty_target_modality(mod_dict, self.modality_info, target_mod, batch_size, token_per_target)

            # ----- Embed tokens -----
            encoder_mod_dict = {mod: self.encoder_embeddings[mod](d) for mod, d in mod_dict.items() if mod in self.encoder_embeddings}
            decoder_mod_dict = {mod: self.decoder_embeddings[mod].forward_embed(d) for mod, d in mod_dict.items() if mod in self.decoder_embeddings}

            encoder_tokens, encoder_emb, encoder_mask, mod_mask = self.encoderMergerModule.forward_predict(encoder_mod_dict)
            decoder_tokens, decoder_emb, decoder_mask, mod_mask, mod_pos = self.decoderMergerModule.forward_predict(decoder_mod_dict=decoder_mod_dict, target_mod=target_mod)

            enc_x = encoder_tokens + encoder_emb
            dec_y = decoder_tokens + decoder_emb

            # ----- Feed thought network -----
            y = self(enc_x, encoder_mask, dec_y, encoder_emb, decoder_attention_mask=None)

            logits: torch.Tensor = self.decoder_embeddings[target_mod].forward_logits(y)

            predicted_tokens = torch.argmax(logits, dim=-1)

            decoded_tensor = self.detokenize_mod(predicted_tokens, target_mod)

            _, seq_length, _ = logits.shape
            # Reshape into (B, sqrt(seq_length), sqrt(seq_length), embed_dim) -> (1, 8, 8, 768)
            predicted_tokens = rearrange(predicted_tokens, "b (nh nw) -> b nh nw", nh=int(math.sqrt(seq_length)), nw=int(math.sqrt(seq_length)))

            results_dict[target_mod] = {
                "tensor": decoded_tensor,
                "tokens": predicted_tokens,
                "conditional_modalities": conditional_modalities,
                "gt_tensor": ground_truth_dict[target_mod]["tensor"],
                "gt_tokens": ground_truth_dict[target_mod]["tokens"],
            }
        return results_dict

    def save_predicted_dictionary(self, results_dictionary: Dict[str, Dict[str, torch.Tensor]]):
        all_modalities = list(results_dictionary.keys())

        tb_logger = self.logger.experiment

        prism_map = matplotlib.colormaps.get_cmap("prism")

        for mod in all_modalities:
            tokens = results_dictionary[mod]["tokens"]
            tokens_gt = results_dictionary[mod]["gt_tokens"]

            if mod == "pos":
                # Log position as text
                tb_logger.add_text(f"{mod}_predicted", results_dictionary[mod]["text"][0], global_step=self.global_step)
                tb_logger.add_text(f"{mod}_ground_truth", results_dictionary[mod]["gt_text"][0], global_step=self.global_step)
                continue

            tensor_gt = results_dictionary[mod]["gt_tensor"]
            tensor = results_dictionary[mod]["tensor"]

            # Log images
            self.__log_image_pair(tensor, tensor_gt, mod)

            # Log tokens
            b, nh, nw = tokens.shape
            tokens_gt = tokens_gt.reshape(b, nh, nw)
            combined_tokens = torch.zeros(nh, nw * 2 + 2)
            combined_tokens[:, :nw] = tokens[0, ...] / self.encoder_embeddings[mod].vocab_size
            combined_tokens[:, nw+2:] = tokens_gt[0, ...] / self.encoder_embeddings[mod].vocab_size
            tb_logger.add_image(f"{mod}_tokens", prism_map(combined_tokens.cpu().detach().numpy())[:, :, 0:3], global_step=self.global_step, dataformats="HWC")

    def __log_image_pair(self, x: torch.Tensor, x_hat: torch.Tensor, mod: str):
        """Log the original and reconstructed image to tensorboard.

        Args:
            x (torch.Tensor): Original image tensor.
            x_hat (torch.Tensor): Reconstructed image tensor.
            mod (str): Name to use for logging the images.
        """
        local_tensorboard = self.logger.experiment
        viridisColorMap = matplotlib.colormaps.get_cmap("viridis")
        grayColorMap = matplotlib.colormaps.get_cmap("gray")
        terrainColorMap = matplotlib.colormaps.get_cmap("terrain")
        temperatureColorMap = matplotlib.colormaps.get_cmap("magma")

        # Transform back to original scale
        if isinstance(transformation_dict[ALL_DATA_IDS[0]][mod], torchvision.transforms.Normalize):
            m: torch.Tensor = transformation_dict[ALL_DATA_IDS[0]][mod].mean
            s: torch.Tensor = transformation_dict[ALL_DATA_IDS[0]][mod].std
            if x.shape[1] > 1:
                x       = x * s[None, :, None, None].to(x.device) + m[None, :, None, None].to(x.device)
                x_hat   = x_hat * s[None, :, None, None].to(x.device) + m[None, :, None, None].to(x.device)
            else:
                x       = x * s + m
                x_hat   = x_hat * s + m

        if mod == "wac":
            # WAC GRAYSCALE IMAGE
            norm_recon_img: torch.Tensor = x_hat[0, 0, ...] / x_hat[0, 0, ...].max() * 0.7
            norm_input_img: torch.Tensor = x[0, 0, ...]  / x[0, 0, ...].max() * 0.7
            reconstructed_img = grayColorMap(norm_recon_img.detach().cpu())
            input_img = grayColorMap(norm_input_img.detach().cpu())
        elif mod == "dem":
            # DEM IMAGE DO LAMBERT SHADING
            norm_recon_img: torch.Tensor = (x_hat[0, 0, ...] - x_hat[0, 0, ...].min()) / (x_hat[0, 0, ...].max() - x_hat[0, 0, ...].min())
            norm_input_img: torch.Tensor = (x[0, 0, ...] - x[0, 0, ...].min()) / (x[0, 0, ...].max() - x[0, 0, ...].min())
            reconstructed_img = terrainColorMap(norm_recon_img.detach().cpu())
            input_img = terrainColorMap(norm_input_img.detach().cpu())
        elif mod == "brightness_temperature":
            # BRIGHTNESS TEMPERATURE IMAGE
            norm_recon_img: torch.Tensor = (x_hat[0, 0, ...] - x_hat[0, 0, ...].min()) / (x_hat[0, 0, ...].max() - x_hat[0, 0, ...].min())
            norm_input_img: torch.Tensor = (x[0, 0, ...] - x[0, 0, ...].min()) / (x[0, 0, ...].max() - x[0, 0, ...].min())
            reconstructed_img = temperatureColorMap(norm_recon_img.detach().cpu())
            input_img = temperatureColorMap(norm_input_img.detach().cpu())
        elif mod == "stokes":
            # STOKES IMAGE
            norm_recon_img: torch.Tensor = (x_hat[0, ...] - torch.amin(x_hat[0, ...], dim=(1, 2))[:, None, None]) / (torch.amax(x_hat[0, ...], dim=(1, 2))[:, None, None] - torch.amin(x_hat[0, ...], dim=(1, 2))[:, None, None])
            norm_input_img: torch.Tensor = (x[0, ...] - torch.amin(x[0, ...], dim=(1, 2))[:, None, None]) / (torch.amax(x[0, ...], dim=(1, 2))[:, None, None] - torch.amin(x[0, ...], dim=(1, 2))[:, None, None])
            reconstructed_img = norm_recon_img[(0, 2, 3), ...].detach().cpu().permute(1, 2, 0)
            input_img = norm_input_img[(0, 2, 3), ...].detach().cpu().permute(1, 2, 0)
        else:
            # SOMETHING ELSE
            norm_recon_img: torch.Tensor = (x_hat[0, 0, ...] - x_hat[0, 0, ...].min()) / (x_hat[0, 0, ...].max() - x_hat[0, 0, ...].min())
            norm_input_img: torch.Tensor = (x[0, 0, ...] - x[0, 0, ...].min()) / (x[0, 0, ...].max() - x[0, 0, ...].min())
            reconstructed_img = viridisColorMap(norm_recon_img.detach().cpu())
            input_img = viridisColorMap(norm_input_img.detach().cpu())
        
        b, c, h, w = x.shape
        combined_maps = torch.zeros(h, 2 * w + 2, 3)
        combined_maps[:, :w, :] = torch.from_numpy(input_img[:, :, 0:3])
        combined_maps[:, w+2:, :] = torch.from_numpy(reconstructed_img[:, :, 0:3])
        local_tensorboard.add_image(f'{mod}_tensor', combined_maps, global_step=self.global_step, dataformats="HWC")

    #########################################
    #   Useful functions for application    #
    #########################################
    @torch.no_grad()
    def forward_only_encoder(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """Does a forward pass through the tokenizers and encoder. Masks all modalities as full input.
        
        - NOTICE: This function is wrapped in `@torch.no_grad()`, so no training is possible with this function!

        Args:
            batch (Dict[str, Dict[str, torch.Tensor]]): Input modality dictionary. 

        Returns:
            torch.Tensor: Encoder output embeddings. Shape (batch_size, seq_length_encoder, embed_dim)
        """
        tokenized_batch = self.forward_tokenizers(batch)
        
        # Init masks , so that all tokens are configured as input
        for mod in self.modality_info.keys():
            tokenized_batch = init_full_input_modality(tokenized_batch, self.modality_info, domain=mod)
        
        # Forward pass embeddings
        encoder_mod_dict = {mod: self.encoder_embeddings[mod](d) for mod, d in tokenized_batch.items() if mod in self.encoder_embeddings}
        encoder_tokens, encoder_emb, encoder_mask, mod_mask = self.encoderMergerModule(encoder_mod_dict, self.hparams["num_input_tokens"])
        enc_x = encoder_tokens + encoder_emb
        
        output_embeddings = self.encoder(enc_x, encoder_mask=encoder_mask)
        
        return output_embeddings

def load_pretraining_state(model: MaeModel, checkpoint_path: str):
    """Loads a given checkpoint into the model. Even if new modalities were added.

    Args:
        model (MaeModel): Model to load weights into.
        checkpoint_path (str): Path to checkpoint.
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


if __name__ == "__main__":
    import warnings
    warnings.simplefilter(action='ignore', category=FutureWarning)
    warnings.simplefilter(action='ignore', category=UserWarning)
    torch.set_float32_matmul_precision('medium')
    # os.environ['CUDA_LAUNCH_BLOCKING']="1"
    # os.environ['TORCH_USE_CUDA_DSA'] = "1"

    #############################
    #   Setup modality infos    #
    #############################
    from data.modalityInfo import MODALITY_INFO
    used_modalities = ["titan", "iron", "aluminum", "calcium", "wac", "pyroxene", "brightness_temperature", "ibd1", "sc-pol", "op-pol", "plagioclase", "pos"]

    modality_info = {mod: MODALITY_INFO[mod] for mod in used_modalities}
    hparams = {
        # General Hyperparameters
        "lr": 5e-5,
        "betas": (0.9, 0.99),
        "weight_decay": 0.05,
        "gradient_clip_value": 3.0,
        "batch_size": 11,
        "loss_type": "mod",  # "mod" | "token"
        "pretrained4M": False,
        "num_epochs": 2048,

        # Masking
        "full_input": False,
        
        # Data related
        "data_dir": "/media/hdds/tsa/data/swirl-correlations",
        "imgSize": 128,
        "stride": 16,
        "num_workers": 8,

        # Transformer Hyperparameters
        "num_input_tokens": 2315, # 144, 288
        "num_target_tokens": 2315,
        "embed_dim": 132,
        "num_heads": 6,
        "encoder_depth": 6,
        "decoder_depth": 6,
        # More advanced paramters:
        "qkv_bias": False,
        "proj_bias": False,
        "gated_mlp": True,
        "mlp_bias": False,

        # Embedding hyperparameters
        "embedding_init_std": 0.15,

        # Used modalities:
        "used_modalities": used_modalities,

        # Pre-Trained model on only few modalities?
        "pretrained-model-weights": True,
        "pretrain_model_path": "/media/hdds/tsa/data/swirl-correlations/.multi-modal-8px/ti-fe-al-ca-wac-px-bt-ibd1-sc-op-pi/checkpoints/mae.ckpt",
    }
    tc.success("Hyperparameters configured \t [✓]")

    #########################
    #   Setup tokenizers    #
    #########################
    from tokenizer.loadCosmosTokenizer import loadCosmosTokenizer
    img_mods = [mod for mod in used_modalities if mod not in ["pos"]]
    tokenizers = loadCosmosTokenizer(tensorboard_logdir="/media/hdds/tsa/data/swirl-correlations", network_name=".tokenizerCosmos8px", modality_names=img_mods, eval=True)
    tc.success("Loaded tokenizers \t\t\t [✓]")

    #########################################
    #   Setup encoder / decoder embeddings  #
    #########################################
    encoder_embed = {mod: ImageTokenEncoderEmbedding(modality_info[mod]["vocabSize"], modality_info[mod]["effectivePatchSize"], modality_info[mod]["embed_dim"], image_size=modality_info[mod]["img_size"]) for mod in used_modalities if modality_info[mod]["type"]!="text"}
    decoder_embed = {mod: ImageTokenDecoderEmbedding(modality_info[mod]["vocabSize"], modality_info[mod]["effectivePatchSize"], modality_info[mod]["embed_dim"], image_size=modality_info[mod]["img_size"]) for mod in used_modalities if modality_info[mod]["type"]!="text"}
    tc.success("Created embedding models \t\t [✓]")
    if "pos" in used_modalities:
        encoder_embed['pos'] = SequenceEncoderEmbedding(vocab_size=modality_info['pos']["vocabSize"], max_length=modality_info['pos']["max_tokens"], dim_tokens=modality_info['pos']["embed_dim"], max_sincos_pos_emb=256)
        decoder_embed['pos'] = SequenceDecoderEmbedding(vocab_size=modality_info['pos']["vocabSize"], max_length=modality_info['pos']["max_tokens"], dim_tokens=modality_info['pos']["embed_dim"], max_sincos_pos_emb=256)
        tc.success("Added positional embeddings \t [✓]")

    #################################
    #   Create model and trainer    #
    #################################
    mae_model = MaeModel(hparams=hparams, modality_info=modality_info, encoder_embeddings=encoder_embed, decoder_embeddings=decoder_embed,
                         pretrained_tokenizers=tokenizers)
    tc.success("Created model \t\t\t [✓]")
    # +-------------------------------------+
    # |     Optional: Load pre training     |
    # +-------------------------------------+
    if hparams["pretrained-model-weights"]:
        load_pretraining_state(mae_model, checkpoint_path=hparams["pretrain_model_path"])
        tc.success("\t -> loaded weights of pretraining")

    ##################
    #   Setup data   #
    ##################
    from data.mmAllLoader import mmAllSwirls
    # Construct transformations
    transformation_mod = {cID: {mod: mod_dict[mod] for mod in used_modalities if mod != "pos"} for cID, mod_dict in transformation_dict.items()}
    dataModule = mmAllSwirls(data_dir=hparams["data_dir"], modality_info=modality_info, batch_size=hparams["batch_size"], img_size=hparams["imgSize"], 
                             stride=hparams["stride"], num_workers=hparams["num_workers"], transform=transformation_mod)
    tc.success("Created Datamodule \t\t [✓]")

    #################
    #   Training    #
    #################
    from lightning.pytorch.loggers import TensorBoardLogger
    from lightning.pytorch.strategies.ddp import DDPStrategy
    from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor

    latest_checkpoint = ModelCheckpoint(filename="latest-{epoch}-{step}", monitor="step", every_n_train_steps=50, save_top_k=1)
    lr_rate_monitor = LearningRateMonitor(logging_interval="step", log_momentum=False, log_weight_decay=False)
    logger = TensorBoardLogger("/media/hdds/tsa/data/swirl-correlations", name=".multi-modal-8px", version="ti-fe-al-ca-wac-px-bt-ibd1-sc-op-pi-pos-v2")
    tc.success("Training ready \t\t\t [✓]")
    trainer = pl.Trainer(max_epochs=hparams["num_epochs"], accumulate_grad_batches=5, gradient_clip_val=hparams["gradient_clip_value"],
                         strategy=DDPStrategy(accelerator="gpu", find_unused_parameters=True), logger=logger, callbacks=[latest_checkpoint, lr_rate_monitor],
                         num_sanity_val_steps=1, devices=[0])
    # Train the model
    trainer.fit(mae_model, dataModule)
    # Test the model
    trainer.test(mae_model, dataModule)

    print("finished!")
