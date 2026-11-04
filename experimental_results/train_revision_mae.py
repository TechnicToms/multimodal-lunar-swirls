"""Re-train MAE variants for Experiments 2 and 3 with the paper's training code and hyper-parameters.

Variants (all share architecture 6+6 layers, dim 132, 6 heads, AdamW lr 5e-5, batch 11 x accumulate 5, ...):
  * exp2 run A / run B : full 12-modality masked model, different held-out complex   (--heldout_complex)
  * exp3 single-modality: --modalities wac  (or plagioclase), masking budget scaled to one modality
  * exp3 non-masked      : --full_input   (encoder sees all tokens, decoder predicts all tokens)
  * exp3 from-scratch control: full 12-modality masked model on the paper split (same budget as the ablations)

Initialisation: --init scratch (default) or --init stage1 (the paper's two-stage procedure, only valid when the
held-out complex is Rumfold-T because the stage-1 checkpoint was trained on every other complex).
"""
import os
import sys
import json
import time
import argparse
import warnings
from typing import Dict
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import lightning as pl
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, Callback

from common import (COMPLEXES, PAPER_TEST_COMPLEX, PAPER_MODALITIES, REVISION_DIR, STAGE1_TB_PATH, DATA_DIR,
                    run_metadata, save_json, seed_everything)
from trainModel import MaeModel, load_pretraining_state, tc
from data.modalityInfo import MODALITY_INFO
from data.transformations.transformation_dict import transformation_dict
from tokenizer.loadCosmosTokenizer import loadCosmosTokenizer
from embeddings.encoder_embeddings import ImageTokenEncoderEmbedding, SequenceEncoderEmbedding
from embeddings.decoder_embeddings import ImageTokenDecoderEmbedding, SequenceDecoderEmbedding
from revision_data import RevisionDataModule
from fast_attention import patch_attention


class FullInputMasking:
    """Masking-ratio-0 replacement for UnifiedMasking: every token is encoder input AND decoder target.

    Image modalities: input_mask all False, target_mask all False, decoder_attention_mask carries the
    4M convention (number of targets stored at the first target position).
    Text (pos): the whole padded sequence is the encoder input and, teacher-forced, also the decoder target.
    """
    def __init__(self, modality_info: Dict):
        self.modality_info = modality_info

    def __call__(self, mod_dict):
        from copy import deepcopy
        mod_dict = deepcopy(mod_dict)
        out = {}
        for mod, info in self.modality_info.items():
            d = mod_dict[mod]
            tok = d['tokens']
            B = tok.shape[0]
            dev = tok.device
            if info['type'] == 'img':
                n = info['max_tokens']
                d['tokens'] = tok.reshape(B, -1)
                d['input_mask'] = torch.zeros(B, n, dtype=torch.bool, device=dev)
                d['target_mask'] = torch.zeros(B, n, dtype=torch.bool, device=dev)
                dam = torch.zeros(B, n, dtype=torch.int, device=dev)
                dam[:, 0] = n
                d['decoder_attention_mask'] = dam
            else:
                L = tok.shape[1]
                seq = torch.cat([tok, tok], dim=1).to(torch.int)          # [input | target]
                input_mask = torch.ones(B, 2 * L, dtype=torch.bool, device=dev)
                input_mask[:, :L] = False
                target_mask = torch.ones(B, 2 * L, dtype=torch.bool, device=dev)
                target_mask[:, L:] = False
                dam = torch.zeros(B, 2 * L, dtype=torch.int, device=dev)
                dam[:, L:] = 1
                d['tokens'], d['input_mask'], d['target_mask'], d['decoder_attention_mask'] = seq, input_mask, target_mask, dam
            out[mod] = d
        return out


class RevisionMaeModel(MaeModel):
    """MaeModel without the tensorboard image logging inside training_step (which assumes a 'pos' modality)
    and with an optional non-masked objective."""
    def __init__(self, *args, full_input: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        if full_input:
            self.masking = FullInputMasking(self.modality_info)

    def _shared_step(self, batch):
        batch_with_tokens = self.forward_tokenizers(batch=batch)
        masked_batch = self.masking(batch_with_tokens)
        encoder_mod_dict = {mod: self.encoder_embeddings[mod](d) for mod, d in masked_batch.items() if mod in self.encoder_embeddings}
        decoder_mod_dict = {mod: self.decoder_embeddings[mod].forward_embed(d) for mod, d in masked_batch.items() if mod in self.decoder_embeddings}
        encoder_tokens, encoder_emb, encoder_mask, mod_mask = self.encoderMergerModule(encoder_mod_dict, self.hparams["num_input_tokens"])
        decoder_tokens, decoder_emb, decoder_mask, target_ids, decoder_attention_mask, decoder_mod_mask = self.decoderMergerModule(decoder_mod_dict, self.hparams["num_target_tokens"])
        y = self(encoder_tokens + encoder_emb, encoder_mask, decoder_tokens + decoder_emb, encoder_emb, decoder_attention_mask)
        return self.forward_loss(y, target_ids, decoder_mod_dict, decoder_mod_mask, self.hparams["loss_type"])

    def training_step(self, batch, batch_idx):
        loss, mod_loss = self._shared_step(batch)
        self.log('train_loss', loss, on_step=True, on_epoch=True, logger=True)
        for mod, v in mod_loss.items():
            self.log('train_loss_' + mod, v, on_step=True, on_epoch=True, logger=True)
        return {'loss': loss}

    def validation_step(self, batch, batch_idx):
        loss, mod_loss = self._shared_step(batch)
        self.log('val_loss', loss, logger=True)
        for mod, v in mod_loss.items():
            self.log('val_loss_' + mod, v, logger=True)
        return {'val_loss': loss}


class WallClock(Callback):
    def __init__(self, run_dir, config):
        self.run_dir, self.config = run_dir, config
        self.t0 = None

    def on_train_start(self, trainer, pl_module):
        self.t0 = time.time()
        self._write(trainer, pl_module, finished=False)

    def on_train_epoch_end(self, trainer, pl_module):
        self._write(trainer, pl_module, finished=False)

    def on_train_end(self, trainer, pl_module):
        self._write(trainer, pl_module, finished=True)

    def _write(self, trainer, pl_module, finished):
        n_tr = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        parts = {k: sum(p.numel() for p in getattr(pl_module, k).parameters()) for k in
                 ["encoder", "decoder", "decoder_proj_context", "encoder_embeddings", "decoder_embeddings", "decoderMergerModule"]}
        info = {**self.config, "global_step": trainer.global_step, "epoch": trainer.current_epoch,
                "wall_clock_hours": (time.time() - self.t0) / 3600 if self.t0 else None, "finished": finished,
                "params_trainable": int(n_tr), "params_by_module": {k: int(v) for k, v in parts.items()},
                "params_encoder": int(parts["encoder"])}
        save_json(info, os.path.join(self.run_dir, "config.json"))


def build_model(modalities, hparams, tokenizers, full_input):
    modality_info = {m: MODALITY_INFO[m] for m in modalities}
    enc = {m: ImageTokenEncoderEmbedding(modality_info[m]["vocabSize"], modality_info[m]["effectivePatchSize"], modality_info[m]["embed_dim"], image_size=modality_info[m]["img_size"]) for m in modalities if modality_info[m]["type"] != "text"}
    dec = {m: ImageTokenDecoderEmbedding(modality_info[m]["vocabSize"], modality_info[m]["effectivePatchSize"], modality_info[m]["embed_dim"], image_size=modality_info[m]["img_size"]) for m in modalities if modality_info[m]["type"] != "text"}
    if "pos" in modalities:
        enc['pos'] = SequenceEncoderEmbedding(vocab_size=modality_info['pos']["vocabSize"], max_length=modality_info['pos']["max_tokens"], dim_tokens=modality_info['pos']["embed_dim"], max_sincos_pos_emb=256)
        dec['pos'] = SequenceDecoderEmbedding(vocab_size=modality_info['pos']["vocabSize"], max_length=modality_info['pos']["max_tokens"], dim_tokens=modality_info['pos']["embed_dim"], max_sincos_pos_emb=256)
    return RevisionMaeModel(hparams=hparams, modality_info=modality_info, encoder_embeddings=enc, decoder_embeddings=dec,
                            pretrained_tokenizers=tokenizers, full_input=full_input)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--heldout_complex", default=PAPER_TEST_COMPLEX, choices=list(COMPLEXES.keys()))
    ap.add_argument("--modalities", nargs="+", default=PAPER_MODALITIES)
    ap.add_argument("--num_input_tokens", type=int, default=2315)
    ap.add_argument("--num_target_tokens", type=int, default=2315)
    ap.add_argument("--full_input", action="store_true", help="masking ratio 0 (non-masked autoencoder)")
    ap.add_argument("--init", default="scratch", choices=["scratch", "stage1"])
    ap.add_argument("--max_steps", type=int, required=True, help="optimizer steps (each = batch_size x accumulate samples)")
    ap.add_argument("--max_epochs", type=int, default=2048)
    ap.add_argument("--batch_size", type=int, default=11)
    ap.add_argument("--accumulate", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--ckpt_every", type=int, default=200)
    ap.add_argument("--log_root", default=os.path.join(REVISION_DIR, "runs"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    warnings.simplefilter(action='ignore', category=FutureWarning)
    warnings.simplefilter(action='ignore', category=UserWarning)
    torch.set_float32_matmul_precision('medium')
    patch_attention()   # memory-efficient SDPA, numerically equivalent to model_utils.Attention (see fast_attention.py)
    seed_everything(args.seed)
    pl.seed_everything(args.seed, workers=True)

    used = list(args.modalities)
    n_img = len([m for m in used if m != 'pos'])
    total_tokens = 256 * n_img + (MODALITY_INFO['pos']['max_tokens'] if 'pos' in used else 0)
    hparams = {
        "lr": 5e-5, "betas": (0.9, 0.99), "weight_decay": 0.05, "gradient_clip_value": 3.0, "batch_size": args.batch_size,
        "loss_type": "mod", "pretrained4M": False, "num_epochs": args.max_epochs, "full_input": args.full_input,
        "data_dir": DATA_DIR, "imgSize": 128, "stride": args.stride, "num_workers": args.num_workers,
        "num_input_tokens": args.num_input_tokens, "num_target_tokens": args.num_target_tokens,
        "embed_dim": 132, "num_heads": 6, "encoder_depth": 6, "decoder_depth": 6,
        "qkv_bias": False, "proj_bias": False, "gated_mlp": True, "mlp_bias": False, "embedding_init_std": 0.15,
        "used_modalities": used, "pretrained-model-weights": args.init == "stage1",
        "pretrain_model_path": os.path.join(STAGE1_TB_PATH, "checkpoints", "mae.ckpt") if args.init == "stage1" else None,
        # revision bookkeeping
        "heldout_complex": args.heldout_complex, "accumulate_grad_batches": args.accumulate, "max_steps": args.max_steps,
        "seed": args.seed, "init": args.init, "visible_token_fraction": 1.0 if args.full_input else args.num_input_tokens / total_tokens,
        "total_tokens_per_sample": total_tokens, "attention_impl": "sdpa_efficient_padded_headdim (fast_attention.py)",
    }
    img_mods = [m for m in used if m != "pos"]
    tokenizers = loadCosmosTokenizer(tensorboard_logdir=DATA_DIR, network_name=".tokenizerCosmos8px", modality_names=img_mods, eval=True)
    model = build_model(used, hparams, tokenizers, args.full_input)
    if args.init == "stage1":
        assert args.heldout_complex == PAPER_TEST_COMPLEX, "stage-1 checkpoint saw every complex except Rumfold-T"
        load_pretraining_state(model, checkpoint_path=hparams["pretrain_model_path"])
        tc.success("loaded stage-1 weights")

    # the tile datasets always need 'pos' in their modality_info (position strings are tokenised in __getitem__);
    # modalities that the model does not use are simply ignored by MaeModel.forward_tokenizers.
    modality_info = {m: MODALITY_INFO[m] for m in used + (['pos'] if 'pos' not in used else [])}
    transformation_mod = {cID: {m: d[m] for m in used if m != "pos"} for cID, d in transformation_dict.items()}
    dm = RevisionDataModule(data_dir=DATA_DIR, modality_info=modality_info, batch_size=args.batch_size, img_size=128,
                            stride=args.stride, num_workers=args.num_workers, transform=transformation_mod,
                            heldout_complex=args.heldout_complex)

    run_dir = os.path.join(args.log_root, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    tb_logger = TensorBoardLogger(args.log_root, name="", version=args.run_name)
    csv_logger = CSVLogger(args.log_root, name="", version=args.run_name)
    ckpt_cb = ModelCheckpoint(dirpath=os.path.join(run_dir, "checkpoints"), filename="mae", monitor="step", mode="max",
                              every_n_train_steps=args.ckpt_every, save_top_k=1, save_last=False, enable_version_counter=False)
    config = {"args": vars(args), "hparams": {k: (list(v) if isinstance(v, tuple) else v) for k, v in hparams.items()},
              "run_dir": run_dir, **run_metadata(args.seed, {})}
    trainer = pl.Trainer(max_epochs=args.max_epochs, max_steps=args.max_steps, accumulate_grad_batches=args.accumulate,
                         gradient_clip_val=hparams["gradient_clip_value"], accelerator="gpu", devices=[args.device],
                         logger=[tb_logger, csv_logger], callbacks=[ckpt_cb, LearningRateMonitor(logging_interval="step"), WallClock(run_dir, config)],
                         num_sanity_val_steps=1, log_every_n_steps=50, enable_progress_bar=False)
    resume_path = os.path.join(run_dir, "checkpoints", "mae.ckpt") if args.resume else None
    trainer.fit(model, dm, ckpt_path=resume_path if (resume_path and os.path.exists(resume_path)) else None)
    trainer.save_checkpoint(os.path.join(run_dir, "checkpoints", "mae.ckpt"))
    save_json({**dm.split_summary, "train_complexes": [c for c in COMPLEXES if c != args.heldout_complex]}, os.path.join(run_dir, "split.json"))
    tc.success(f"finished {args.run_name}")


if __name__ == "__main__":
    main()
