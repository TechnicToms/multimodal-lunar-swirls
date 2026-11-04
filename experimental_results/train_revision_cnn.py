"""Train the CNN ablation (Experiment 3) on the paper split with the paper's optimizer settings and budget."""
import os
import sys
import time
import argparse
import warnings
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import lightning as pl
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, Callback

from common import COMPLEXES, PAPER_TEST_COMPLEX, IMAGE_MODALITIES, REVISION_DIR, DATA_DIR, run_metadata, save_json, seed_everything
from data.modalityInfo import MODALITY_INFO
from data.transformations.transformation_dict import transformation_dict
from tokenizer.loadCosmosTokenizer import loadCosmosTokenizer
from revision_data import RevisionDataModule
from cnn_model import CnnAutoencoder
from trainModel import tc


class WallClock(Callback):
    def __init__(self, run_dir, config):
        self.run_dir, self.config, self.t0 = run_dir, config, None

    def on_train_start(self, trainer, pl_module):
        self.t0 = time.time(); self._write(trainer, pl_module, False)

    def on_train_epoch_end(self, trainer, pl_module):
        self._write(trainer, pl_module, False)

    def on_train_end(self, trainer, pl_module):
        self._write(trainer, pl_module, True)

    def _write(self, trainer, m, finished):
        info = {**self.config, "global_step": trainer.global_step, "epoch": trainer.current_epoch,
                "wall_clock_hours": (time.time() - self.t0) / 3600 if self.t0 else None, "finished": finished,
                "params_trainable": int(sum(p.numel() for p in m.parameters() if p.requires_grad)),
                "params_encoder": int(sum(p.numel() for p in m.encoder.parameters())),
                "params_decoder": int(sum(p.numel() for p in m.decoder.parameters()))}
        save_json(info, os.path.join(self.run_dir, "config.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="exp3_cnn")
    ap.add_argument("--heldout_complex", default=PAPER_TEST_COMPLEX, choices=list(COMPLEXES.keys()))
    ap.add_argument("--visible_fraction", type=float, default=2315 / 2880)
    ap.add_argument("--max_steps", type=int, required=True)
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
    seed_everything(args.seed)
    pl.seed_everything(args.seed, workers=True)

    used = list(IMAGE_MODALITIES)
    hparams = {"lr": 5e-5, "betas": (0.9, 0.99), "weight_decay": 0.05, "gradient_clip_value": 3.0, "batch_size": args.batch_size,
               "embed_dim": 132, "widths": [56, 112, 132], "visible_fraction": args.visible_fraction, "used_modalities": used,
               "heldout_complex": args.heldout_complex, "accumulate_grad_batches": args.accumulate, "max_steps": args.max_steps,
               "seed": args.seed, "stride": args.stride, "imgSize": 128, "model_type": "cnn_resnet_ablation"}
    tokenizers = loadCosmosTokenizer(tensorboard_logdir=DATA_DIR, network_name=".tokenizerCosmos8px", modality_names=used, eval=True)
    model = CnnAutoencoder(hparams, {m: MODALITY_INFO[m] for m in used}, tokenizers)
    tc.info(f"CNN encoder params: {sum(p.numel() for p in model.encoder.parameters())}, decoder: {sum(p.numel() for p in model.decoder.parameters())}")

    modality_info = {m: MODALITY_INFO[m] for m in used + ['pos']}   # datasets require 'pos'; the CNN ignores it
    transformation_mod = {cID: {m: d[m] for m in used} for cID, d in transformation_dict.items()}
    dm = RevisionDataModule(data_dir=DATA_DIR, modality_info=modality_info, batch_size=args.batch_size, img_size=128,
                            stride=args.stride, num_workers=args.num_workers, transform=transformation_mod, heldout_complex=args.heldout_complex)
    run_dir = os.path.join(args.log_root, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    tb_logger = TensorBoardLogger(args.log_root, name="", version=args.run_name)
    csv_logger = CSVLogger(args.log_root, name="", version=args.run_name)
    ckpt_cb = ModelCheckpoint(dirpath=os.path.join(run_dir, "checkpoints"), filename="mae", monitor="step", mode="max",
                              every_n_train_steps=args.ckpt_every, save_top_k=1, save_last=False, enable_version_counter=False)
    config = {"args": vars(args), "hparams": {k: (list(v) if isinstance(v, tuple) else v) for k, v in hparams.items()}, "run_dir": run_dir, **run_metadata(args.seed, {})}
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
