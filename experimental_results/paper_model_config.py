"""Collect the facts about the paper checkpoint that the methods section needs (epochs, optimizer steps,
wall-clock for both training stages, parameter counts) into revision_results/paper_model_config.json."""
import os, sys, glob, json, datetime
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import yaml, torch
from common import PAPER_TB_PATH, STAGE1_TB_PATH, RESULTS_DIR, run_metadata, save_json


def ckpt_facts(tb_path):
    ck = os.path.join(tb_path, "checkpoints", "mae.ckpt")
    c = torch.load(ck, map_location="cpu", mmap=True, weights_only=False)
    sd = c["state_dict"]
    cnt = lambda pref: int(sum(v.numel() for k, v in sd.items() if k.startswith(pref)))
    facts = {
        "checkpoint": ck, "epoch": int(c["epoch"]), "global_step_optimizer_steps": int(c["global_step"]),
        "lightning_version": c.get("pytorch-lightning_version"),
        "lr_scheduler_state": c.get("lr_schedulers"),
        "params": {"encoder": cnt("encoder."), "decoder": cnt("decoder."), "decoder_proj_context": cnt("decoder_proj_context."),
                   "encoder_embeddings": cnt("encoder_embeddings."), "decoder_embeddings": cnt("decoder_embeddings."),
                   "decoderMergerModule": cnt("decoderMergerModule."), "frozen_tokenizers": cnt("tokenizers."),
                   "total_in_state_dict": int(sum(v.numel() for v in sd.values()))},
    }
    facts["params"]["trainable_transformer_total"] = sum(v for k, v in facts["params"].items() if k not in ("frozen_tokenizers", "total_in_state_dict"))
    return facts


def tb_facts(tb_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    f = sorted(glob.glob(os.path.join(tb_path, "events.out.tfevents*")))[0]
    ea = EventAccumulator(f, size_guidance={'scalars': 0}); ea.Reload()
    out = {"event_file": f}
    for t in ["train_loss_step", "train_loss_epoch", "val_loss"]:
        if t in ea.Tags()['scalars']:
            ev = ea.Scalars(t)
            out[t] = {"n_points": len(ev), "first_step": ev[0].step, "last_step": ev[-1].step,
                      "first_time": datetime.datetime.fromtimestamp(ev[0].wall_time).isoformat(),
                      "last_time": datetime.datetime.fromtimestamp(ev[-1].wall_time).isoformat(),
                      "wall_clock_hours": (ev[-1].wall_time - ev[0].wall_time) / 3600,
                      "first_value": ev[0].value, "last_value": ev[-1].value}
    if "train_loss_epoch" in out:
        n_ep = out["train_loss_epoch"]["n_points"]
        out["optimizer_steps_per_epoch"] = out["train_loss_epoch"]["last_step"] / n_ep if n_ep else None
    return out


def main():
    with open(os.path.join(PAPER_TB_PATH, "hparams.yaml")) as f:
        hp2 = yaml.unsafe_load(f)
    with open(os.path.join(STAGE1_TB_PATH, "hparams.yaml")) as f:
        hp1 = yaml.unsafe_load(f)
    s1, s2 = ckpt_facts(STAGE1_TB_PATH), ckpt_facts(PAPER_TB_PATH)
    t1, t2 = tb_facts(STAGE1_TB_PATH), tb_facts(PAPER_TB_PATH)
    acc = 5
    cfg = {
        "paper_checkpoint": PAPER_TB_PATH,
        "stage1_pretraining_11_modalities_no_pos": {
            "run_dir": STAGE1_TB_PATH, "hparams": hp1, "checkpoint": s1, "tensorboard": t1,
            "accumulate_grad_batches": acc, "effective_batch": hp1["batch_size"] * acc,
            "samples_seen": s1["global_step_optimizer_steps"] * hp1["batch_size"] * acc,
            "init": "from " + str(hp1.get("pretrain_model_path")),
        },
        "stage2_paper_model_12_modalities_with_pos": {
            "run_dir": PAPER_TB_PATH, "hparams": hp2, "checkpoint": s2, "tensorboard": t2,
            "accumulate_grad_batches": acc, "effective_batch": hp2["batch_size"] * acc,
            "samples_seen": s2["global_step_optimizer_steps"] * hp2["batch_size"] * acc,
            "init": "from stage-1 checkpoint " + str(hp2.get("pretrain_model_path")),
        },
        "optimizer": {"type": "AdamW", "lr": hp2["lr"], "betas": list(hp2["betas"]), "weight_decay": hp2["weight_decay"],
                      "grad_clip": hp2["gradient_clip_value"], "scheduler": "CosineAnnealingLR(T_max=10 epochs, eta_min=1e-8), stepped per epoch",
                      "drop_path_rate": 0.1, "activation": "SiLU", "gated_mlp": True},
        "notes": [
            "epoch is 0-indexed as stored by Lightning (epoch=5 means the checkpoint was written during the 6th epoch).",
            "global_step counts optimizer steps; each optimizer step consumes batch_size x 5 accumulated micro-batches.",
            "mae.ckpt is (re)written every 200 optimizer steps during training (MaeModel.training_step), so it is the step shown, not an end-of-training checkpoint.",
            "wall_clock_hours is the span between the first and last logged train_loss_step event of the run.",
            "Stage-1 trained on the same train/val split (Rumfold-T held out) with 11 modalities; stage 2 added pos and continued from it.",
        ],
        "collected": run_metadata(seed=0, config={}),
    }
    save_json(cfg, os.path.join(RESULTS_DIR, "paper_model_config.json"))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("checkpoint", "samples_seen", "effective_batch")} for k, v in cfg.items() if isinstance(v, dict) and "checkpoint" in v}, indent=1, default=str))
    print(json.dumps({k: v["tensorboard"].get("train_loss_step") for k, v in cfg.items() if isinstance(v, dict) and "tensorboard" in v}, indent=1))


if __name__ == "__main__":
    main()
