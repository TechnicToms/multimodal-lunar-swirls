"""Experiment 2 / 3 evaluation of one model on one (held-out) complex:

  (a) reconstruction metrics per modality (SSIM / PSNR / RMSE, same code as the paper's recon_image table),
  (b) spatial-coupling contrasts  Delta = mean(in-swirl deviation) - mean(off-swirl deviation)  for the targets
      wac / brightness_temperature / sc-pol against the groups m3_derived / radar / phys_thermal, LOO and LOI
      variants, with 1000-sample bootstrap CIs over patches (exp9 code re-used for MAE models),
  (c) per-patch deviation maps (.npy, [N_tiles, 16, 16]) with a grid.json describing every tile.

Works for MaeModel runs (--model_kind mae) and the CNN ablation (--model_kind cnn).
"""
import os
import sys
import json
import time
import argparse
from typing import Dict, List
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import tqdm
from torch.utils.data import ConcatDataset, DataLoader

from common import (COMPLEXES, PAPER_TEST_COMPLEX, PAPER_TB_PATH, RESULTS_DIR, IMAGE_MODALITIES, PATCHES_PER_SIDE, PATCH,
                    build_site_dataset, bootstrap_contrast, run_metadata, save_json, seed_everything)
from experiment_utils import load_pretrained_model, tc
from exp7_recon_acc import ReconstructionEvaluator, extract_and_save_dataset_stats
from exp9_anomaly_group import run_multi_condition_analysis, _get_available_groups, METADATA_MODS, MODALITY_GROUPS_COMBINED
from exp8_anomaly import _compute_patch_mask
from prediction.prediction_utils import init_full_input_modality

TARGETS = ["wac", "brightness_temperature", "sc-pol"]
GROUPS = ["m3_derived", "radar", "phys_thermal"]


def load_model(args, device):
    if args.model_kind == "mae":
        return load_pretrained_model(tb_path=args.tb_path, device=device)
    from cnn_model import load_cnn_model
    return load_cnn_model(args.tb_path, device)


def model_modalities(model, kind):
    if kind == "mae":
        return [m for m in model.modality_info if m != 'swirl-mask']
    return list(model.image_mods)


def to_device(batch, device):
    return {mod: {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in d.items()} for mod, d in batch.items()}


# ---------------------------------------------------------------------------
# (a) reconstruction
# ---------------------------------------------------------------------------
@torch.no_grad()
def self_masked_predict(model, batch, target_mod: str, visible_fraction: float, gen: torch.Generator):
    """Reconstruct ``target_mod`` from its own visible tokens (fraction = visible_fraction) plus every other
    modality fully visible.  Returns the reconstructed image (gt tokens at visible positions, predicted at masked)."""
    mod_dict = model.forward_tokenizers({m: d for m, d in batch.items() if m in model.modality_info})
    for m in mod_dict:
        if m != target_mod:
            mod_dict = init_full_input_modality(mod_dict, model.modality_info, m)
    d = mod_dict[target_mod]
    tok = d['tokens'].reshape(d['tokens'].shape[0], -1)
    B, N = tok.shape
    n_vis = int(round(visible_fraction * N))
    perm = torch.stack([torch.randperm(N, generator=gen) for _ in range(B)]).to(tok.device)
    input_mask = torch.ones(B, N, dtype=torch.bool, device=tok.device)
    input_mask.scatter_(1, perm[:, :n_vis], False)                    # False = visible
    d.update({'tokens': tok, 'input_mask': input_mask, 'target_mask': ~input_mask,
              'decoder_attention_mask': torch.zeros(B, N, dtype=torch.int, device=tok.device)})
    enc = {m: model.encoder_embeddings[m](dd) for m, dd in mod_dict.items() if m in model.encoder_embeddings}
    dec = {target_mod: model.decoder_embeddings[target_mod].forward_embed(d)}
    et, ee, em, _ = model.encoderMergerModule.forward_predict(enc)
    dt, de, dm, _, mod_pos = model.decoderMergerModule.forward_predict(decoder_mod_dict=dec, target_mod=target_mod)
    y = model(et + ee, em, dt + de, ee, decoder_attention_mask=None)
    logits = model.decoder_embeddings[target_mod].forward_logits(y)
    pred = torch.argmax(logits, dim=-1)                                 # (B, n_masked)
    full = tok.clone()
    full.scatter_(1, mod_pos, pred.to(full.dtype))
    return model.detokenize_mod(full, target_mod)


def run_reconstruction(model, kind, loader, out_dir, device, modes: List[str], visible_fraction: float, seed: int):
    stats_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "data", "transformations", "overall_statistics.pt")
    stats_path = os.path.normpath(stats_path)
    modality_stats = torch.load(stats_path, weights_only=True)
    mods = model_modalities(model, kind)
    ranges = extract_and_save_dataset_stats(loader, {m: {"type": "img"} for m in mods if m != 'pos'}, modality_stats, out_dir)
    rows = []
    for mode in modes:
        evaluator = ReconstructionEvaluator(device, modality_stats)
        evaluator.set_data_ranges(ranges)
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for batch in tqdm.tqdm(loader, desc=f"recon[{mode}]"):
                bd = to_device({m: d for m, d in batch.items() if m in mods}, device)
                if kind == "mae" and mode == "cross_modal_loo":
                    res = model.predict_step(bd)
                    for m, r in res.items():
                        if model.modality_info[m]["type"] == "img":
                            evaluator.update_image_metrics(r["tensor"], r["gt_tensor"], m)
                        else:
                            evaluator.update_text_metrics(r["text"], r["gt_text"], m)
                elif kind == "mae" and mode == "self_masked":
                    for m in mods:
                        if model.modality_info[m]["type"] != "img":
                            continue
                        rec = self_masked_predict(model, bd, m, visible_fraction, gen)
                        evaluator.update_image_metrics(rec, bd[m]["tensor"], m)
                elif kind == "cnn":
                    for m in mods:
                        logits = model.predict_tokens(bd, m, exclude_mods=[])
                        tok = torch.argmax(logits, dim=-1)
                        rec = model.tokenizers[m].detokenize(tok)
                        evaluator.update_image_metrics(rec, bd[m]["tensor"], m)
                else:
                    raise ValueError(mode)
        metrics = evaluator.compute()
        for m, v in metrics.items():
            rows.append({"modality": m, "mode": mode, **v})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "recon_metrics.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# (b, c) coupling
# ---------------------------------------------------------------------------
@torch.no_grad()
def cnn_multi_condition(model, batch, target_mod, groups, all_data_mods):
    ce = torch.nn.CrossEntropyLoss(reduction='none')
    gt = model.tokenizers[target_mod].tokenize(batch[target_mod]['tensor'].float()).reshape(-1, PATCHES_PER_SIDE ** 2)
    B = gt.shape[0]

    def loss_of(exclude):
        logits = model.predict_tokens(batch, target_mod, exclude_mods=exclude)
        return ce(logits.reshape(-1, logits.shape[-1]), gt.reshape(-1).long()).reshape(B, PATCHES_PER_SIDE, PATCHES_PER_SIDE).cpu(), logits

    loss_full, logits_full = loss_of([])
    res = {"full": {"loss": loss_full}}
    p_full = torch.softmax(logits_full, dim=-1)
    for g, gmods in groups.items():
        for variant, excl in [("loo", gmods), ("loi", [m for m in all_data_mods if m not in gmods and m != target_mod])]:
            loss_c, logits_c = loss_of(excl)
            kl = torch.nn.functional.kl_div(torch.log_softmax(logits_c, dim=-1), p_full, reduction='none', log_target=False).sum(-1)
            res[f"{variant}_{g}"] = {"loss": loss_c, "deviation": loss_c - loss_full,
                                     "kl_div": kl.cpu().reshape(B, PATCHES_PER_SIDE, PATCHES_PER_SIDE)}
    return res


def run_coupling(model, kind, complexes, out_dir, device, n_boot, seed, batch_size, targets, groups_wanted, with_transform=True):
    mods = model_modalities(model, kind)
    all_data_mods = [m for m in mods if m not in METADATA_MODS]
    dev_dir = os.path.join(out_dir, "deviation_maps")
    os.makedirs(dev_dir, exist_ok=True)
    rows, grid = [], []
    acc: Dict[str, List[torch.Tensor]] = {}
    patch_masks = []
    first = True
    for ck in complexes:
        for sid in COMPLEXES[ck]['ids']:
            ds = build_site_dataset(ck, sid, mods, stride=64, with_mask=True, with_transform=with_transform)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
            pts = ds.points.numpy()
            for bi, batch in enumerate(tqdm.tqdm(loader, desc=f"coupling {ck}/{sid}", leave=False)):
                B = batch['swirl-mask']['tensor'].shape[0]
                pm = _compute_patch_mask(batch['swirl-mask']['tensor'][:, 0].bool())
                patch_masks.append(pm)
                bd = to_device({m: d for m, d in batch.items() if m != 'swirl-mask'}, device)
                for t in targets:
                    if t not in all_data_mods:
                        continue
                    groups = {g: v for g, v in _get_available_groups(all_data_mods, t, combined=True).items() if g in groups_wanted}
                    if kind == "mae":
                        res = run_multi_condition_analysis(model, bd, t, groups, all_data_mods)
                    else:
                        res = cnn_multi_condition(model, bd, t, groups, all_data_mods)
                    acc.setdefault(f"{t}__full_loss", []).append(res["full"]["loss"])
                    for g in groups:
                        for v in ["loo", "loi"]:
                            acc.setdefault(f"{t}__{g}__{v}__deviation", []).append(res[f"{v}_{g}"]["deviation"])
                            acc.setdefault(f"{t}__{g}__{v}__kl_div", []).append(res[f"{v}_{g}"]["kl_div"])
                for i in range(B):
                    j = bi * batch_size + i
                    grid.append({"complex": ck, "site": sid, "tile_index_in_site": int(j), "x0": int(pts[j, 0]), "y0": int(pts[j, 1]),
                                 "lat_range": [float(ds.lat_range[0]), float(ds.lat_range[1])],
                                 "long_range": [float(ds.long_range[0]), float(ds.long_range[1])]})
    patch_mask = torch.cat(patch_masks).numpy()                          # (N, 16, 16) True = in swirl
    np.save(os.path.join(dev_dir, "patch_swirl_mask.npy"), patch_mask)
    in_m, off_m = patch_mask.reshape(-1), ~patch_mask.reshape(-1)
    for key, lst in acc.items():
        arr = torch.cat(lst).numpy().astype(np.float32)
        np.save(os.path.join(dev_dir, key.replace("__", "_") + ".npy"), arr)
        parts = key.split("__")
        if len(parts) == 4:
            t, g, v, metric = parts
            flat = arr.reshape(-1)
            delta, lo, hi = bootstrap_contrast(flat[in_m], flat[off_m], n_boot=n_boot, seed=seed)
            rows.append({"target": t, "group": g, "variant": v, "metric": metric, "delta": delta, "ci_low": lo, "ci_high": hi,
                         "mean_in": float(flat[in_m].mean()), "mean_off": float(flat[off_m].mean()),
                         "n_in": int(in_m.sum()), "n_off": int(off_m.sum()), "n_tiles": int(arr.shape[0])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "coupling_contrasts.csv"), index=False)
    save_json({"tiles": grid, "tile_px": 128, "patch_px": PATCH, "patches_per_side": PATCHES_PER_SIDE, "ppd": 300, "stride_px": 64,
               "array_layout": "[n_tiles, 16, 16] indexed like the tiles list; row = patch row (north->south), col = patch col (west->east)",
               "pixel_to_lonlat": "lon = long_range[0] + (x0 + col*8 + 4)/300 ; lat = lat_range[1] - (y0 + row*8 + 4)/300",
               "deviation": "per-patch token cross-entropy with the group withheld (loo) / only the group visible (loi) minus the full-input cross-entropy",
               "swirl_mask_rule": "patch in-swirl iff > 50% of its 64 pixels are inside a swirl polygon",
               "complexes": complexes}, os.path.join(dev_dir, "grid.json"))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tb_path", default=PAPER_TB_PATH)
    ap.add_argument("--model_kind", default="mae", choices=["mae", "cnn"])
    ap.add_argument("--heldout_complex", default=PAPER_TEST_COMPLEX)
    ap.add_argument("--complexes", nargs="*", default=None, help="complexes to evaluate on (default: the held-out one)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--recon_modes", nargs="*", default=["cross_modal_loo"], help="cross_modal_loo | self_masked (mae); cnn ignores")
    ap.add_argument("--visible_fraction", type=float, default=2315 / 2880)
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--groups", nargs="*", default=GROUPS)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_recon", action="store_true")
    ap.add_argument("--skip_coupling", action="store_true")
    ap.add_argument("--no_transform", action="store_true", help="DIAGNOSTIC: feed un-normalised tiles like the original exp8/exp9 scripts did")
    args = ap.parse_args()
    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    complexes = args.complexes or [args.heldout_complex]
    t0 = time.time()
    model = load_model(args, device)
    mods = model_modalities(model, args.model_kind)
    tc.info(f"model={args.tb_path} kind={args.model_kind} modalities={mods} complexes={complexes}")

    if not args.skip_recon:
        dss = [build_site_dataset(ck, sid, mods, stride=64, with_mask=True, with_transform=True) for ck in complexes for sid in COMPLEXES[ck]['ids']]
        loader = DataLoader(ConcatDataset(dss), batch_size=5, shuffle=False, num_workers=4)
        modes = ["cnn"] if args.model_kind == "cnn" else args.recon_modes
        df = run_reconstruction(model, args.model_kind, loader, args.out_dir, device, modes, args.visible_fraction, args.seed)
        print(df.to_string())
    if not args.skip_coupling and len(mods) > 1:
        df = run_coupling(model, args.model_kind, complexes, args.out_dir, device, args.n_boot, args.seed, args.batch_size, args.targets, args.groups, with_transform=not args.no_transform)
        print(df[df.metric == "deviation"].to_string())
    save_json(run_metadata(args.seed, vars(args), extra={"modalities": mods, "complexes": complexes, "elapsed_min": (time.time() - t0) / 60,
                                                        "group_definitions": {g: [m for m in MODALITY_GROUPS_COMBINED[g] if m in mods] for g in args.groups}}),
              os.path.join(args.out_dir, "metadata.json"))
    tc.success(f"done -> {args.out_dir}")


if __name__ == "__main__":
    main()
