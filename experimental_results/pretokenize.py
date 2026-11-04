"""Pre-tokenise every 128x128 tile of every site with the frozen Cosmos VQ-VAE tokenizers.

The tokenizers are frozen and deterministic (eval mode, VQ argmin), so the token ids of a tile are
identical to what ``MaeModel.forward_tokenizers`` produces on the fly during training.  Caching them
removes the (dominant) tokenizer cost from the retraining runs of Experiments 2 and 3.

Per site id a ``.npz`` is written with
    tokens      int16  (N, 11, 256)  Cosmos tokens per image modality (order = IMAGE_MODALITIES)
    pos_tokens  int16  (N, 64)       regex position tokens (padded)
    labels      bool   (N, 256)      swirl label per 8x8 token (majority vote, same rule as the probe)
    swirl_frac  float16(N, 256)      fraction of swirl pixels per token
    points      int32  (N, 2)        tile origin (x0, y0) in site pixel coordinates
    tile_ids    int32  (N,)          index of the tile in the site's stride-``stride`` grid (dataset index)
and a ``meta.json`` with lat/long ranges, image size and the grid definition.
"""
import os
import sys
import json
import argparse
import time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import tqdm
from torch.utils.data import DataLoader

from common import (COMPLEXES, IMAGE_MODALITIES, PRETOK_DIR, DATA_DIR, build_site_dataset, token_labels_from_mask,
                    PATCH, TOKENS_PER_IMAGE, run_metadata, save_json)
from tokenizer.loadCosmosTokenizer import loadCosmosTokenizer


def tokenize_site(complex_key: str, site_id: str, tokenizers, device, stride: int, batch_size: int, num_workers: int, out_dir: str):
    out_path = os.path.join(out_dir, complex_key, f"{site_id}_stride{stride}.npz")
    if os.path.exists(out_path):
        print(f"[skip] {out_path} exists")
        return
    ds = build_site_dataset(complex_key, site_id, IMAGE_MODALITIES + ['pos'], stride=stride, with_mask=True, with_transform=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    n = len(ds)
    tokens = np.zeros((n, len(IMAGE_MODALITIES), TOKENS_PER_IMAGE), dtype=np.int16)
    pos_tokens = np.zeros((n, ds.modality_info['pos']['max_tokens']), dtype=np.int16)
    labels = np.zeros((n, TOKENS_PER_IMAGE), dtype=bool)
    swirl_frac = np.zeros((n, TOKENS_PER_IMAGE), dtype=np.float16)
    i0 = 0
    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc=f"{complex_key}/{site_id} (n={n})", leave=False):
            B = batch['pos']['tokens'].shape[0]
            for mi, mod in enumerate(IMAGE_MODALITIES):
                x = batch[mod]['tensor'].to(device).to(torch.float)
                tok = tokenizers[mod].tokenize(x)
                tokens[i0:i0 + B, mi] = tok.reshape(B, -1).cpu().numpy().astype(np.int16)
            pos_tokens[i0:i0 + B] = batch['pos']['tokens'].numpy().astype(np.int16)
            mask = batch['swirl-mask']['tensor']
            labels[i0:i0 + B] = token_labels_from_mask(mask)
            frac = mask.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH).flatten(-2, -1).float().mean(-1).reshape(B, -1)
            swirl_frac[i0:i0 + B] = frac.numpy().astype(np.float16)
            i0 += B
    assert i0 == n
    points = ds.points.numpy().astype(np.int32)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, tokens=tokens, pos_tokens=pos_tokens, labels=labels, swirl_frac=swirl_frac, points=points,
             tile_ids=np.arange(n, dtype=np.int32))
    h, w = ds.raw_data['wac'].shape[:2]
    meta = {
        "complex": complex_key, "site_id": site_id, "stride": stride, "img_size": 128, "patch": PATCH, "ppd": 300,
        "n_tiles": int(n), "site_height_px": int(h), "site_width_px": int(w),
        "lat_range": [float(ds.lat_range[0]), float(ds.lat_range[1])],
        "long_range": [float(ds.long_range[0]), float(ds.long_range[1])],
        "modalities": IMAGE_MODALITIES, "pos_max_tokens": int(ds.modality_info['pos']['max_tokens']),
        "label_rule": "token positive iff > 32 of its 64 pixels are inside a Denevi et al. 2016 swirl polygon",
    }
    save_json(meta, os.path.join(out_dir, complex_key, f"{site_id}_stride{stride}_meta.json"))
    print(f"[done] {complex_key}/{site_id}: {n} tiles, pos-rate(tokens)={labels.mean():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--complexes", nargs="*", default=list(COMPLEXES.keys()))
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--out_dir", default=PRETOK_DIR)
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizers = loadCosmosTokenizer(tensorboard_logdir=DATA_DIR, network_name=".tokenizerCosmos8px",
                                     modality_names=IMAGE_MODALITIES, eval=True).to(device)
    t0 = time.time()
    for ck in args.complexes:
        for sid in COMPLEXES[ck]['ids']:
            if args.sites and sid not in args.sites:
                continue
            tokenize_site(ck, sid, tokenizers, device, args.stride, args.batch_size, args.num_workers, args.out_dir)
    save_json(run_metadata(seed=0, config=vars(args), extra={"elapsed_s": time.time() - t0}),
              os.path.join(args.out_dir, f"pretokenize_run_stride{args.stride}.json"))


if __name__ == "__main__":
    main()
