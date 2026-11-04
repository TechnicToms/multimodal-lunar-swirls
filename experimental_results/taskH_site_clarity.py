"""Task H (follow-up): rank sites by how clearly the in-swirl deviation separates from off-swirl.

Deviation maps: exp3/paper_full_mae_allcomplexes (paper checkpoint, normalised inputs, loo m3_derived, targets wac/bt/sc-pol).
Patch validity from the raw rasters (raw cache): a patch is invalid if any of its 64 pixels is no-data in any used modality
(NaN in the M3 layers / ibd1 / wac, wac == 0, bt == 226.086 K Diviner fill, |radar| > 100 = Mini-RF fill).
Overlapping stride-64 tiles are averaged on the 8-px patch grid of the site (mosaic).  Stats are over valid mosaic patches.
Outputs: figdata/H1_site_clarity.csv, figdata/H1_clear_sites/<complex>_<site>/ (mosaics + valid mask), and valid_mask.npy for
the three existing H1 blocks.
"""
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from scipy.stats import mannwhitneyu
from common import RESULTS_DIR, REVISION_DIR, run_metadata, save_json

FD = os.path.join(RESULTS_DIR, "figdata")
SRC = os.path.join(RESULTS_DIR, "exp3", "paper_full_mae_allcomplexes", "deviation_maps")
TARGETS = ["wac", "brightness_temperature", "sc-pol"]
GROUP = "m3_derived"
RAW = os.path.join(REVISION_DIR, "raw_cache")
BT_FILL = 226.086


def invalid_pixels(raw):
    bad = np.zeros(raw["wac"].shape, dtype=bool)
    for m in ["titan", "iron", "aluminum", "calcium", "pyroxene", "plagioclase", "ibd1", "wac"]:
        a = raw[m].numpy() if hasattr(raw[m], "numpy") else raw[m]
        bad |= ~np.isfinite(a)
    bad |= raw["wac"].numpy() == 0
    bad |= np.abs(raw["brightness_temperature"].numpy() - BT_FILL) < 1e-3
    for m in ["sc-pol", "op-pol"]:
        bad |= np.abs(raw[m].numpy()) > 100
    return bad


def mosaic(site_tiles, arrays, H, W):
    """average overlapping tiles on the patch grid; returns dict of (H/8, W/8) arrays + count."""
    ph, pw = H // 8 + 16, W // 8 + 16
    acc = {k: np.zeros((ph, pw)) for k in arrays}; cnt = np.zeros((ph, pw))
    for i, t in site_tiles.iterrows():
        r, c = t.y0 // 8, t.x0 // 8
        for k, a in arrays.items():
            acc[k][r:r + 16, c:c + 16] += a[t.pos]
        cnt[r:r + 16, c:c + 16] += 1
    out = {k: np.where(cnt > 0, v / np.maximum(cnt, 1), np.nan) for k, v in acc.items()}
    return out, cnt


def main():
    tiles = pd.DataFrame(json.load(open(os.path.join(SRC, "grid.json")))["tiles"]); tiles["pos"] = np.arange(len(tiles))
    pm = np.load(os.path.join(SRC, "patch_swirl_mask.npy")).astype(float)
    dev = {t: np.load(os.path.join(SRC, f"{t}_{GROUP}_loo_deviation.npy")) for t in TARGETS}
    full = {t: np.load(os.path.join(SRC, f"{t}_full_loss.npy")) for t in TARGETS}
    rows, blocks = [], {}
    for (ck, site), st in tiles.groupby(["complex", "site"]):
        raw = torch.load(os.path.join(RAW, f"{ck}_{site}.pt"), map_location="cpu", weights_only=False)
        bad = invalid_pixels(raw); H, W = bad.shape
        # patch-level invalid fraction on the site grid
        ph, pw = H // 8, W // 8
        badp = bad[:ph * 8, :pw * 8].reshape(ph, 8, pw, 8).mean(axis=(1, 3))
        arrays = {"swirl": pm, **{f"dev_{t}": dev[t] for t in TARGETS}, **{f"full_{t}": full[t] for t in TARGETS}}
        mos, cnt = mosaic(st, arrays, H, W)
        valid = (cnt[:ph, :pw] > 0) & (badp == 0)
        swirl = mos["swirl"][:ph, :pw] > 0.5
        rec = {"complex": ck, "site": site, "n_tiles": len(st), "H_px": H, "W_px": W, "n_patches_covered": int((cnt[:ph, :pw] > 0).sum()),
               "frac_invalid": float(1 - valid.sum() / max((cnt[:ph, :pw] > 0).sum(), 1)),
               "n_in_valid": int((swirl & valid).sum()), "n_off_valid": int((~swirl & valid).sum())}
        blk = {"valid_mask": valid, "swirl_mask": swirl, "coverage": cnt[:ph, :pw]}
        for t in TARGETS:
            d = mos[f"dev_{t}"][:ph, :pw]; blk[f"{t}_{GROUP}_loo_deviation_mosaic"] = d; blk[f"{t}_full_loss_mosaic"] = mos[f"full_{t}"][:ph, :pw]
            a, b = d[swirl & valid], d[~swirl & valid]
            r = {f"{t}_mean_in": np.nan, f"{t}_mean_off": np.nan, f"{t}_delta": np.nan, f"{t}_median_in": np.nan, f"{t}_median_off": np.nan,
                 f"{t}_cohen_d": np.nan, f"{t}_auc": np.nan, f"{t}_p": np.nan, f"{t}_clip_p98": np.nan}
            if len(a) >= 20 and len(b) >= 20:
                sp = np.sqrt((a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1)) / (len(a) + len(b) - 2))
                u, p = mannwhitneyu(a, b, alternative="two-sided")
                r.update({f"{t}_mean_in": a.mean(), f"{t}_mean_off": b.mean(), f"{t}_delta": a.mean() - b.mean(), f"{t}_median_in": np.median(a),
                          f"{t}_median_off": np.median(b), f"{t}_cohen_d": (a.mean() - b.mean()) / sp, f"{t}_auc": u / (len(a) * len(b)), f"{t}_p": p,
                          f"{t}_clip_p98": np.percentile(np.abs(np.concatenate([a, b])), 98)})
            rec.update(r)
        rows.append(rec); blocks[(ck, site)] = blk
    df = pd.DataFrame(rows)
    df["clarity_wac"] = np.where((df.n_in_valid >= 100) & (df.frac_invalid < 0.3), df.wac_cohen_d.abs(), np.nan)
    df = df.sort_values("clarity_wac", ascending=False)
    df.to_csv(os.path.join(FD, "H1_site_clarity.csv"), index=False)
    # export mosaics for the clear sites (>=100 valid in-swirl patches, <50 % invalid, |d_wac| >= 0.5) and for the three sites already in H1
    sel = df[(df.n_in_valid >= 100) & (df.frac_invalid < 0.5) & (df.wac_cohen_d.abs() >= 0.5)]
    keep = list(sel[["complex", "site"]].itertuples(index=False, name=None))
    keep += [("rainer-gamma", "03029"), ("swirl-mare-ingenii", "04547"), ("swirl-rumfold-t", "04704")]
    out_dir = os.path.join(FD, "H1_clear_sites")
    for ck, site in dict.fromkeys(keep):
        fo = os.path.join(out_dir, f"{ck}_{site}"); os.makedirs(fo, exist_ok=True)
        blk = blocks[(ck, site)]; idx = {"arrays": {}, "stats": df[(df.complex == ck) & (df.site == site)].iloc[0].to_dict(),
               "note": "mosaic on the 8-px patch grid of the site (row = north->south, col = west->east, patch (r,c) covers px [8r:8r+8, 8c:8c+8]); "
                       "overlapping stride-64 tiles averaged; valid_mask False where any pixel of the patch is no-data in any modality or the patch is not covered; "
                       "recommended colour range: symmetric +-clip_p98 of the valid patches (stats), or a fixed +-2 nats for all sites"}
        for k, v in blk.items():
            np.save(os.path.join(fo, f"{k}.npy"), v); idx["arrays"][k] = list(v.shape)
        save_json(idx, os.path.join(fo, "index.json"))
    save_json(run_metadata(42, {"source": SRC, "group": GROUP, "targets": TARGETS, "validity_rule": "no no-data pixel in any modality within the 8x8 patch"}),
              os.path.join(out_dir, "metadata.json"))
    cols = ["complex", "site", "n_tiles", "frac_invalid", "n_in_valid", "n_off_valid"] + [f"wac_{k}" for k in ["median_in", "median_off", "delta", "cohen_d", "auc"]] + ["brightness_temperature_cohen_d", "sc-pol_cohen_d"]
    print(df[cols].round(3).to_string())


if __name__ == "__main__":
    main()
