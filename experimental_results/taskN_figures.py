"""Task N: figures requested by Reviewer 1, Comment 5 (CPU).

  probe_maps.png         LOCO base-probe P(in-swirl) before and after removing plagioclase / wac, for the training site with
                         the highest and the lowest per-site AUROC (sites with >= 256 positive tokens).  Per-site AUROC /
                         AUPRC of every site -> per_site_auc.csv.
  heldout_error_maps.png full-input wac reconstruction loss on the held-out complex of the three held-out models (paper model /
                         Rumfold-T, run A / Reiner Gamma, run B / Mare Ingenii), site with the most in-swirl patches, no-data
                         patches masked.
Strips are mosaicked on the 8-px patch grid (overlapping stride-64 tiles averaged), cropped to the swirl extent and rotated so
that north is to the left, as in deviation_maps.png.
Output: revision_results/figdata/N_figures/
"""
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from common import RESULTS_DIR, REVISION_DIR
from taskH_site_clarity import invalid_pixels

FD = os.path.join(RESULTS_DIR, "figdata"); OUT = os.path.join(FD, "N_figures"); os.makedirs(OUT, exist_ok=True)
NAMES = {"rainer-gamma": "Reiner Gamma", "swirl": "Descartes", "swirl-airy": "Airy", "swirl-goddard-c": "Goddard C",
         "swirl-moscoviense": "Moscoviense", "swirl-mare-ingenii": "Mare Ingenii", "swirl-gerasimovich": "Gerasimovich",
         "swirl-rumfold-t": "Rumfold-T"}
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif"})


def mosaic(tiles, arrays):
    """tiles: DataFrame with x0, y0 (site pixels) in array order; arrays: dict name -> [n,16,16]. Returns dict of 2-D mosaics."""
    r = (tiles.y0.values // 8); c = (tiles.x0.values // 8)
    H, W = r.max() + 16, c.max() + 16
    cnt = np.zeros((H, W)); out = {}
    for i in range(len(tiles)):
        cnt[r[i]:r[i] + 16, c[i]:c[i] + 16] += 1
    for k, a in arrays.items():
        acc = np.zeros((H, W))
        for i in range(len(tiles)):
            acc[r[i]:r[i] + 16, c[i]:c[i] + 16] += a[i]
        out[k] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return out, cnt > 0


def crop_rows(lab, margin=24, extra=None):
    """bounding box of the swirl mask (and of ``extra`` finite pixels, if given) plus a margin, in both directions."""
    m = np.nan_to_num(lab) > 0.5
    if extra is not None:
        m = m & np.isfinite(extra)
    r, c = np.where(m)
    if len(r) == 0:
        return (slice(None), slice(None))
    rs = slice(max(0, r.min() - margin), r.max() + margin + 1)
    h, w = r.max() - r.min() + 2 * margin, c.max() - c.min() + 2 * margin
    if w > 0 and h > 6 * w:                         # very elongated strip: keep a window around the densest swirl section
        prof = np.convolve(np.bincount(r, minlength=m.shape[0]), np.ones(6 * w), mode="same")
        mid = int(np.argmax(prof)); rs = slice(max(0, mid - 3 * w), mid + 3 * w)
    return (rs, slice(max(0, c.min() - margin), c.max() + margin + 1))


def show(ax, img, lab, cmap, vmin, vmax, title):
    rot = lambda a: np.rot90(a, 1)                  # north (row 0) -> left
    im = ax.imshow(rot(img), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
    ax.contour(rot(np.nan_to_num(lab)), levels=[0.5], colors="k", linewidths=0.6)
    ax.set_title(title, fontsize=7, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    return im


def probe_maps():
    src = os.path.join(FD, "probe_maps_source")
    tok = pd.read_csv(os.path.join(src, "token_metadata.csv.gz"), dtype={"site": str})
    pr = np.load(os.path.join(src, "loco_token_probabilities.npz"))
    rows = []
    for (ck, site), g in tok.groupby(["complex", "site"], sort=False):
        i = g.index.values; y = pr["label"][i].astype(bool)
        if y.sum() == 0 or (~y).sum() == 0:
            continue
        rows.append({"complex": ck, "site": site, "n_tokens": len(i), "n_pos": int(y.sum()), "prevalence": y.mean(),
                     **{f"auroc_{k}": roc_auc_score(y, pr[k][i]) for k in ["base", "loo_plagioclase", "loo_wac"]},
                     **{f"auprc_{k}": average_precision_score(y, pr[k][i]) for k in ["base", "loo_plagioclase", "loo_wac"]}})
    ps = pd.DataFrame(rows); ps.to_csv(os.path.join(OUT, "per_site_auc.csv"), index=False)
    cand = ps[ps.n_pos >= 256]
    picks = [("success", cand.loc[cand.auroc_base.idxmax()]), ("failure", cand.loc[cand.auroc_base.idxmin()])]
    fig, axes = plt.subplots(4, len(picks), figsize=(7.2, 5.6), constrained_layout=True, squeeze=False)
    for col, (tag, r) in enumerate(picks):
        g = tok[(tok.complex == r.complex) & (tok.site == r.site)]
        tiles = g.groupby("tile_idx", sort=False).first()[["x0", "y0"]].reset_index()
        n = len(tiles); i = g.index.values
        arrs = {k: pr[k][i].reshape(n, 16, 16) for k in ["label", "base", "loo_plagioclase", "loo_wac"]}
        M, cov = mosaic(tiles, arrs); sl = crop_rows(M["label"])
        show(axes[0, col], M["label"][sl], M["label"][sl], "Greys", 0, 1,
             f"({'ab'[col]}) {NAMES[r.complex]} {r.site}, highest site AUROC" if tag == "success" else
             f"({'ab'[col]}) {NAMES[r.complex]} {r.site}, lowest site AUROC")
        for j, (k, lab) in enumerate([("base", "all modalities"), ("loo_plagioclase", "plagioclase removed"), ("loo_wac", "wac removed")]):
            im = show(axes[j + 1, col], M[k][sl], M["label"][sl], "viridis", 0, 1,
                      f"{lab}, AUROC {r[f'auroc_{k}']:.2f}, AUPRC {r[f'auprc_{k}']:.3f} (prev. {r.prevalence:.3f})")
    fig.colorbar(im, ax=axes[1:, :], shrink=0.6, location="bottom", label="probe P(in-swirl)")
    fig.savefig(os.path.join(OUT, "probe_maps.png"), dpi=300); plt.close(fig)
    print(cand.sort_values("auroc_base")[["complex", "site", "n_pos", "prevalence", "auroc_base", "auprc_base", "auroc_loo_plagioclase", "auroc_loo_wac"]].to_string(index=False))
    print("picked:", [(t, r.complex, r.site) for t, r in picks])


def heldout_error_maps():
    blocks = [("rumfold-t_paper_ckpt", "paper model, Rumfold-T"), ("reiner-gamma_runA", "run A, Reiner Gamma"),
              ("mare-ingenii_runB", "run B, Mare Ingenii")]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.4), constrained_layout=True)
    for ax, (name, title) in zip(axes, blocks):
        d = os.path.join(FD, "H4_heldout_error_maps", name)
        meta = json.load(open(os.path.join(d, "index.json"))); tiles = pd.DataFrame(meta["tiles"])
        sw = np.load(os.path.join(d, "swirl_mask.npy")).astype(float); loss = np.load(os.path.join(d, "wac_full_loss.npy"))
        valid_all = np.zeros(sw.shape, bool)
        for s_, st in tiles.groupby("site"):
            raw = torch.load(os.path.join(REVISION_DIR, "raw_cache", f"{st.complex.iloc[0]}_{s_}.pt"), map_location="cpu", weights_only=False)
            bad = invalid_pixels(raw)
            for i, rr in st.iterrows():
                b = bad[rr.y0:rr.y0 + 128, rr.x0:rr.x0 + 128]
                valid_all[i] = (~b.reshape(16, 8, 16, 8).any(axis=(1, 3))) if b.shape == (128, 128) else False
        site = tiles.assign(n=(sw.astype(bool) & valid_all).reshape(len(sw), -1).sum(1)).groupby("site").n.sum().idxmax()
        sel = (tiles.site == site).values; t = tiles[sel].reset_index(drop=True); valid = valid_all[sel]
        M, cov = mosaic(t, {"loss": np.where(valid, loss[sel], np.nan), "lab": sw[sel], "valid": valid.astype(float)})
        img = np.where(M["valid"] >= 0.999, M["loss"], np.nan); sl = crop_rows(M["lab"], extra=img)
        ok = img[sl][np.isfinite(img[sl])]
        vmax = np.percentile(ok, 98) if ok.size else 1
        lab = np.nan_to_num(M["lab"][sl]) > 0.5; fin = np.isfinite(img[sl])
        im = show(ax, img[sl], M["lab"][sl], "magma", 0, vmax,
                  f"{title}, site {site}: mean in-swirl {np.nanmean(img[sl][lab & fin]):.2f}, off-swirl {np.nanmean(img[sl][~lab & fin]):.2f} nats")
        fig.colorbar(im, ax=ax, shrink=0.9, label="wac loss (nats)")
    fig.savefig(os.path.join(OUT, "heldout_error_maps.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    probe_maps(); heldout_error_maps(); print("figures ->", OUT)
