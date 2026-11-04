"""Task S: revised Figure 5 (site maps) and Figure 9 (deviation maps), replaces taskQ's figure and the earlier deviation figure.

Figure 5: for the site with the most in-swirl tokens among the sites with at most half of their patches invalid in Reiner Gamma, Mare Ingenii (both held out under LOCO) and Rumfold-T
(never seen), four maps on the 8-px patch grid of the site:
  1. WAC reflectance (block mean, 2-98 % stretch) with the swirl outline;
  2. MAE linear probe score (paper model, base embedding) as within-site percentile rank;
  3. PCA + logistic regression on the 24 token statistics as within-site percentile rank;
  4. wac deviation with the compositional group withheld (paper model, standardized inputs), fixed colour range for all sites.
Figure 9: wac deviation for the four sites with the clearest separation (as before), cropped to the swirl section, invalid patches grey.
Delta and Cohen's d are always computed over all valid patches of the site, never over the crop.
Output: revision_results/figdata/S_figures/{site_maps.png, deviation_maps.png, stats.csv}
"""
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import RESULTS_DIR, REVISION_DIR, fit_probe, l2n
from taskQ_site_figure import pca_lr, load_f32
from taskH_site_clarity import invalid_pixels, mosaic, SRC, GROUP

E = os.path.join(REVISION_DIR, "embeddings"); OUT = os.path.join(RESULTS_DIR, "figdata", "S_figures"); os.makedirs(OUT, exist_ok=True)
NAMES = {"rainer-gamma": "Reiner Gamma", "swirl-mare-ingenii": "Mare Ingenii", "swirl-rumfold-t": "Rumfold-T",
         "swirl-goddard-c": "Goddard C", "swirl-gerasimovich": "Gerasimovich"}
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif"})
DEV_RANGE = 5.0
GREY = "#d0d0d0"


def site_deviation(tiles, dev, pm, ck, site):
    raw = torch.load(os.path.join(REVISION_DIR, "raw_cache", f"{ck}_{site}.pt"), map_location="cpu", weights_only=False)
    bad = invalid_pixels(raw); H, W = bad.shape; ph, pw = H // 8, W // 8
    st = tiles[(tiles.complex == ck) & (tiles.site == site)]
    mos, cnt = mosaic(st, {"swirl": pm, "dev": dev}, H, W)
    badp = bad[:ph * 8, :pw * 8].reshape(ph, 8, pw, 8).mean(axis=(1, 3))
    valid = (cnt[:ph, :pw] > 0) & (badp == 0)
    swirl = mos["swirl"][:ph, :pw] > 0.5
    d = mos["dev"][:ph, :pw]
    a, b = d[swirl & valid], d[~swirl & valid]
    sp = np.sqrt((a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1)) / (len(a) + len(b) - 2))
    w = raw["wac"].numpy().astype(float); w[w == 0] = np.nan
    wac = np.nanmean(w[:ph * 8, :pw * 8].reshape(ph, 8, pw, 8), axis=(1, 3))
    return dict(dev=np.where(valid, d, np.nan), valid=valid, swirl=swirl, covered=cnt[:ph, :pw] > 0, wac=wac,
                stats=dict(n_in=len(a), n_off=len(b), mean_in=a.mean(), mean_off=b.mean(), delta=a.mean() - b.mean(), d=(a.mean() - b.mean()) / sp,
                           auc_in_lower=1 - roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])))


def crop_rows(swirl, W, margin=24, min_len=None):
    """row window around the swirl section: at least min_len (default 4*W, >= 200) rows, centred on the densest swirl section."""
    L = min_len or max(4 * W, 200)
    rr = np.where(swirl.any(axis=1))[0]
    if not len(rr):
        return slice(None)
    lo, hi = max(0, rr.min() - margin), rr.max() + margin + 1
    if hi - lo > L:
        prof = np.convolve(swirl.sum(axis=1), np.ones(L), mode="same"); mid = int(np.argmax(prof))
        return slice(max(0, mid - L // 2), mid + L // 2)
    mid = (lo + hi) // 2
    return slice(max(0, mid - L // 2), mid + L // 2)


def show(ax, img, cmap, vmin, vmax, swirl, rs, outline="k", bad=GREY):
    cm = plt.get_cmap(cmap).copy(); cm.set_bad(bad)
    im = ax.imshow(np.rot90(img[rs], 1), cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
    ax.contour(np.rot90(swirl[rs].astype(float), 1), levels=[0.5], colors=outline, linewidths=0.6)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def main():
    tiles = pd.DataFrame(json.load(open(os.path.join(SRC, "grid.json")))["tiles"]); tiles["pos"] = np.arange(len(tiles))
    tiles["site"] = tiles.site.astype(str)
    pm = np.load(os.path.join(SRC, "patch_swirl_mask.npy")).astype(float)
    dev = np.load(os.path.join(SRC, f"wac_{GROUP}_loo_deviation.npy"))
    clar = pd.read_csv(os.path.join(RESULTS_DIR, "figdata", "H1_site_clarity.csv"), dtype={"site": str})

    # ---------------- Figure 5 ----------------
    tok = pd.read_csv(os.path.join(RESULTS_DIR, "exp1", "token_metadata.csv.gz"), dtype={"site": str})
    htok = pd.read_csv(os.path.join(RESULTS_DIR, "exp1", "heldout_token_metadata.csv.gz"), dtype={"site": str})
    y = np.load(os.path.join(E, "paper", "pool_y.npy")).astype(bool); yh = np.load(os.path.join(E, "paper", "heldout_y.npy")).astype(bool)
    Xc = np.load(os.path.join(E, "classical", "pool_X.npy"))[:, :24]; Xch = np.load(os.path.join(E, "classical", "heldout_X.npy"))[:, :24]
    pr = np.load(os.path.join(RESULTS_DIR, "figdata", "probe_maps_source", "loco_token_probabilities.npz"))
    npos = pd.concat([tok.groupby(["complex", "site"]).label.sum(), htok.assign(complex="swirl-rumfold-t").groupby(["complex", "site"]).label.sum()])
    cand = clar.merge(npos.rename("pos_tokens").reset_index(), on=["complex", "site"])
    cand = cand[cand.frac_invalid <= 0.5]
    pick = {ck: cand[cand.complex == ck].sort_values("pos_tokens", ascending=False).site.iloc[0]
            for ck in ["rainer-gamma", "swirl-mare-ingenii", "swirl-rumfold-t"]}
    print("figure 5 sites", pick)
    blocks = []
    for ck in ["rainer-gamma", "swirl-mare-ingenii"]:
        site = pick[ck]; idx = np.where((tok.complex == ck) & (tok.site == site))[0]; tr = np.where(tok.complex != ck)[0]
        m = pca_lr().fit(Xc[tr], y[tr])
        blocks.append(dict(ck=ck, site=site, meta=tok.iloc[idx].reset_index(drop=True), y=y[idx], s_mae=pr["base"][idx], s_pca=m.decision_function(Xc[idx])))
    ck = "swirl-rumfold-t"; site = pick[ck]; idx = np.where(htok.site == site)[0]
    clf = fit_probe(np.asarray(np.load(os.path.join(E, "paper", "pool_base_X.npy"), mmap_mode="r"), dtype=np.float32), y)
    Xb = l2n(load_f32(os.path.join(E, "paper", "heldout_base_X.npy"), idx))
    m = pca_lr().fit(Xc, y)
    blocks.append(dict(ck=ck, site=site, meta=htok.iloc[idx].reset_index(drop=True), y=yh[idx], s_mae=clf.decision_function(Xb), s_pca=m.decision_function(Xch[idx])))

    rows = []
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 3.7), constrained_layout=True)
    for j, b in enumerate(blocks):
        sd = site_deviation(tiles, dev, pm, b["ck"], b["site"]); ph, pw = sd["swirl"].shape
        meta = b["meta"]; r = (meta.y0 // 8 + meta.token_row).values; c = (meta.x0 // 8 + meta.token_col).values
        keep = (r < ph) & (c < pw)
        def grid(v):
            acc = np.zeros((ph, pw)); n = np.zeros((ph, pw)); np.add.at(acc, (r[keep], c[keep]), v[keep]); np.add.at(n, (r[keep], c[keep]), 1)
            return np.where(n > 0, acc / np.maximum(n, 1), np.nan)
        lab = grid(b["y"].astype(float))
        agree = np.nanmean((lab > 0.5) == sd["swirl"]) if np.isfinite(lab).any() else np.nan
        pct = lambda s: grid(rankdata(s) / len(s))
        a_mae, a_pca = roc_auc_score(b["y"], b["s_mae"]), roc_auc_score(b["y"], b["s_pca"]); st = sd["stats"]
        rows.append({"figure": 5, "complex": b["ck"], "site": b["site"], "n_tokens": len(b["y"]), "auroc_mae": a_mae, "auroc_pca_lr": a_pca,
                     "label_grid_agreement": agree, **{f"dev_{k}": v for k, v in st.items()}})
        rs = crop_rows(sd["swirl"], pw)
        wac = sd["wac"].copy(); wac[~sd["covered"]] = np.nan; lo, hi = np.nanpercentile(wac, [2, 98])
        never = ", never seen" if b["ck"] == "swirl-rumfold-t" else ""
        panels = [(wac, "gray", lo, hi, "#ff4d4d", f"({'abc'[j]}) {NAMES[b['ck']]} {b['site']}{never}, WAC"),
                  (pct(b["s_mae"]), "viridis", 0, 1, "k", f"MAE probe, AUROC {a_mae:.2f}"),
                  (pct(b["s_pca"]), "viridis", 0, 1, "k", f"PCA + logistic regression, AUROC {a_pca:.2f}"),
                  (sd["dev"], "RdBu_r", -DEV_RANGE, DEV_RANGE, "k", f"wac deviation, $\\Delta$ {st['delta']:+.2f} nats, d {st['d']:+.1f}")]
        for i, (img, cmap, vmin, vmax, oc, title) in enumerate(panels):
            ax = axes[i, j]
            im = show(ax, img, cmap, vmin, vmax, sd["swirl"], rs, outline=oc, bad="white" if i < 3 else GREY)
            ax.set_title(title, fontsize=5.8, loc="left", pad=2)
            if j == 2 and i == 1:
                fig.colorbar(im, ax=axes[1:3, :], shrink=0.6, pad=0.01, label="score percentile")
            if j == 2 and i == 3:
                fig.colorbar(im, ax=axes[3, :], shrink=0.8, pad=0.01, label="deviation (nats)")
    fig.savefig(os.path.join(OUT, "site_maps.png"), dpi=300); plt.close(fig)

    # ---------------- Figure 9 ----------------
    sites9 = [("rainer-gamma", "03029"), ("rainer-gamma", "03028"), ("swirl-goddard-c", "06538"), ("swirl-gerasimovich", "02743")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 2.9), constrained_layout=True)
    sds = [site_deviation(tiles, dev, pm, ck, site) for ck, site in sites9]
    vrow = [max(np.nanpercentile(np.abs(sds[i]["dev"]), 98) for i in (2 * r, 2 * r + 1)) for r in (0, 1)]   # one range per row
    for k, (ck, site) in enumerate(sites9):
        sd = sds[k]; st = sd["stats"]; pw = sd["swirl"].shape[1]
        v = vrow[k // 2]
        rs = crop_rows(sd["swirl"], pw, margin=16, min_len=max(3 * pw, 120))
        ax = axes.flat[k]
        im = show(ax, sd["dev"], "RdBu_r", -v, v, sd["swirl"], rs)
        ax.set_title(f"({'abcd'[k]}) {NAMES[ck]}, site {site}", fontsize=6.5, loc="left", pad=2)
        ax.text(0.01, 0.03, f"in-swirl {st['mean_in']:+.2f}   off-swirl {st['mean_off']:+.2f}   $\\Delta$ {st['delta']:+.2f}   d = {st['d']:+.2f}  (nats)",
                transform=ax.transAxes, fontsize=5.5, va="bottom", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        if k % 2:
            fig.colorbar(im, ax=axes[k // 2, :], shrink=0.9, pad=0.01, label="deviation (nats)")
        rows.append({"figure": 9, "complex": ck, "site": site, "crop_rows": f"{rs.start}:{rs.stop}", **{f"dev_{k2}": v2 for k2, v2 in st.items()}})
    fig.savefig(os.path.join(OUT, "deviation_maps.png"), dpi=300); plt.close(fig)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "stats.csv"), index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
