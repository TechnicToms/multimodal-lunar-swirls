"""Task Q: site figure for Reviewer 1, Comment 5 (replaces the N_figures draft).

For the site with the most in-swirl tokens in Reiner Gamma, Mare Ingenii (LOCO, held-out training complexes) and Rumfold-T (never
seen by the MAE), four maps on the 8-px token grid:
  1. WAC reflectance (block mean, 2-98 % stretch), swirl outline overlaid;
  2. MAE linear probe score (paper model, base embedding), as within-site percentile rank (the quantity AUROC measures);
  3. PCA + logistic regression on the 24 token statistics (Task J features), as within-site percentile rank;
  4. change of the MAE probe probability when the plagioclase slot is zero-filled (LOO), P(loo) - P(base).
LOCO sites: probes trained on the six other training complexes; Rumfold-T: probes trained on all seven training complexes.
Output: revision_results/figdata/Q_site_figure/{site_maps.png, site_auc.csv}
"""
import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from common import RESULTS_DIR, REVISION_DIR, fit_probe, l2n, PROBE_SEED

E = os.path.join(REVISION_DIR, "embeddings"); OUT = os.path.join(RESULTS_DIR, "figdata", "Q_site_figure"); os.makedirs(OUT, exist_ok=True)
NAMES = {"rainer-gamma": "Reiner Gamma", "swirl-mare-ingenii": "Mare Ingenii", "swirl-rumfold-t": "Rumfold-T"}
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif"})


def pca_lr():
    return make_pipeline(StandardScaler(), PCA(n_components=0.95, svd_solver="full", random_state=PROBE_SEED),
                         LogisticRegression(max_iter=1000, class_weight="balanced", random_state=PROBE_SEED))


def load_f32(path, idx):
    return np.asarray(np.load(path, mmap_mode="r")[idx], dtype=np.float32)


def main():
    tok = pd.read_csv(os.path.join(RESULTS_DIR, "exp1", "token_metadata.csv.gz"), dtype={"site": str})
    htok = pd.read_csv(os.path.join(RESULTS_DIR, "exp1", "heldout_token_metadata.csv.gz"), dtype={"site": str})
    y = np.load(os.path.join(E, "paper", "pool_y.npy")).astype(bool); yh = np.load(os.path.join(E, "paper", "heldout_y.npy")).astype(bool)
    Xc = np.load(os.path.join(E, "classical", "pool_X.npy"))[:, :24]; Xch = np.load(os.path.join(E, "classical", "heldout_X.npy"))[:, :24]
    pr = np.load(os.path.join(RESULTS_DIR, "figdata", "probe_maps_source", "loco_token_probabilities.npz"))
    blocks = []
    for ck in ["rainer-gamma", "swirl-mare-ingenii"]:
        site = tok[tok.complex == ck].groupby("site").label.sum().idxmax()
        idx = np.where((tok.complex == ck) & (tok.site == site))[0]
        tr = np.where(tok.complex != ck)[0]
        m = pca_lr().fit(Xc[tr], y[tr]); s_pca = m.decision_function(Xc[idx])
        blocks.append(dict(ck=ck, site=site, meta=tok.iloc[idx].reset_index(drop=True), y=y[idx], s_mae=pr["base"][idx],
                           p_base=pr["base"][idx], p_loo=pr["loo_plagioclase"][idx], s_pca=s_pca))
    ck = "swirl-rumfold-t"; site = htok.groupby("site").label.sum().idxmax(); idx = np.where(htok.site == site)[0]
    clf = fit_probe(np.asarray(np.load(os.path.join(E, "paper", "pool_base_X.npy"), mmap_mode="r"), dtype=np.float32), y)
    Xb = l2n(load_f32(os.path.join(E, "paper", "heldout_base_X.npy"), idx)); Xl = l2n(load_f32(os.path.join(E, "paper", "heldout_loo_plagioclase_X.npy"), idx))
    m = pca_lr().fit(Xc, y)
    blocks.append(dict(ck=ck, site=site, meta=htok.iloc[idx].reset_index(drop=True), y=yh[idx], s_mae=clf.decision_function(Xb),
                       p_base=clf.predict_proba(Xb)[:, 1], p_loo=clf.predict_proba(Xl)[:, 1], s_pca=m.decision_function(Xch[idx])))
    rows = []
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 4.6), constrained_layout=True)
    for j, b in enumerate(blocks):
        meta = b["meta"]; r = (meta.y0 // 8 + meta.token_row).values; c = (meta.x0 // 8 + meta.token_col).values
        H, W = r.max() + 1, c.max() + 1
        def grid(v):
            acc = np.zeros((H, W)); n = np.zeros((H, W)); np.add.at(acc, (r, c), v); np.add.at(n, (r, c), 1)
            return np.where(n > 0, acc / np.maximum(n, 1), np.nan)
        lab = grid(b["y"].astype(float))
        raw = torch.load(os.path.join(REVISION_DIR, "raw_cache", f"{b['ck']}_{b['site']}.pt"), map_location="cpu", weights_only=False)
        w = raw["wac"].numpy().astype(float); w[w == 0] = np.nan
        h8, w8 = min(H, w.shape[0] // 8), min(W, w.shape[1] // 8)
        wac = np.full((H, W), np.nan); wac[:h8, :w8] = np.nanmean(w[:h8 * 8, :w8 * 8].reshape(h8, 8, w8, 8), axis=(1, 3))
        wac[np.isnan(lab)] = np.nan
        a_mae, a_pca = roc_auc_score(b["y"], b["s_mae"]), roc_auc_score(b["y"], b["s_pca"])
        a_loo = roc_auc_score(b["y"], b["p_loo"]); shift = float(np.mean(b["p_loo"] - b["p_base"]))
        rows.append({"complex": b["ck"], "site": b["site"], "n_tokens": len(b["y"]), "n_pos": int(b["y"].sum()), "auroc_mae": a_mae,
                     "auroc_pca_lr": a_pca, "auroc_mae_loo_plagioclase": a_loo, "mean_prob_shift_loo_plagioclase": shift})
        rr, cc = np.where(lab > 0.5); m0 = 24
        if len(rr):
            rs = slice(max(0, rr.min() - m0), rr.max() + m0 + 1)
            L = max(4 * W, 200)                                   # window of at least 200 tokens centred on the swirl section
            if (rs.stop - rs.start) > L:
                prof = np.convolve(np.bincount(rr, minlength=H), np.ones(L), mode="same"); mid = int(np.argmax(prof))
                rs = slice(max(0, mid - L // 2), mid + L // 2)
            elif (rs.stop - rs.start) < L:
                mid = (rs.start + rs.stop) // 2; rs = slice(max(0, mid - L // 2), mid + L // 2)
        else:
            rs = slice(None)
        rot = lambda a: np.rot90(a[rs], 1)
        pct = lambda s: grid(rankdata(s) / len(s))
        lo, hi = np.nanpercentile(wac, [2, 98])
        panels = [(wac, "gray", lo, hi, f"({'abc'[j]}) {NAMES[b['ck']]} {b['site']}{', never seen' if b['ck'] == 'swirl-rumfold-t' else ''}, WAC"),
                  (pct(b["s_mae"]), "viridis", 0, 1, f"MAE probe, AUROC {a_mae:.2f}"),
                  (pct(b["s_pca"]), "viridis", 0, 1, f"PCA + logistic regression, AUROC {a_pca:.2f}"),
                  (grid(b["p_loo"] - b["p_base"]), "RdBu_r", -0.3, 0.3, f"plagioclase zero-filled, mean $\\Delta p$ {shift:+.2f}, AUROC {a_loo:.2f}")]
        for i, (img, cmap, vmin, vmax, title) in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(rot(img), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
            ax.contour(rot(np.nan_to_num(lab)), levels=[0.5], colors="k" if i else "#ff4d4d", linewidths=0.6)
            ax.set_title(title, fontsize=5.8, loc="left", pad=2); ax.set_xticks([]); ax.set_yticks([])
            if j == 2 and i in (1, 3):
                fig.colorbar(im, ax=axes[i, :], shrink=0.8, pad=0.01,
                             label="score percentile" if i == 1 else "$\\Delta p$")
    fig.savefig(os.path.join(OUT, "site_maps.png"), dpi=300); plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "site_auc.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print("grid sizes", [(b["ck"], int((b["meta"].y0 // 8 + b["meta"].token_row).max()) + 1, int((b["meta"].x0 // 8 + b["meta"].token_col).max()) + 1) for b in blocks])


if __name__ == "__main__":
    main()
