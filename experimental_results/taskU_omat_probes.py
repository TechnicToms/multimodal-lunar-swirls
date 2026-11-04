"""Task U: maturity versus composition as the carrier of the swirl signal (Clementine OMAT from Task T).

Token statistics as in Task J (mean and std per 8x8 token of the standardized inputs) plus the OMAT mean and std of the
same token.  Class-balanced logistic regression (StandardScaler, no PCA, so that two-feature sets are treated like the
others) under LOCO (seven training complexes) and on never-seen Rumfold-T, scored by AUROC and AUPRC.
Feature sets: omat; wac; comp (titan, iron, aluminum, calcium, pyroxene, ibd1, plagioclase); comp+omat; comp|omat
(composition with its linear dependence on OMAT removed, fitted on the training complexes of the fold); wac|omat;
stats (22) and stats+omat.  Also token-level Spearman correlations of OMAT with the compositional products and WAC,
inside and outside swirls, per complex, and the Reiner Gamma figure (WAC, plagioclase, pyroxene, ibd1, OMAT and scatters).
Output: revision_results/taskU/{per_fold.csv, summary.csv, correlations.csv}, figdata/U_omat/omat_maps.png
"""
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold
from common import RESULTS_DIR, REVISION_DIR, IMAGE_MODALITIES, bootstrap_ci, PROBE_SEED
from taskS_figures import crop_rows

E = os.path.join(REVISION_DIR, "embeddings", "classical"); SITES = "/media/hdds/tsa/data/clementine/sites"
OUT = os.path.join(RESULTS_DIR, "taskU"); FIG = os.path.join(RESULTS_DIR, "figdata", "U_omat")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
M = IMAGE_MODALITIES; IDX = {m: i for i, m in enumerate(M)}
COMP = ["titan", "iron", "aluminum", "calcium", "pyroxene", "ibd1", "plagioclase"]
col = lambda mods: [IDX[m] for m in mods] + [11 + IDX[m] for m in mods]            # mean columns then std columns
SETS = {"omat": None, "wac": col(["wac"]), "comp": col(COMP), "comp+omat": col(COMP), "comp|omat": col(COMP), "comp|omat_site": col(COMP),
        "omat|comp": col(COMP), "omat|comp_site": col(COMP), "wac|omat": col(["wac"]), "omat+wac": col(["wac"]), "stats": list(range(22)),
        "stats+omat": list(range(22))}
SITE_ID = None   # set in main: per-token site key, used by the within-site residual sets
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif"})


def block_stats(a, k=8):
    H, W = a.shape[0] // k, a.shape[1] // k
    b = a[:H * k, :W * k].reshape(H, k, W, k).transpose(0, 2, 1, 3).reshape(H, W, k * k)
    n = np.isfinite(b).sum(-1); ok = n >= k * k // 2
    mean = np.where(ok, np.nanmean(np.where(np.isfinite(b), b, np.nan), -1), np.nan)
    std = np.where(ok, np.nanstd(np.where(np.isfinite(b), b, np.nan), -1), np.nan)
    return mean, std


def omat_tokens(meta):
    """OMAT mean and std per token of ``meta`` (x0, y0, token_row, token_col on the site raster)."""
    out = np.full((len(meta), 2), np.nan, dtype=np.float32)
    for (ck, site), g in meta.groupby(["complex", "site"]):
        p = os.path.join(SITES, f"{ck}_{site}.npy")
        if not os.path.exists(p):
            continue
        mean, std = block_stats(np.load(p))
        r = (g.y0 // 8 + g.token_row).values; c = (g.x0 // 8 + g.token_col).values
        ok = (r < mean.shape[0]) & (c < mean.shape[1])
        out[g.index[ok], 0] = mean[r[ok], c[ok]]; out[g.index[ok], 1] = std[r[ok], c[ok]]
    return out


def residual_within_site(A, B, sites):
    """A minus its site-wise linear prediction from B (label-free, so it may be fitted on test sites as well)."""
    out = np.empty_like(A, dtype=np.float64)
    for sid in np.unique(sites):
        m = sites == sid
        out[m] = A[m] - LinearRegression().fit(B[m], A[m]).predict(B[m])
    return out


def features(name, X, O, Xtr=None, Otr=None, sites=None):
    """feature matrix of set ``name``; residual sets need the training-fold arrays to fit the regression on OMAT."""
    if name == "omat":
        return O
    base = X[:, SETS[name]]
    if name.endswith("+omat") or name == "omat+wac":
        return np.hstack([base, O])
    if name.endswith("|omat"):
        reg = LinearRegression().fit(Otr, Xtr[:, SETS[name]])
        return base - reg.predict(O)
    if name == "comp|omat_site":
        return residual_within_site(base, O, sites)
    if name == "omat|comp":
        reg = LinearRegression().fit(Xtr[:, SETS[name]], Otr)
        return O - reg.predict(base)
    if name == "omat|comp_site":
        return residual_within_site(O, base, sites)
    return base


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=PROBE_SEED))


def run_fold(name, Xtr, Otr, ytr, Xte, Ote, yte, str_=None, ste=None):
    Ftr = features(name, Xtr, Otr, Xtr, Otr, str_); Fte = features(name, Xte, Ote, Xtr, Otr, ste)
    s = probe().fit(Ftr, ytr).decision_function(Fte)
    per_site = {}
    if ste is not None:
        for sid in np.unique(ste):
            m = ste == sid
            if yte[m].sum() >= 20 and (~yte[m]).sum() >= 20:
                per_site[sid] = roc_auc_score(yte[m], s[m])
    return dict(auroc=roc_auc_score(yte, s), auprc=average_precision_score(yte, s), pos_ratio=float(yte.mean()), n_test=int(len(yte))), per_site


def main(figure_only=False):
    tok = pd.read_csv(os.path.join(RESULTS_DIR, "exp1", "token_metadata.csv.gz"), dtype={"site": str})
    htok = pd.read_csv(os.path.join(RESULTS_DIR, "exp1", "heldout_token_metadata.csv.gz"), dtype={"site": str}); htok["complex"] = "swirl-rumfold-t"
    X = np.load(os.path.join(E, "pool_X.npy"))[:, :22]; y = np.load(os.path.join(E, "pool_y.npy")).astype(bool)
    Xh = np.load(os.path.join(E, "heldout_X.npy"))[:, :22]; yh = np.load(os.path.join(E, "heldout_y.npy")).astype(bool)
    O = omat_tokens(tok); Oh = omat_tokens(htok)
    ok = np.isfinite(O).all(1); okh = np.isfinite(Oh).all(1)
    print(f"tokens with OMAT: pool {ok.mean():.3f}, heldout {okh.mean():.3f}", flush=True)
    X, y, O, tok = X[ok], y[ok], O[ok], tok[ok].reset_index(drop=True); Xh, yh, Oh, htok = Xh[okh], yh[okh], Oh[okh], htok[okh].reset_index(drop=True)

    if figure_only:
        return make_figure(tok, X, O, y)
    # correlations of OMAT with the products, inside and outside swirls, per complex (token means)
    rows = []
    for ck, g in pd.concat([tok.assign(_i=np.arange(len(tok)), _h=0), htok.assign(_i=np.arange(len(htok)), _h=1)]).groupby("complex"):
        Xg = np.vstack([X[g[g._h == 0]._i], Xh[g[g._h == 1]._i]]); Og = np.concatenate([O[g[g._h == 0]._i, 0], Oh[g[g._h == 1]._i, 0]])
        yg = np.concatenate([y[g[g._h == 0]._i], yh[g[g._h == 1]._i]])
        for m in COMP + ["wac"]:
            for lab, sel in [("in", yg), ("off", ~yg), ("all", np.ones_like(yg))]:
                if sel.sum() > 30:
                    rows.append(dict(complex=ck, modality=m, subset=lab, n=int(sel.sum()), spearman=spearmanr(Og[sel], Xg[sel, IDX[m]]).correlation))
        rows.append(dict(complex=ck, modality="omat", subset="in_minus_off_median", n=int(len(yg)),
                         spearman=float(np.median(Og[yg]) - np.median(Og[~yg]))))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "correlations.csv"), index=False)

    # probes
    cks = sorted(tok.complex.unique()); res = []; site_rows = []
    sid = (tok.complex + "_" + tok.site).values; sidh = (htok.complex + "_" + htok.site).values
    strat = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=PROBE_SEED).split(np.zeros((len(y), 1)), y))   # first repeat of the paper's 5x10
    for name in SETS:
        for k, (tr, te) in enumerate(strat):
            r, _ = run_fold(name, X[tr], O[tr], y[tr], X[te], O[te], y[te], sid[tr], sid[te]); res.append(dict(features=name, scheme="stratified", held_out=f"fold{k}", **r))
        for held in cks:
            te = (tok.complex == held).values; tr = ~te
            r, ps = run_fold(name, X[tr], O[tr], y[tr], X[te], O[te], y[te], sid[tr], sid[te]); res.append(dict(features=name, scheme="loco", held_out=held, **r))
            site_rows += [dict(features=name, scheme="loco", site=k, auroc=v) for k, v in ps.items()]
        r, ps = run_fold(name, X, O, y, Xh, Oh, yh, sid, sidh); res.append(dict(features=name, scheme="heldout", held_out="swirl-rumfold-t", **r))
        site_rows += [dict(features=name, scheme="heldout", site=k, auroc=v) for k, v in ps.items()]
        print(name, "done", flush=True)
    df = pd.DataFrame(res); df.to_csv(os.path.join(OUT, "per_fold.csv"), index=False)
    ps = pd.DataFrame(site_rows); ps.to_csv(os.path.join(OUT, "per_site.csv"), index=False)
    print(ps.pivot(index="site", columns="features", values="auroc")[["omat", "comp", "comp|omat", "comp|omat_site", "omat|comp_site"]].round(2).to_string())
    summ = []
    for name in SETS:
        g = df[(df.features == name) & (df.scheme == "loco")]
        m, lo, hi = bootstrap_ci(g.auroc.values); mp, lop, hip = bootstrap_ci(g.auprc.values)
        h = df[(df.features == name) & (df.scheme == "heldout")].iloc[0]; st = df[(df.features == name) & (df.scheme == "stratified")]
        summ.append(dict(features=name, n_features=features(name, X[:60], O[:60], X[:60], O[:60], sid[:60]).shape[1], strat_auroc=st.auroc.mean(), strat_auprc=st.auprc.mean(),
                         loco_auroc=m, loco_auroc_lo=lo, loco_auroc_hi=hi,
                         loco_auprc=mp, loco_auroc_min=g.auroc.min(), loco_auroc_max=g.auroc.max(), heldout_auroc=h.auroc, heldout_auprc=h.auprc))
    summ = pd.DataFrame(summ); summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(summ.round(3).to_string(index=False))
    print(df[df.scheme == "loco"].pivot(index="features", columns="held_out", values="auroc").round(2).to_string())

    make_figure(tok, X, O, y)


def make_figure(tok, X, O, y):
    """Reiner Gamma 03029: WAC, plagioclase, pyroxene, ibd1 and OMAT maps with the swirl outline, plus token scatters."""
    ck, site = "rainer-gamma", "03029"
    raw = torch.load(os.path.join(REVISION_DIR, "raw_cache", f"{ck}_{site}.pt"), map_location="cpu", weights_only=False)
    om = np.load(os.path.join(SITES, f"{ck}_{site}.npy")); swirl = raw["swirl-mask"].numpy()
    maps = {"WAC reflectance": raw["wac"].numpy().astype(float), "plagioclase": raw["plagioclase"].numpy(), "pyroxene": raw["pyroxene"].numpy(),
            "ibd1": raw["ibd1"].numpy(), "Clementine OMAT": om}
    maps["WAC reflectance"][maps["WAC reflectance"] == 0] = np.nan
    sm8, _ = block_stats(swirl.astype(float)); rs = crop_rows(sm8 > 0.5, sm8.shape[1])
    rpx = slice(rs.start * 8 if rs.start else None, rs.stop * 8 if rs.stop else None)
    fig = plt.figure(figsize=(7.2, 4.4)); outer = fig.add_gridspec(1, 2, width_ratios=[2.4, 2.0], wspace=0.12)
    gl = outer[0].subgridspec(5, 1, hspace=0.45); gr = outer[1].subgridspec(3, 2, hspace=0.75, wspace=0.5)
    for i, (name, a) in enumerate(maps.items()):
        ax = fig.add_subplot(gl[i, 0]); v = a[rpx]; lo, hi = np.nanpercentile(v, [2, 98])
        cm = plt.get_cmap("gray" if i == 0 else "viridis").copy(); cm.set_bad("#d0d0d0")
        ax.imshow(np.rot90(v, 1), cmap=cm, vmin=lo, vmax=hi, interpolation="nearest", aspect="equal")
        ax.contour(np.rot90(swirl[rpx].astype(float), 1), levels=[0.5], colors="#ff4d4d" if i == 0 else "k", linewidths=0.5)
        ax.set_title(f"({'abcde'[i]}) {name}", fontsize=6.5, loc="left", pad=2); ax.set_xticks([]); ax.set_yticks([])
    # scatters on token means of this site
    g = tok[(tok.complex == ck) & (tok.site == site)]; Xg, Og, yg = X[g.index], O[g.index, 0], y[g.index]
    pairs = [("Clementine OMAT", Og, "plagioclase", Xg[:, IDX["plagioclase"]]), ("Clementine OMAT", Og, "pyroxene", Xg[:, IDX["pyroxene"]]),
             ("Clementine OMAT", Og, "WAC", Xg[:, IDX["wac"]]), ("WAC", Xg[:, IDX["wac"]], "plagioclase", Xg[:, IDX["plagioclase"]]),
             ("WAC", Xg[:, IDX["wac"]], "pyroxene", Xg[:, IDX["pyroxene"]]), ("WAC", Xg[:, IDX["wac"]], "ibd1", Xg[:, IDX["ibd1"]])]
    for k, (xn, xv, yn, yv) in enumerate(pairs):
        ax = fig.add_subplot(gr[k % 3, k // 3])
        for lab, sel, c in [("off-swirl", ~yg, "#9ecae1"), ("in-swirl", yg, "#d62728")]:
            ax.scatter(xv[sel], yv[sel], s=1.5, c=c, alpha=0.4, linewidths=0, label=lab, rasterized=True)
        r_in, r_off = spearmanr(xv[yg], yv[yg]).correlation, spearmanr(xv[~yg], yv[~yg]).correlation
        ax.set_xlabel(xn, fontsize=6, labelpad=1); ax.set_ylabel(yn, fontsize=6, labelpad=1)
        ax.tick_params(labelsize=5, pad=1); ax.set_title(f"({'fghijk'[k]}) $\\rho$ in {r_in:+.2f}, off {r_off:+.2f}", fontsize=6, loc="left", pad=2)
        if k == 0:
            ax.legend(fontsize=5, frameon=False, markerscale=4, handletextpad=0.2)
    fig.savefig(os.path.join(FIG, "omat_maps.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    json.dump(dict(site=f"{ck}_{site}", crop_rows=[rs.start, rs.stop], n_tokens=int(len(g))), open(os.path.join(FIG, "figure.json"), "w"))


if __name__ == "__main__":
    main(figure_only="--figure_only" in sys.argv)
