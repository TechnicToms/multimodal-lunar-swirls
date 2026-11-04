"""Task K: coupling contrasts with cluster-aware uncertainty (CPU).

The patch-level bootstrap of Task D treats the overlapping stride-64 patches as independent and gives CI half-widths of
0.003-0.03 nats.  Patches of one site share geology, illumination and acquisition, so the resampling unit must be the
site (and the complex for pooled statements).  For every model x target x group x variant (metric = deviation):

  * pooled Delta (patch-pooled, identical to Task D) with a two-stage cluster bootstrap: resample complexes with
    replacement, then sites with replacement within each drawn complex, pool all patches of the drawn sites;
  * per complex: Delta with a site bootstrap inside the complex (n_sites reported; 1-2 sites give no usable CI);
  * random-effects meta-analysis over complexes (DerSimonian-Laird) on the per-complex Deltas and their site-bootstrap
    variances: pooled estimate, 95 % CI, tau^2, I^2, and the number of complexes with a CI-backed sign equal to the
    pooled one.
Everything is computed twice: over all patches (as Task D) and over valid patches only (no no-data pixel in any
modality within the 8x8 patch, rule of taskH_site_clarity.invalid_pixels).
Outputs: revision_results/expK/{cluster_coupling.csv, per_complex_cluster.csv, metadata.json}
"""
import os, sys, json, glob
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from common import RESULTS_DIR, REVISION_DIR, COMPLEXES, run_metadata, save_json
from taskH_site_clarity import invalid_pixels

SOURCES = {"paper_full_mae": "exp3/paper_full_mae_allcomplexes", "runA_scratch": "exp2/runA_heldout_rainer-gamma",
           "runB_scratch": "exp2/runB_heldout_mare-ingenii", "full_mae_scratch": "exp3/full_mae_scratch"}
RAW = os.path.join(REVISION_DIR, "raw_cache")
N_BOOT, SEED = 2000, 42


def tile_validity(tiles):
    """[n_tiles, 16, 16] bool, True where the patch has no no-data pixel in any modality."""
    out = np.zeros((len(tiles), 16, 16), dtype=bool)
    for (ck, site), st in tiles.groupby(["complex", "site"]):
        raw = torch.load(os.path.join(RAW, f"{ck}_{site}.pt"), map_location="cpu", weights_only=False)
        bad = invalid_pixels(raw)
        for i, t in st.iterrows():
            b = bad[t.y0:t.y0 + 128, t.x0:t.x0 + 128]
            if b.shape != (128, 128):                       # tile at the raster edge: pad as invalid
                bb = np.ones((128, 128), bool); bb[:b.shape[0], :b.shape[1]] = b; b = bb
            out[i] = ~b.reshape(16, 8, 16, 8).any(axis=(1, 3))
    return out


def site_sums(arr, pm, valid, tiles):
    """per-site (complex, site, sum_in, n_in, sum_off, n_off)."""
    rows = []
    for (ck, site), st in tiles.groupby(["complex", "site"], sort=False):
        idx = st.index.values
        a, m, v = arr[idx].reshape(-1), pm[idx].reshape(-1), valid[idx].reshape(-1)
        a_in, a_off = a[m & v], a[~m & v]
        rows.append((ck, site, a_in.sum(), len(a_in), a_off.sum(), len(a_off)))
    return pd.DataFrame(rows, columns=["complex", "site", "s_in", "n_in", "s_off", "n_off"])


def delta_of(S):
    n_in, n_off = S[:, 1].sum(), S[:, 3].sum()
    if n_in == 0 or n_off == 0:
        return np.nan
    return S[:, 0].sum() / n_in - S[:, 2].sum() / n_off


def cluster_boot(ss, rng, two_stage=True):
    """Bootstrap distribution of the patch-pooled Delta, resampling complexes then sites (two_stage) or sites only."""
    groups = [g[["s_in", "n_in", "s_off", "n_off"]].values.astype(float) for _, g in ss.groupby("complex", sort=False)]
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        cs = rng.integers(0, len(groups), len(groups)) if two_stage else np.arange(len(groups))
        parts = []
        for c in cs:
            G = groups[c]
            parts.append(G[rng.integers(0, len(G), len(G))])
        out[b] = delta_of(np.concatenate(parts))
    return out[np.isfinite(out)]


def dersimonian_laird(d, v):
    d, v = np.asarray(d, float), np.maximum(np.asarray(v, float), 1e-12)
    w = 1 / v
    mu_fe = np.sum(w * d) / np.sum(w)
    Q = np.sum(w * (d - mu_fe) ** 2); k = len(d)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (v + tau2)
    mu = np.sum(ws * d) / np.sum(ws); se = np.sqrt(1 / np.sum(ws))
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return mu, mu - 1.96 * se, mu + 1.96 * se, tau2, I2, Q


def sign(lo, hi):
    return "+" if lo > 0 else ("-" if hi < 0 else "0")


def analyse(model, src):
    dev = os.path.join(RESULTS_DIR, src, "deviation_maps")
    tiles = pd.DataFrame(json.load(open(os.path.join(dev, "grid.json")))["tiles"])
    pm = np.load(os.path.join(dev, "patch_swirl_mask.npy")).astype(bool)
    valid_all = np.ones_like(pm)
    valid_nd = tile_validity(tiles)
    pooled, per_c = [], []
    for f in sorted(glob.glob(os.path.join(dev, "*_deviation.npy"))):
        stem = os.path.basename(f)[:-len("_deviation.npy")]
        variant, stem = stem[-3:], stem[:-4]
        target = next(t for t in ["brightness_temperature", "sc-pol", "wac"] if stem.startswith(t + "_"))
        group = stem[len(target) + 1:]
        arr = np.load(f)
        for patches, valid in [("all", valid_all), ("valid", valid_nd)]:
            ss = site_sums(arr, pm, valid, tiles)
            rng = np.random.default_rng(SEED)
            key = dict(model=model, target=target, group=group, variant=variant, patches=patches)
            # per complex: site bootstrap
            cd, cv, cs = [], [], []
            for ck, g in ss.groupby("complex", sort=False):
                d = delta_of(g[["s_in", "n_in", "s_off", "n_off"]].values.astype(float))
                if not np.isfinite(d):
                    continue
                bs = cluster_boot(g, rng, two_stage=False)
                lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if len(bs) > 10 else (np.nan, np.nan)
                n_sites = int(((g.n_in > 0) & (g.n_off > 0)).sum())
                per_c.append({**key, "complex": ck, "delta": d, "ci_low": lo, "ci_high": hi, "boot_var": float(np.var(bs)),
                              "n_sites": n_sites, "n_in": int(g.n_in.sum()), "n_off": int(g.n_off.sum()),
                              "sign_site_boot": sign(lo, hi) if n_sites >= 3 else "n/a"})
                cd.append(d); cv.append(np.var(bs)); cs.append(sign(lo, hi) if n_sites >= 3 else "n/a")
            d_pool = delta_of(ss[["s_in", "n_in", "s_off", "n_off"]].values.astype(float))
            row = {**key, "n_complexes": len(cd), "n_sites": len(ss), "delta_pooled": d_pool,
                   "n_in": int(ss.n_in.sum()), "n_off": int(ss.n_off.sum())}
            if len(cd) >= 3:
                bs = cluster_boot(ss, rng, two_stage=True)
                row.update(cluster_ci_low=np.percentile(bs, 2.5), cluster_ci_high=np.percentile(bs, 97.5))
                row["cluster_sign"] = sign(row["cluster_ci_low"], row["cluster_ci_high"])
                mu, lo, hi, tau2, I2, Q = dersimonian_laird(cd, cv)
                row.update(re_delta=mu, re_ci_low=lo, re_ci_high=hi, re_tau=np.sqrt(tau2), re_I2=I2, re_Q=Q, re_sign=sign(lo, hi))
                ps = np.sign(d_pool)
                row["n_complex_same_sign_ci"] = sum(1 for s in cs if s in "+-" and (1 if s == "+" else -1) == ps)
                row["n_complex_opposite_sign_ci"] = sum(1 for s in cs if s in "+-" and (1 if s == "+" else -1) == -ps)
                row["n_complex_testable"] = sum(1 for s in cs if s != "n/a")
            else:                                        # single held-out complex: site bootstrap only
                bs = cluster_boot(ss, rng, two_stage=False)
                row.update(cluster_ci_low=np.percentile(bs, 2.5), cluster_ci_high=np.percentile(bs, 97.5))
                row["cluster_sign"] = sign(row["cluster_ci_low"], row["cluster_ci_high"])
            pooled.append(row)
    return pooled, per_c


def main():
    out = os.path.join(RESULTS_DIR, "expK"); os.makedirs(out, exist_ok=True)
    P, C = [], []
    for m, s in SOURCES.items():
        p, c = analyse(m, s); P += p; C += c
        print(f"{m}: done", flush=True)
    P, C = pd.DataFrame(P), pd.DataFrame(C)
    P.to_csv(os.path.join(out, "cluster_coupling.csv"), index=False)
    C.to_csv(os.path.join(out, "per_complex_cluster.csv"), index=False)
    save_json(run_metadata(SEED, {"sources": SOURCES, "n_boot": N_BOOT}, extra={
        "pooled_ci": "two-stage cluster bootstrap: complexes with replacement, then sites with replacement within complex; Delta = patch-pooled mean(in) - mean(off)",
        "per_complex_ci": "site bootstrap within complex; sign reported only for complexes with >= 3 sites having both in- and off-swirl patches",
        "meta_analysis": "DerSimonian-Laird random effects over complexes, variances from the site bootstrap",
        "patches": "all = every patch (as Task D); valid = patches without no-data pixels in any modality (taskH_site_clarity.invalid_pixels)"}),
        os.path.join(out, "metadata.json"))
    show = P[(P.model == "paper_full_mae") & (P.variant == "loo")]
    cols = ["target", "group", "patches", "delta_pooled", "cluster_ci_low", "cluster_ci_high", "re_delta", "re_ci_low", "re_ci_high",
            "re_I2", "n_complex_same_sign_ci", "n_complex_opposite_sign_ci", "n_complex_testable"]
    print(show[cols].to_string(index=False))
    print(P[P.model != "paper_full_mae"][["model", "target", "group", "variant", "patches", "delta_pooled", "cluster_ci_low", "cluster_ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
