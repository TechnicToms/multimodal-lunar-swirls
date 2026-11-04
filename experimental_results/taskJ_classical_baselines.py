"""Task J: classical baselines on raw per-token statistics of the standardized inputs.

Features per 8x8 token: mean and standard deviation of each of the 11 standardized image modalities (22 features),
optionally plus the token centre longitude / latitude (2 features).  Same probe pool, labels and folds as
Experiment 1 (stride 64, 90 % patch split, RepeatedStratifiedKFold 5x10 seed 42, LOCO, never-seen Rumfold-T).

Models: StandardScaler -> PCA (95 % variance) -> class-balanced L2 logistic regression; random forest
(class_weight balanced).  Feature sets: stats, stats+lonlat, lonlat.
"""
import os, sys, time, argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from joblib import Parallel, delayed
from common import (COMPLEXES, PAPER_TEST_COMPLEX, RESULTS_DIR, REVISION_DIR, IMAGE_MODALITIES, PAPER_MODALITIES,
                    PATCHES_PER_SIDE, TOKENS_PER_IMAGE, PATCH, PPD, reproduce_paper_split, token_labels_from_mask,
                    bootstrap_ci, run_metadata, save_json, seed_everything, PROBE_SEED)
from exp1_loco_probe import build_pool, expand_meta_to_tokens, make_folds

FEATURE_SETS = {"stats": "mean+std per modality (22)", "stats+lonlat": "stats + token lon/lat (24)", "lonlat": "token lon/lat only (2)"}


def extract(full_ds, tile_idx, batch_size=32, num_workers=8, max_batches=None):
    """Per-token features (N, 22), lon/lat (N, 2) and labels (N,) for the tiles ``tile_idx`` of ``full_ds``."""
    # per-tile geographic ranges, in ConcatDataset order
    lat1, lon0 = [], []
    for ds in full_ds.datasets:
        lat1 += [ds.lat_range[1]] * len(ds); lon0 += [ds.long_range[0]] * len(ds)
    lat1, lon0 = np.array(lat1)[tile_idx], np.array(lon0)[tile_idx]
    pts = np.concatenate([ds.points.numpy() for ds in full_ds.datasets])[tile_idx]       # (n, 2) = (x0, y0)
    rows = np.repeat(np.arange(PATCHES_PER_SIDE), PATCHES_PER_SIDE); cols = np.tile(np.arange(PATCHES_PER_SIDE), PATCHES_PER_SIDE)
    lon = (lon0[:, None] + (pts[:, 0:1] + cols[None] * PATCH + PATCH / 2) / PPD).reshape(-1)
    lat = (lat1[:, None] - (pts[:, 1:2] + rows[None] * PATCH + PATCH / 2) / PPD).reshape(-1)
    loader = DataLoader(Subset(full_ds, tile_idx.tolist()), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    feats, ys = [], []
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x = torch.cat([batch[m]['tensor'].float() for m in IMAGE_MODALITIES], dim=1)            # (B, M, 128, 128)
        u = x.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)                                   # (B, M, 16, 16, 8, 8)
        f = torch.cat([u.mean(dim=(-1, -2)), u.std(dim=(-1, -2))], dim=1)                       # (B, 2M, 16, 16)
        feats.append(f.permute(0, 2, 3, 1).reshape(-1, 2 * len(IMAGE_MODALITIES)).numpy().astype(np.float32))
        ys.append(token_labels_from_mask(batch['swirl-mask']['tensor']).reshape(-1))
    X = np.concatenate(feats); y = np.concatenate(ys).astype(bool)
    n = len(y)
    return X, np.stack([lon[:n], lat[:n]], 1).astype(np.float32), y


def make_model(kind, seed, rf_trees, rf_depth, rf_jobs):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    if kind == "pca_lr":
        return make_pipeline(StandardScaler(), PCA(n_components=0.95, svd_solver="full", random_state=seed),
                             LogisticRegression(max_iter=1000, class_weight="balanced", penalty="l2", random_state=seed))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=rf_trees, max_depth=rf_depth, min_samples_leaf=20, class_weight="balanced",
                                      n_jobs=rf_jobs, random_state=seed)
    raise ValueError(kind)


def metrics(y, yp):
    from sklearn.metrics import f1_score, precision_score, recall_score
    return {"macro_f1": float(f1_score(y, yp, average="macro")), "precision": float(precision_score(y, yp, zero_division=0)),
            "recall": float(recall_score(y, yp, zero_division=0)), "f1_pos": float(f1_score(y, yp, zero_division=0)),
            "n_pos_test": int(y.sum()), "n_neg_test": int((~y).sum()), "n_pred_pos": int(yp.sum())}


def one_fold(kind, fset, scheme, held, k, tr, te, Xtr_path, Xte_path, ytr_path, yte_path, seed, rf_trees, rf_depth, rf_jobs):
    Xtr = np.load(Xtr_path, mmap_mode="r"); Xte = np.load(Xte_path, mmap_mode="r")
    ytr = np.load(ytr_path); yte = np.load(yte_path)
    cols = {"stats": slice(0, 22), "stats+lonlat": slice(0, 24), "lonlat": slice(22, 24)}[fset]
    t0 = time.time()
    m = make_model(kind, seed, rf_trees, rf_depth, rf_jobs)
    m.fit(np.asarray(Xtr[tr][:, cols], dtype=np.float32), ytr[tr])
    yp = m.predict(np.asarray(Xte[te][:, cols], dtype=np.float32))
    row = {"model": kind, "features": fset, "scheme": scheme, "held_out": held, "fold": k, **metrics(yte[te], yp), "fit_s": time.time() - t0}
    if kind == "pca_lr":
        row["n_pca_components"] = int(m.named_steps["pca"].n_components_)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(RESULTS_DIR, "expJ"))
    ap.add_argument("--cache_dir", default=os.path.join(REVISION_DIR, "embeddings", "classical"))
    ap.add_argument("--schemes", nargs="*", default=["stratified", "loco", "heldout"])
    ap.add_argument("--models", nargs="*", default=["pca_lr", "rf"])
    ap.add_argument("--features", nargs="*", default=list(FEATURE_SETS))
    ap.add_argument("--n_jobs", type=int, default=12)
    ap.add_argument("--rf_trees", type=int, default=100)
    ap.add_argument("--rf_depth", type=int, default=12)
    ap.add_argument("--rf_jobs", type=int, default=4)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=PROBE_SEED)
    ap.add_argument("--max_batches", type=int, default=None, help="smoke test: limit feature extraction")
    ap.add_argument("--max_folds", type=int, default=None, help="smoke test: limit folds per scheme")
    args = ap.parse_args()
    seed_everything(args.seed); os.makedirs(args.out_dir, exist_ok=True); os.makedirs(args.cache_dir, exist_ok=True)
    t_start = time.time()

    train_complexes = [c for c in COMPLEXES if c != PAPER_TEST_COMPLEX]
    full_ds, tile_meta = build_pool(train_complexes, PAPER_MODALITIES, stride=64)
    tr_idx, _ = reproduce_paper_split([len(d) for d in full_ds.datasets]); tr_idx = np.sort(tr_idx)
    tok_meta = expand_meta_to_tokens(tile_meta.iloc[tr_idx].reset_index(drop=True))

    def cached(tag, ds, idx):
        fx, fy = os.path.join(args.cache_dir, f"{tag}_X.npy"), os.path.join(args.cache_dir, f"{tag}_y.npy")
        if os.path.exists(fx) and os.path.exists(fy) and args.max_batches is None:
            return fx, fy
        X, ll, y = extract(ds, idx, max_batches=args.max_batches)
        np.save(fx, np.concatenate([X, ll], 1)); np.save(fy, y)
        print(f"[{tag}] features {X.shape} + lonlat, pos ratio {y.mean():.4f}", flush=True)
        return fx, fy

    Xp, yp = cached("pool", full_ds, tr_idx)
    y = np.load(yp)
    if args.max_batches is None:
        ref = os.path.join(REVISION_DIR, "embeddings", "paper", "pool_y.npy")
        if os.path.exists(ref):
            assert np.array_equal(np.load(ref), y), "label vector differs from the Experiment-1 pool"
            print("labels identical to the Experiment-1 pool", flush=True)
    tok_meta = tok_meta.iloc[:len(y)]
    jobs = []
    for scheme in args.schemes:
        if scheme == "heldout":
            ho_ds, _ = build_pool([PAPER_TEST_COMPLEX], PAPER_MODALITIES, stride=64)
            Xh, yh = cached("heldout", ho_ds, np.arange(len(ho_ds)))
            folds = [("heldout", PAPER_TEST_COMPLEX, 0, np.arange(len(y)), np.arange(len(np.load(yh))), Xp, Xh, yp, yh)]
        else:
            folds = [(scheme, held, k, tr, te, Xp, Xp, yp, yp) for k, (held, tr, te) in enumerate(make_folds(scheme, tok_meta, y))]
        if args.max_folds:
            folds = folds[:args.max_folds]
        for kind in args.models:
            for fset in args.features:
                jobs += [(kind, fset) + f + (args.seed, args.rf_trees, args.rf_depth, args.rf_jobs) for f in folds]
    print(f"{len(jobs)} fits with {args.n_jobs} workers", flush=True)
    rows = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(delayed(one_fold)(*j) for j in jobs)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(args.out_dir, "per_fold.csv"), index=False)

    summ = []
    for (kind, fset, scheme), g in df.groupby(["model", "features", "scheme"], sort=False):
        m, lo, hi = bootstrap_ci(g.macro_f1.values, n_boot=args.n_boot, seed=args.seed)
        summ.append({"model": kind, "features": fset, "scheme": scheme, "n_folds": len(g), "macro_f1_mean": m, "macro_f1_std": float(g.macro_f1.std(ddof=0)),
                     "macro_f1_ci_low": lo, "macro_f1_ci_high": hi, "precision_mean": float(g.precision.mean()), "recall_mean": float(g.recall.mean()),
                     "fit_s_mean": float(g.fit_s.mean())})
    summ = pd.DataFrame(summ); summ.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    pc = df[df.scheme.isin(["loco", "heldout"])][["model", "features", "scheme", "held_out", "macro_f1", "n_pos_test", "n_neg_test"]]
    pc.to_csv(os.path.join(args.out_dir, "per_complex.csv"), index=False)
    save_json(run_metadata(args.seed, vars(args), extra={
        "features": FEATURE_SETS, "models": {"pca_lr": "StandardScaler -> PCA(0.95 variance) -> LogisticRegression(balanced, l2, max_iter 1000)",
                                               "rf": f"RandomForestClassifier({args.rf_trees} trees, max_depth {args.rf_depth}, min_samples_leaf 20, class_weight balanced)"},
        "pool": "Experiment-1 probe pool (train complexes, stride 64, 90 % split, seed 42)", "n_tokens_pool": int(len(y)), "pos_ratio_pool": float(y.mean()),
        "folds": "RepeatedStratifiedKFold(5, 10, seed 42); LOCO over the 7 training complexes; probe on all 7 tested on Rumfold-T",
        "elapsed_min": (time.time() - t_start) / 60}), os.path.join(args.out_dir, "metadata.json"))
    print(summ.to_string(), flush=True)


if __name__ == "__main__":
    main()
