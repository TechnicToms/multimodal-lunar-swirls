"""Experiment 1 - grouped cross-validation (LOCO / LOSO) for the frozen-encoder probe.

Re-runs the full probing protocol of the paper (P_base, P_pos, LOO drops Delta_i, LOI gains Gamma_i)
under four CV schemes on the *same* token pool:

  stratified : RepeatedStratifiedKFold(5 folds x 10 repeats, seed 42) over tokens - the paper protocol
  loco       : leave-one-complex-out (one fold per training complex)
  loso       : leave-one-site-out   (one fold per training site)
  heldout    : train on the whole pool, test on the complex that the MAE never saw

Embeddings are extracted with the *unchanged* functions of the existing LOO / LOI experiments
(``exp2_loo_ablation.get_embeddings_loo`` and ``exp3_loi_evaluation.get_embeddings_loi``), so the
zero-masking is exactly the paper's.  The pool is the paper's probe pool: all tiles of the training
complexes at stride 64 that fall into the 90 % patch-level ``random_split`` (seed 42).

The script is model-agnostic: ``--tb_path`` points to any MaeModel run directory (paper model, the
Experiment-2 re-trainings, the Experiment-3 ablations); ``--heldout_complex`` must match the split the
model was trained with.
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
from torch.utils.data import ConcatDataset, DataLoader, Subset
from sklearn.model_selection import RepeatedStratifiedKFold
from joblib import Parallel, delayed

from common import (COMPLEXES, PAPER_TEST_COMPLEX, PAPER_TB_PATH, REVISION_DIR, RESULTS_DIR, IMAGE_MODALITIES,
                    TOKENS_PER_IMAGE, PATCHES_PER_SIDE, build_site_dataset, reproduce_paper_split, fit_probe, eval_probe,
                    bootstrap_ci, run_metadata, save_json, seed_everything, PROBE_SEED)
from experiment_utils import load_pretrained_model, tc
from exp2_loo_ablation import get_embeddings_loo
from exp3_loi_evaluation import get_embeddings_loi

N_SPLITS, N_REPEATS = 5, 10


# ---------------------------------------------------------------------------
# Pool construction (identical tiles to get_dataloader(..., split='train'))
# ---------------------------------------------------------------------------
def build_pool(train_complexes: List[str], modalities: List[str], stride: int = 64):
    """ConcatDataset over all sites of the given complexes (COMPLEXES order) plus per-tile metadata."""
    datasets, meta = [], []
    for ck in COMPLEXES:
        if ck not in train_complexes:
            continue
        for sid in COMPLEXES[ck]['ids']:
            ds = build_site_dataset(ck, sid, modalities, stride=stride, with_mask=True, with_transform=True)
            datasets.append(ds)
            pts = ds.points.numpy()
            for j in range(len(ds)):
                meta.append((ck, sid, int(pts[j, 0]), int(pts[j, 1])))
    return ConcatDataset(datasets), pd.DataFrame(meta, columns=["complex", "site", "x0", "y0"])


def expand_meta_to_tokens(tile_meta: pd.DataFrame) -> pd.DataFrame:
    n = len(tile_meta)
    rows = np.repeat(np.arange(PATCHES_PER_SIDE), PATCHES_PER_SIDE)
    cols = np.tile(np.arange(PATCHES_PER_SIDE), PATCHES_PER_SIDE)
    tok = pd.DataFrame({
        "tile_idx": np.repeat(np.arange(n), TOKENS_PER_IMAGE),
        "complex": np.repeat(tile_meta["complex"].values, TOKENS_PER_IMAGE),
        "site": np.repeat(tile_meta["site"].values, TOKENS_PER_IMAGE),
        "x0": np.repeat(tile_meta["x0"].values, TOKENS_PER_IMAGE),
        "y0": np.repeat(tile_meta["y0"].values, TOKENS_PER_IMAGE),
        "token_row": np.tile(rows, n),
        "token_col": np.tile(cols, n),
    })
    return tok


# ---------------------------------------------------------------------------
# Embedding extraction / caching
# ---------------------------------------------------------------------------
def condition_list(modalities_no_pos: List[str], has_pos: bool, with_loo_loi: bool) -> List[str]:
    conds = ["base"]
    if has_pos:
        conds.append("pos")
    if with_loo_loi:
        conds += [f"loo:{m}" for m in modalities_no_pos]
        if has_pos:
            conds += [f"loi:{m}" for m in modalities_no_pos]
    return conds


@torch.no_grad()
def get_embeddings_cnn(model, loader, device):
    """Per-token (8x8 patch) embeddings of the CNN ablation: the 16x16x132 encoder feature map."""
    import tqdm
    from common import token_labels_from_mask
    Xs, ys = [], []
    for batch in tqdm.tqdm(loader, desc="Extracting CNN embeddings", leave=False):
        bd = {m: {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in d.items()} for m, d in batch.items() if m in model.image_mods}
        emb = model.embed_tokens(bd)                                   # (B, 256, D)
        Xs.append(emb.flatten(0, 1).float().cpu().numpy())
        ys.append(token_labels_from_mask(batch['swirl-mask']['tensor']).reshape(-1))
    return np.concatenate(Xs), np.concatenate(ys)


def extract_condition(model, loader, device, cond: str):
    if getattr(model, "image_mods", None) is not None and not hasattr(model, "encoderMergerModule"):
        assert cond == "base", "CNN ablation supports only the base condition"
        return get_embeddings_cnn(model, loader, device)
    if cond == "base":
        return get_embeddings_loo(model, loader, device, exclude_mod=None)
    if cond == "pos":
        return get_embeddings_loi(model, loader, device, include_mod=None)
    kind, mod = cond.split(":")
    if kind == "loo":
        return get_embeddings_loo(model, loader, device, exclude_mod=mod)
    if kind == "loi":
        return get_embeddings_loi(model, loader, device, include_mod=mod)
    raise ValueError(cond)


def cached_embeddings(model, loader, device, cond: str, cache_dir: str, tag: str):
    """Extract (or load) embeddings for one condition.  Stored as float16 .npy to keep 24 conditions on disk."""
    os.makedirs(cache_dir, exist_ok=True)
    fx = os.path.join(cache_dir, f"{tag}_{cond.replace(':', '_')}_X.npy")
    fy = os.path.join(cache_dir, f"{tag}_y.npy")
    if os.path.exists(fx) and os.path.exists(fy):
        return np.load(fx, mmap_mode='r'), np.load(fy)
    t0 = time.time()
    X, y = extract_condition(model, loader, device, cond)
    X = X.astype(np.float16)
    np.save(fx, X)
    if os.path.exists(fy):
        assert np.array_equal(np.load(fy), y.astype(bool)), "label mismatch between conditions"
    else:
        np.save(fy, y.astype(bool))
    tc.info(f"[{tag}] extracted {cond}: X={X.shape} in {time.time() - t0:.0f}s")
    return np.load(fx, mmap_mode='r'), y.astype(bool)


# ---------------------------------------------------------------------------
# Fold evaluation
# ---------------------------------------------------------------------------
def _f32(X, idx):
    return np.asarray(X[idx], dtype=np.float32)


def eval_fold(scheme: str, held_out: str, fold_id: int, train_idx: np.ndarray, test_idx: np.ndarray,
              paths: Dict[str, str], y_path: str, y_test_path: str, conds: List[str]) -> List[Dict]:
    """One fold: fit base probe -> eval base + every LOO condition; fit pos probe; fit+eval every LOI probe.

    ``paths[cond]`` are (train-pool) embedding files; when ``y_test_path`` differs from ``y_path`` the
    test rows are read from the ``paths[cond + '@test']`` files (held-out scheme).
    """
    y = np.load(y_path)
    y_test_all = np.load(y_test_path)
    rows = []

    def X_of(cond, split):
        key = cond if split == "train" else (cond + "@test" if (cond + "@test") in paths else cond)
        return np.load(paths[key], mmap_mode='r')

    def rec(cond, metrics):
        rows.append({"scheme": scheme, "held_out": held_out, "fold": fold_id, "condition": cond, **metrics})

    # base + LOO (the LOO probe is trained on base embeddings and evaluated on LOO embeddings: exp2 protocol)
    clf = fit_probe(_f32(X_of("base", "train"), train_idx), y[train_idx])
    for cond in [c for c in conds if c == "base" or c.startswith("loo:")]:
        rec(cond, eval_probe(clf, _f32(X_of(cond, "test"), test_idx), y_test_all[test_idx]))
    # pos only
    if "pos" in conds:
        clf = fit_probe(_f32(X_of("pos", "train"), train_idx), y[train_idx])
        rec("pos", eval_probe(clf, _f32(X_of("pos", "test"), test_idx), y_test_all[test_idx]))
    # LOI: train and test on the LOI embeddings (exp3 protocol)
    for cond in [c for c in conds if c.startswith("loi:")]:
        clf = fit_probe(_f32(X_of(cond, "train"), train_idx), y[train_idx])
        rec(cond, eval_probe(clf, _f32(X_of(cond, "test"), test_idx), y_test_all[test_idx]))
    return rows


def make_folds(scheme: str, tok_meta: pd.DataFrame, y: np.ndarray):
    """Return list of (held_out_name, train_idx, test_idx)."""
    n = len(y)
    if scheme == "stratified":
        rkf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=PROBE_SEED)
        return [(f"rep{i // N_SPLITS}_fold{i % N_SPLITS}", tr, te) for i, (tr, te) in enumerate(rkf.split(np.zeros((n, 1)), y))]
    key = {"loco": "complex", "loso": "site"}[scheme]
    groups = tok_meta[key].values
    folds = []
    for g in list(dict.fromkeys(groups)):   # keep COMPLEXES order
        te = np.where(groups == g)[0]
        tr = np.where(groups != g)[0]
        folds.append((str(g), tr, te))
    return folds


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def summarise(df: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Per scheme x condition: mean/std of the fold scores, Delta_i / Gamma_i from fold means and
    per-fold paired differences with a bootstrap CI over folds."""
    out = []
    for scheme, g in df.groupby("scheme", sort=False):
        piv = g.pivot_table(index="fold", columns="condition", values="macro_f1")
        for cond in piv.columns:
            vals = piv[cond].values
            row = {"scheme": scheme, "condition": cond, "n_folds": int(np.sum(~np.isnan(vals))),
                   "macro_f1_mean": float(np.nanmean(vals)), "macro_f1_std": float(np.nanstd(vals))}
            for m in ["precision", "recall"]:
                pm = g[g.condition == cond][m].values
                row[f"{m}_mean"] = float(np.nanmean(pm))
            if cond.startswith("loo:") and "base" in piv.columns:
                d = piv["base"].values - vals
                row["delta_from_means"] = float(np.nanmean(piv["base"].values) - np.nanmean(vals))
                m_, lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=PROBE_SEED)
                row.update({"delta_mean_paired": m_, "delta_ci_low": lo, "delta_ci_high": hi})
            if cond.startswith("loi:") and "pos" in piv.columns:
                d = vals - piv["pos"].values
                row["gamma_from_means"] = float(np.nanmean(vals) - np.nanmean(piv["pos"].values))
                m_, lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=PROBE_SEED)
                row.update({"gamma_mean_paired": m_, "gamma_ci_low": lo, "gamma_ci_high": hi})
            out.append(row)
    return pd.DataFrame(out)


def per_complex_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Delta_i and Gamma_i for every held-out complex (LOCO) and for the held-out scheme."""
    out = []
    for scheme in ["loco", "heldout", "loso"]:
        g = df[df.scheme == scheme]
        if g.empty:
            continue
        for held, gg in g.groupby("held_out", sort=False):
            f1 = dict(zip(gg.condition, gg.macro_f1))
            base, pos = f1.get("base", np.nan), f1.get("pos", np.nan)
            for m in IMAGE_MODALITIES:
                out.append({"scheme": scheme, "held_out": held, "modality": m,
                            "f1_base": base, "f1_loo": f1.get(f"loo:{m}", np.nan),
                            "delta": base - f1.get(f"loo:{m}", np.nan),
                            "f1_pos": pos, "f1_loi": f1.get(f"loi:{m}", np.nan),
                            "gamma": f1.get(f"loi:{m}", np.nan) - pos,
                            "n_pos_test": int(gg.n_pos_test.iloc[0]), "n_neg_test": int(gg.n_neg_test.iloc[0])})
    return pd.DataFrame(out)


def ranking_stability(pcd: pd.DataFrame, summ: pd.DataFrame) -> Dict:
    """Spearman / Kendall concordance of the per-complex Delta / Gamma rankings with the stratified ranking."""
    from scipy.stats import spearmanr, kendalltau
    res = {}
    for metric, key, col in [("delta", "delta_from_means", "loo:"), ("gamma", "gamma_from_means", "loi:")]:
        strat = summ[(summ.scheme == "stratified") & summ.condition.str.startswith(col)]
        if strat.empty or key not in strat:
            continue
        ref = {c.split(":")[1]: v for c, v in zip(strat.condition, strat[key])}
        mods = [m for m in IMAGE_MODALITIES if m in ref]
        ref_v = np.array([ref[m] for m in mods])
        res[metric] = {"stratified_ranking": [m for m in sorted(mods, key=lambda m: -ref[m])], "per_complex": {}}
        loco = pcd[pcd.scheme == "loco"]
        for held, g in loco.groupby("held_out", sort=False):
            v = np.array([float(g[g.modality == m][metric].iloc[0]) for m in mods])
            if np.all(np.isfinite(v)):
                res[metric]["per_complex"][held] = {
                    "ranking": [m for m in sorted(mods, key=lambda m: -float(g[g.modality == m][metric].iloc[0]))],
                    "spearman_vs_stratified": float(spearmanr(ref_v, v).correlation),
                    "kendall_vs_stratified": float(kendalltau(ref_v, v).correlation),
                    "top1": mods[int(np.argmax(v))],
                }
        locos = summ[(summ.scheme == "loco") & summ.condition.str.startswith(col)]
        if not locos.empty:
            lv = np.array([float(locos[locos.condition == f"{col}{m}"][key].iloc[0]) for m in mods])
            res[metric]["loco_mean_ranking"] = [m for m in sorted(mods, key=lambda m: -lv[mods.index(m)])]
            res[metric]["loco_mean_spearman_vs_stratified"] = float(spearmanr(ref_v, lv).correlation)
    return res


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tb_path", default=PAPER_TB_PATH)
    ap.add_argument("--model_kind", default="mae", choices=["mae", "cnn"])
    ap.add_argument("--heldout_complex", default=PAPER_TEST_COMPLEX, help="complex the MAE was trained WITHOUT")
    ap.add_argument("--out_dir", default=os.path.join(RESULTS_DIR, "exp1"))
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--tag", default="paper", help="name of the model (cache / log prefix)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--schemes", nargs="*", default=["stratified", "loco", "heldout"])
    ap.add_argument("--no_loo_loi", action="store_true", help="only base (+pos) conditions (Experiment-3 ablations)")
    ap.add_argument("--n_jobs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=PROBE_SEED)
    ap.add_argument("--embed_only", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    cache_dir = args.cache_dir or os.path.join(REVISION_DIR, "embeddings", args.tag)
    device = torch.device(args.device)
    t_start = time.time()

    if args.model_kind == "mae":
        model = load_pretrained_model(tb_path=args.tb_path, device=device)
        used = [m for m in model.modality_info if m != 'swirl-mask']
    else:
        from cnn_model import load_cnn_model
        model = load_cnn_model(args.tb_path, device)
        used = list(model.image_mods)
        args.no_loo_loi = True
    mods_no_pos = [m for m in used if m != 'pos']
    has_pos = 'pos' in used
    conds = condition_list(mods_no_pos, has_pos, with_loo_loi=not args.no_loo_loi)
    tc.info(f"Model {args.tag}: modalities={used}; conditions={conds}")

    # ---- pool: training complexes, stride 64, paper split ----
    train_complexes = [c for c in COMPLEXES if c != args.heldout_complex]
    full_ds, tile_meta = build_pool(train_complexes, used, stride=64)
    lengths = [len(d) for d in full_ds.datasets]
    train_idx, val_idx = reproduce_paper_split(lengths)
    train_idx = np.sort(train_idx)  # deterministic order for the metadata; the loader is not shuffled
    pool = Subset(full_ds, train_idx.tolist())
    pool_tile_meta = tile_meta.iloc[train_idx].reset_index(drop=True)
    tok_meta = expand_meta_to_tokens(pool_tile_meta)
    tc.info(f"Pool: {len(full_ds)} tiles over {len(train_complexes)} complexes -> {len(pool)} train tiles ({len(tok_meta)} tokens)")

    loader = DataLoader(pool, batch_size=args.batch_size, shuffle=False, num_workers=4)
    paths, y = {}, None
    for cond in conds:
        X, y = cached_embeddings(model, loader, device, cond, cache_dir, tag="pool")
        paths[cond] = os.path.join(cache_dir, f"pool_{cond.replace(':', '_')}_X.npy")
    y_path = os.path.join(cache_dir, "pool_y.npy")
    tok_meta["label"] = y
    tok_meta.to_csv(os.path.join(args.out_dir, "token_metadata.csv.gz"), index=False)

    # ---- held-out complex (never seen by the MAE) ----
    y_test_path = y_path
    if "heldout" in args.schemes:
        ho_ds, ho_tile_meta = build_pool([args.heldout_complex], used, stride=64)
        ho_loader = DataLoader(ho_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
        for cond in conds:
            cached_embeddings(model, ho_loader, device, cond, cache_dir, tag="heldout")
            paths[cond + "@test"] = os.path.join(cache_dir, f"heldout_{cond.replace(':', '_')}_X.npy")
        y_test_path = os.path.join(cache_dir, "heldout_y.npy")
        ho_tok_meta = expand_meta_to_tokens(ho_tile_meta)
        ho_tok_meta["label"] = np.load(y_test_path)
        ho_tok_meta.to_csv(os.path.join(args.out_dir, "heldout_token_metadata.csv.gz"), index=False)

    if args.embed_only:
        return

    # ---- folds ----
    jobs = []
    for scheme in args.schemes:
        if scheme == "heldout":
            n_test = len(np.load(y_test_path))
            jobs.append(("heldout", args.heldout_complex, 0, np.arange(len(y)), np.arange(n_test), paths, y_path, y_test_path, conds))
        else:
            for k, (held, tr, te) in enumerate(make_folds(scheme, tok_meta, y)):
                # for non-heldout schemes the test rows come from the pool files
                p = {c: v for c, v in paths.items() if not c.endswith("@test")}
                jobs.append((scheme, held, k, tr, te, p, y_path, y_path, conds))
    tc.info(f"Running {len(jobs)} folds with {args.n_jobs} workers ...")
    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(delayed(eval_fold)(*j) for j in jobs)
    tc.info(f"Folds done in {(time.time() - t0) / 60:.1f} min")
    df = pd.DataFrame([r for rows in results for r in rows])
    df["model"] = args.tag
    df = df[["model", "scheme", "held_out", "fold", "condition", "macro_f1", "precision", "recall", "f1_pos",
             "n_pos_test", "n_neg_test", "n_pred_pos"]]
    df.to_csv(os.path.join(args.out_dir, "loco_probe.csv"), index=False)

    summ = summarise(df, n_boot=args.n_boot)
    summ.insert(0, "model", args.tag)
    summ.to_csv(os.path.join(args.out_dir, "loco_summary.csv"), index=False)
    pcd = per_complex_delta(df)
    if not pcd.empty:
        pcd.insert(0, "model", args.tag)
        pcd.to_csv(os.path.join(args.out_dir, "per_complex_delta.csv"), index=False)

    # complex statistics (positive-token ratio etc.)
    stats = tok_meta.groupby("complex").agg(n_tokens=("label", "size"), n_pos=("label", "sum")).reset_index()
    stats["pos_ratio"] = stats.n_pos / stats.n_tokens
    stats["n_tiles"] = pool_tile_meta.groupby("complex").size().reindex(stats.complex).values
    stats["label_name"] = [COMPLEXES[c]['label'] for c in stats.complex]
    stats["role"] = "train"
    if "heldout" in args.schemes:
        yh = np.load(y_test_path)
        stats = pd.concat([stats, pd.DataFrame([{"complex": args.heldout_complex, "n_tokens": len(yh), "n_pos": int(yh.sum()),
                                                 "pos_ratio": float(yh.mean()), "n_tiles": len(ho_ds),
                                                 "label_name": COMPLEXES[args.heldout_complex]['label'], "role": "heldout"}])])
    stats.to_csv(os.path.join(args.out_dir, "complex_stats.csv"), index=False)

    meta = run_metadata(args.seed, vars(args), extra={
        "model_tb_path": args.tb_path, "modalities": used, "conditions": conds,
        "probe": "l2-normalised per-token embeddings -> LogisticRegression(max_iter=1000, class_weight='balanced', penalty='l2', random_state=42)",
        "stratified_cv": f"RepeatedStratifiedKFold(n_splits={N_SPLITS}, n_repeats={N_REPEATS}, random_state={PROBE_SEED})",
        "pool": {"train_complexes": train_complexes, "stride": 64, "n_tiles_total": int(len(full_ds)), "n_tiles_pool": int(len(pool)),
                 "n_tokens_pool": int(len(y)), "pos_ratio_pool": float(np.mean(y)),
                 "split": "torch random_split 90/10 at patch level, seed 42 (as in mmAllSwirls.setup)"},
        "heldout_complex": args.heldout_complex,
        "embedding_dim_per_token": {"base": int(np.load(paths["base"], mmap_mode='r').shape[1])},
        "ranking_stability": ranking_stability(pcd, summ) if not pcd.empty else {},
        "elapsed_min": (time.time() - t_start) / 60,
        "notes": [
            "LOO condition: probe fitted on full-model embeddings of the training fold, evaluated on embeddings with the modality removed from the encoder input and its slot zero-filled (exp2_loo_ablation.get_embeddings_loo).",
            "LOI condition: probe fitted and evaluated on embeddings computed from pos + one modality only (exp3_loi_evaluation.get_embeddings_loi).",
            "All conditions use the identical tile pool (all modalities loaded); the original exp3 script loaded only [mod, pos], which changes the black-pixel tile filter for non-radar/thermal modalities.",
            "Bootstrap CIs: 1000 resamples over folds of the per-fold paired difference (base - loo_i, loi_i - pos).",
        ]})
    save_json(meta, os.path.join(args.out_dir, "metadata.json"))
    tc.success(f"Experiment 1 done -> {args.out_dir}")
    print(summ.to_string())


if __name__ == "__main__":
    main()
