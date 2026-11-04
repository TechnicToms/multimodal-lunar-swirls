"""Task E: permutation importance of each image modality for the frozen-encoder probe (paper checkpoint).

For modality m and shuffle seed s, the tiles of the probe pool are re-paired so that tile i receives modality m of tile
perm_s(i) (all other modalities unchanged); embeddings are extracted with the full model and scored by the BASE probe
of each fold (trained on unshuffled base embeddings, exactly as the LOO conditions in exp1).  Also stores, for the LOCO
folds, per-token probabilities of the base / loo:plagioclase / loo:wac probes (Task H3) and the per-site F1.
"""
import os, sys, json, time, argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader, Subset
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from common import (COMPLEXES, PAPER_TEST_COMPLEX, PAPER_TB_PATH, REVISION_DIR, RESULTS_DIR, IMAGE_MODALITIES, build_site_dataset,
                    reproduce_paper_split, fit_probe, eval_probe, bootstrap_ci, run_metadata, save_json, seed_everything, PROBE_SEED)
from experiment_utils import load_pretrained_model, tc
from exp2_loo_ablation import get_embeddings_loo
from exp1_loco_probe import build_pool, expand_meta_to_tokens, make_folds


class PermutedModality(Dataset):
    """Wraps a dataset; modality `mod` of item i is taken from item perm[i]."""
    def __init__(self, base, mod, perm):
        self.base, self.mod, self.perm = base, mod, perm

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        d = self.base[i]
        d[self.mod] = self.base[int(self.perm[i])][self.mod]
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tb_path", default=PAPER_TB_PATH)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--n_jobs", type=int, default=14)
    ap.add_argument("--out_dir", default=os.path.join(RESULTS_DIR, "exp7"))
    ap.add_argument("--summary_only", action="store_true", help="reuse permutation_importance_raw.csv; only refit the LOCO folds for H3")
    args = ap.parse_args()
    seed_everything(PROBE_SEED)
    os.makedirs(args.out_dir, exist_ok=True)
    cache = os.path.join(REVISION_DIR, "embeddings", "paper")          # exp1 cache (base / loo embeddings + labels)
    perm_cache = os.path.join(REVISION_DIR, "embeddings", "paper_perm"); os.makedirs(perm_cache, exist_ok=True)
    dev = torch.device(args.device)
    model = load_pretrained_model(tb_path=args.tb_path, device=dev)
    used = [m for m in model.modality_info if m != 'swirl-mask']
    train_complexes = [c for c in COMPLEXES if c != PAPER_TEST_COMPLEX]
    full_ds, tile_meta = build_pool(train_complexes, used, stride=64)
    train_idx, _ = reproduce_paper_split([len(d) for d in full_ds.datasets])
    train_idx = np.sort(train_idx)
    pool = Subset(full_ds, train_idx.tolist())
    tok_meta = expand_meta_to_tokens(tile_meta.iloc[train_idx].reset_index(drop=True))
    y = np.load(os.path.join(cache, "pool_y.npy"))
    assert len(y) == len(tok_meta)

    # ---- GPU: permuted embeddings ----
    t0 = time.time()
    for s in range(args.n_seeds):
        rng = np.random.default_rng(1000 + s)
        perm = rng.permutation(len(pool))
        for m in IMAGE_MODALITIES:
            fx = os.path.join(perm_cache, f"perm_{m}_s{s}_X.npy")
            if os.path.exists(fx):
                continue
            loader = DataLoader(PermutedModality(pool, m, perm), batch_size=8, shuffle=False, num_workers=24, prefetch_factor=4)
            X, yy = get_embeddings_loo(model, loader, dev, exclude_mod=None)
            assert np.array_equal(yy.astype(bool), y)
            np.save(fx, X.astype(np.float16))
            tc.info(f"perm {m} seed {s}: {time.time() - t0:.0f}s")
    del model; torch.cuda.empty_cache()
    tc.success("GPU part done - GPU released")

    # ---- CPU: probes ----
    base_path = os.path.join(cache, "pool_base_X.npy")
    loo_paths = {m: os.path.join(cache, f"pool_loo_{m}_X.npy") for m in ["plagioclase", "wac"]}
    folds = [("stratified",) + f for f in make_folds("stratified", tok_meta, y)] + [("loco",) + f for f in make_folds("loco", tok_meta, y)]
    sites = tok_meta["site"].values

    def one_fold(scheme, held, tr, te, do_perm=True):
        from common import l2n
        Xb = np.load(base_path, mmap_mode='r')
        clf = fit_probe(np.asarray(Xb[tr], dtype=np.float32), y[tr])
        rows, extra = [], {}
        f1b = eval_probe(clf, np.asarray(Xb[te], dtype=np.float32), y[te])["macro_f1"]
        for m in (IMAGE_MODALITIES if do_perm else []):
            for s in range(args.n_seeds):
                Xp = np.load(os.path.join(perm_cache, f"perm_{m}_s{s}_X.npy"), mmap_mode='r')
                f1p = eval_probe(clf, np.asarray(Xp[te], dtype=np.float32), y[te])["macro_f1"]
                rows.append({"scheme": scheme, "held_out": held, "seed": s, "modality": m, "f1_base": f1b, "f1_permuted": f1p, "drop": f1b - f1p})
        if scheme == "loco":
            prob = {"base": clf.predict_proba(l2n(np.asarray(Xb[te], dtype=np.float32)))[:, 1].astype(np.float32)}
            for k, p in loo_paths.items():
                Xl = np.load(p, mmap_mode='r')
                prob[f"loo:{k}"] = clf.predict_proba(l2n(np.asarray(Xl[te], dtype=np.float32)))[:, 1].astype(np.float32)
            pred = (prob["base"] >= 0.5).astype(int)
            per_site = []
            for site in np.unique(sites[te]):
                mk = sites[te] == site
                per_site.append({"complex": held, "site": site, "n_tokens": int(mk.sum()), "n_pos": int(y[te][mk].sum()),
                                 "macro_f1": float(f1_score(y[te][mk], pred[mk], average='macro')) if y[te][mk].sum() > 0 else np.nan})
            extra = {"held": held, "te": te, "prob": prob, "per_site": per_site}
        return rows, extra

    tc.info(f"{len(folds)} folds x {len(IMAGE_MODALITIES) * args.n_seeds} permuted conditions ...")
    raw_path = os.path.join(args.out_dir, "permutation_importance_raw.csv")
    if args.summary_only:
        df = pd.read_csv(raw_path)
        results = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(delayed(one_fold)(*f, do_perm=False) for f in folds if f[0] == "loco")
    else:
        results = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(delayed(one_fold)(*f) for f in folds)
        df = pd.DataFrame([r for rows, _ in results for r in rows])
        df.to_csv(raw_path, index=False)
    # summary: mean and 95 % bootstrap CI over seeds x folds
    out = []
    for (scheme, m), g in df.groupby(["scheme", "modality"]):
        mu, lo, hi = bootstrap_ci(g["drop"].values, n_boot=1000, seed=PROBE_SEED)
        out.append({"scheme": scheme, "held_out": "all", "modality": m, "f1_base": g.f1_base.mean(), "f1_permuted": g.f1_permuted.mean(),
                    "drop": mu, "ci_low": lo, "ci_high": hi, "n": len(g)})
    for (scheme, held, m), g in df[df.scheme == "loco"].groupby(["scheme", "held_out", "modality"]):
        mu, lo, hi = bootstrap_ci(g["drop"].values, n_boot=1000, seed=PROBE_SEED)
        out.append({"scheme": scheme, "held_out": held, "modality": m, "f1_base": g.f1_base.mean(), "f1_permuted": g.f1_permuted.mean(),
                    "drop": mu, "ci_low": lo, "ci_high": hi, "n": len(g)})
    pi = pd.DataFrame(out)
    pi.to_csv(os.path.join(args.out_dir, "permutation_importance.csv"), index=False)
    piv = pi[pi.held_out == "all"].pivot(index="modality", columns="scheme", values="drop")
    piv["rank_stratified"] = piv["stratified"].rank(ascending=False); piv["rank_loco"] = piv["loco"].rank(ascending=False)
    piv.to_csv(os.path.join(args.out_dir, "summary.csv"))
    # per-site F1 and token probabilities (Task H3)
    hdir = os.path.join(RESULTS_DIR, "figdata", "probe_maps_source"); os.makedirs(hdir, exist_ok=True)
    per_site = pd.DataFrame([r for _, e in results if e for r in e["per_site"]])
    per_site.to_csv(os.path.join(args.out_dir, "loco_per_site_f1.csv"), index=False)
    probs = {k: np.zeros(len(y), dtype=np.float32) for k in ["base", "loo:plagioclase", "loo:wac"]}
    for _, e in results:
        if e:
            for k in probs:
                probs[k][e["te"]] = e["prob"][k]
    np.savez_compressed(os.path.join(hdir, "loco_token_probabilities.npz"), **{k.replace(":", "_"): v for k, v in probs.items()}, label=y)
    tok_meta.to_csv(os.path.join(hdir, "token_metadata.csv.gz"), index=False)
    save_json(run_metadata(PROBE_SEED, vars(args), extra={"n_folds": len(folds), "seeds": [1000 + s for s in range(args.n_seeds)],
              "protocol": "tile-level permutation of one modality across the probe pool; embeddings with full model; base probe per fold (exp1 LOO protocol)",
              "elapsed_min": (time.time() - t0) / 60}), os.path.join(args.out_dir, "metadata.json"))
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
