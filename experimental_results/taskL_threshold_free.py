"""Task L: threshold-free probe metrics (AUROC, AUPRC) for every frozen encoder, and an exact attribution of the
paper-model probe to its modality slots (CPU).

Why: macro-F1 of the class-balanced probe is threshold-dependent; at 1.4-7 % positives a constant negative prediction
already scores 0.49, and the balanced probe over-predicts positives (precision ~0.1).  AUROC and AUPRC (average
precision, chance level = positive ratio) rank the tokens without a threshold.

Protocol = Experiment 1 (exp1_loco_probe.eval_fold) with the cached embeddings: same pool, labels, l2-normalisation and
LogisticRegression(class_weight='balanced'); the probe's decision_function is scored.  Folds: the first repeat of the
RepeatedStratifiedKFold(5 x 10, seed 42) (5 folds; reference only), LOCO (7 folds), held-out complex (1 fold).
Conditions: base and pos for every model; for the paper model also every loo:<m> (base probe, zero-filled slot) and
loi:<m> (LOCO and held-out only).
Attribution (paper model, base probe): the logit is linear in the l2-normalised embedding, so it decomposes exactly into
modality-slot contributions c_m = w_m . x_m (this equals integrated gradients of the probe logit w.r.t. the embedding
from a zero baseline).  Per fold: mean c_m over in-swirl and off-swirl test tokens and mean |c_m|.
Outputs: revision_results/expL/{probe_auc.csv (per fold), auc_summary.csv, probe_slot_attribution.csv, metadata.json}
"""
import os, sys, time, argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from common import (RESULTS_DIR, REVISION_DIR, IMAGE_MODALITIES, PAPER_MODALITIES, fit_probe, l2n, bootstrap_ci,
                    run_metadata, save_json, PROBE_SEED)
from exp1_loco_probe import make_folds

EMB = os.path.join(REVISION_DIR, "embeddings")
MODELS = {  # tag: (embedding cache dir, folder with token_metadata.csv.gz, held-out complex)
    "paper": ("paper", "exp1", "swirl-rumfold-t"),
    "full_mae_scratch": ("exp3_full_mae_scratch", "exp3/full_mae_scratch", "swirl-rumfold-t"),
    "nonmasked_mae": ("exp3_nonmasked_mae", "exp3/nonmasked_mae", "swirl-rumfold-t"),
    "cnn": ("exp3_cnn", "exp3/cnn", "swirl-rumfold-t"),
    "single_wac": ("exp3_single_wac", "exp3/single_wac", "swirl-rumfold-t"),
    "single_plagioclase": ("exp3_single_plagioclase", "exp3/single_plagioclase", "swirl-rumfold-t"),
    "runA_scratch": ("exp2_runA_heldout_rainer-gamma", "exp2/runA_heldout_rainer-gamma", "rainer-gamma"),
    "runB_scratch": ("exp2_runB_heldout_mare-ingenii", "exp2/runB_heldout_mare-ingenii", "swirl-mare-ingenii"),
}
SLOT_ORDER = sorted(PAPER_MODALITIES)          # concatenation order of get_embeddings_loo (sorted modality names)


def scores(y, s):
    return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
            "prevalence": float(np.mean(y)), "macro_f1": float(f1_score(y, s > 0, average="macro")),
            "n_pos_test": int(y.sum()), "n_test": int(len(y))}


def X_load(path, idx):
    return l2n(np.asarray(np.load(path, mmap_mode="r")[idx], dtype=np.float32))


def run_fold(tag, scheme, held, k, tr, te, d, conds, attribution):
    pre_tr, pre_te = ("pool", "heldout") if scheme == "heldout" else ("pool", "pool")
    y_tr = np.load(os.path.join(d, "pool_y.npy"))[tr]
    y_te = np.load(os.path.join(d, f"{pre_te}_y.npy"))[te]
    f = lambda pre, c: os.path.join(d, f"{pre}_{c.replace(':', '_')}_X.npy")
    rows, attr = [], []
    rec = lambda c, s: rows.append({"model": tag, "scheme": scheme, "held_out": held, "fold": k, "condition": c, **scores(y_te, s)})
    clf = fit_probe(np.asarray(np.load(f(pre_tr, "base"), mmap_mode="r")[tr], dtype=np.float32), y_tr)
    Xb = X_load(f(pre_te, "base"), te)
    rec("base", clf.decision_function(Xb))
    if attribution:
        w = clf.coef_.ravel(); D = len(w) // len(SLOT_ORDER)
        for j, m in enumerate(SLOT_ORDER):
            c = Xb[:, j * D:(j + 1) * D] @ w[j * D:(j + 1) * D]
            attr.append({"model": tag, "scheme": scheme, "held_out": held, "fold": k, "modality": m,
                         "c_in": float(c[y_te].mean()) if y_te.any() else np.nan, "c_off": float(c[~y_te].mean()),
                         "abs_c": float(np.abs(c).mean())})
    del Xb
    for c in [c for c in conds if c.startswith("loo:")]:
        rec(c, clf.decision_function(X_load(f(pre_te, c), te)))
    for c in [c for c in conds if c == "pos" or (c.startswith("loi:") and scheme != "stratified")]:
        clf_c = fit_probe(np.asarray(np.load(f(pre_tr, c), mmap_mode="r")[tr], dtype=np.float32), y_tr)
        rec(c, clf_c.decision_function(X_load(f(pre_te, c), te)))
    return rows, attr


def summarise(df, n_boot=1000):
    out = []
    for (tag, scheme), g in df.groupby(["model", "scheme"], sort=False):
        for metric in ["auroc", "auprc", "macro_f1"]:
            piv = g.pivot_table(index="fold", columns="condition", values=metric)
            prev = g[g.condition == "base"].set_index("fold")["prevalence"]
            for c in piv.columns:
                v = piv[c].values
                r = {"model": tag, "scheme": scheme, "metric": metric, "condition": c, "n_folds": int(np.isfinite(v).sum()),
                     "mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "prevalence_mean": float(prev.mean())}
                if metric == "auprc":
                    m_, lo, hi = bootstrap_ci(v / prev.reindex(piv.index).values, n_boot=n_boot, seed=PROBE_SEED)
                    r.update(lift_mean=m_, lift_ci_low=lo, lift_ci_high=hi)        # AUPRC / prevalence
                ref = "base" if c.startswith("loo:") or c == "pos" else ("pos" if c.startswith("loi:") else None)
                if ref and ref in piv.columns:
                    dd = (piv[ref].values - v) if ref == "base" else (v - piv[ref].values)
                    m_, lo, hi = bootstrap_ci(dd, n_boot=n_boot, seed=PROBE_SEED)
                    r.update(diff_vs=ref, diff_mean=m_, diff_ci_low=lo, diff_ci_high=hi)   # base-c (loo, pos) or c-pos (loi)
                out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--n_jobs", type=int, default=12)
    ap.add_argument("--strat_folds", type=int, default=5, help="first n folds of the 5x10 repeated stratified CV")
    ap.add_argument("--out_dir", default=os.path.join(RESULTS_DIR, "expL"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True); t0 = time.time()
    jobs = []
    for tag in args.models:
        emb, meta_dir, held = MODELS[tag]
        d = os.path.join(EMB, emb)
        tok = pd.read_csv(os.path.join(RESULTS_DIR, meta_dir, "token_metadata.csv.gz"))
        y = np.load(os.path.join(d, "pool_y.npy"))
        assert np.array_equal(tok["label"].values.astype(bool), y), f"{tag}: token metadata and cached labels differ"
        has_pos = os.path.exists(os.path.join(d, "pool_pos_X.npy"))
        conds = ["base"] + (["pos"] if has_pos else [])
        if tag == "paper":
            conds += [f"loo:{m}" for m in IMAGE_MODALITIES] + [f"loi:{m}" for m in IMAGE_MODALITIES]
        for scheme in ["stratified", "loco"]:
            folds = make_folds(scheme, tok, y)
            if scheme == "stratified":
                folds = folds[:args.strat_folds]
            for k, (h, tr, te) in enumerate(folds):
                jobs.append((tag, scheme, h, k, tr, te, d, conds, tag == "paper"))
        n_te = len(np.load(os.path.join(d, "heldout_y.npy")))
        jobs.append((tag, "heldout", held, 0, np.arange(len(y)), np.arange(n_te), d, conds, tag == "paper"))
    print(f"{len(jobs)} folds", flush=True)
    res = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(delayed(run_fold)(*j) for j in jobs)
    df = pd.DataFrame([r for rows, _ in res for r in rows]); at = pd.DataFrame([a for _, al in res for a in al])
    df.to_csv(os.path.join(args.out_dir, "probe_auc.csv"), index=False)
    at.to_csv(os.path.join(args.out_dir, "probe_slot_attribution.csv"), index=False)
    summ = summarise(df); summ.to_csv(os.path.join(args.out_dir, "auc_summary.csv"), index=False)
    save_json(run_metadata(PROBE_SEED, vars(args), extra={
        "probe": "fit_probe of common.py (l2-normalised, class-balanced L2 logistic regression); decision_function scored",
        "folds": f"stratified = first {args.strat_folds} folds of RepeatedStratifiedKFold(5,10,seed 42); loco = 7 complexes; heldout = never-seen complex",
        "lift": "AUPRC / positive ratio of the test fold; bootstrap CI over folds",
        "attribution": "c_m = w_m . x_m of the base probe on l2-normalised test embeddings; slot order sorted(PAPER_MODALITIES)",
        "elapsed_min": (time.time() - t0) / 60}), os.path.join(args.out_dir, "metadata.json"))
    s = summ[(summ.condition.isin(["base", "pos"])) & (summ.metric != "macro_f1")]
    print(s.pivot_table(index=["model", "condition"], columns=["scheme", "metric"], values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
