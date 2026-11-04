"""Task M: completes the classical baselines requested by Reviewer 1 (XGBoost, MLP, PLS) and adds threshold-free metrics
(AUROC, AUPRC) for all classical models, including the PCA + LR and random forest of Task J.

Features, pool, labels and folds are those of Task J (per-token mean/std of the 11 standardised image modalities,
optionally + token lon/lat; Experiment-1 pool, stride 64).  Folds: first 5 folds of the 5x10 repeated stratified CV
(reference), LOCO (7), held-out Rumfold-T (1).
Models (all class-balanced):
  pca_lr  StandardScaler -> PCA(0.95) -> LogisticRegression(balanced)                (as Task J)
  rf      RandomForest(100 trees, depth 12, min_samples_leaf 20, balanced)           (as Task J)
  xgb     XGBoost hist, 400 trees, depth 6, lr 0.05, subsample/colsample 0.8, scale_pos_weight = n_neg / n_pos (GPU)
  mlp     StandardScaler -> MLP(64, 32), ReLU, Adam, early stopping, balanced sample weights
  pls     StandardScaler -> PLS (8 components, supervised projection) -> LogisticRegression(balanced)  (PLS-DA)
Outputs: revision_results/expM/{per_fold.csv, summary.csv, metadata.json}
"""
import os, sys, time, argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from common import RESULTS_DIR, REVISION_DIR, bootstrap_ci, run_metadata, save_json, PROBE_SEED
from exp1_loco_probe import make_folds

CACHE = os.path.join(REVISION_DIR, "embeddings", "classical")
COLS = {"stats": slice(0, 22), "stats+lonlat": slice(0, 24), "lonlat": slice(22, 24)}


def balanced_w(y):
    w = np.ones(len(y)); w[y] = 0.5 / y.mean(); w[~y] = 0.5 / (1 - y.mean()); return w


def fit_predict(kind, Xtr, ytr, Xte, seed, device):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    if kind == "pca_lr":
        from sklearn.decomposition import PCA
        m = make_pipeline(StandardScaler(), PCA(n_components=0.95, svd_solver="full", random_state=seed),
                          LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))
        m.fit(Xtr, ytr); return m.decision_function(Xte), m.predict(Xte)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20, class_weight="balanced", n_jobs=16, random_state=seed)
        m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]; return p, p > 0.5
    if kind == "xgb":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              tree_method="hist", device=device, scale_pos_weight=float((~ytr).sum() / ytr.sum()),
                              random_state=seed, n_jobs=8, eval_metric="logloss")
        m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]; return p, p > 0.5
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        sc = StandardScaler().fit(Xtr)
        m = MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=4096, learning_rate_init=1e-3, max_iter=50,
                          early_stopping=True, n_iter_no_change=5, random_state=seed)
        m.fit(sc.transform(Xtr), ytr, sample_weight=balanced_w(ytr))
        p = m.predict_proba(sc.transform(Xte))[:, 1]; return p, p > 0.5
    if kind == "pls":
        from sklearn.cross_decomposition import PLSRegression
        sc = StandardScaler().fit(Xtr)
        pls = PLSRegression(n_components=min(8, Xtr.shape[1]), scale=False).fit(sc.transform(Xtr), ytr.astype(float))
        lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed).fit(pls.transform(sc.transform(Xtr)), ytr)
        Z = pls.transform(sc.transform(Xte)); return lr.decision_function(Z), lr.predict(Z)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["xgb", "mlp", "pls", "pca_lr", "rf"])
    ap.add_argument("--features", nargs="*", default=["stats+lonlat", "lonlat", "stats"])
    ap.add_argument("--strat_folds", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_dir", default=os.path.join(RESULTS_DIR, "expM"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True); t0 = time.time()
    Xp = np.load(os.path.join(CACHE, "pool_X.npy")); yp = np.load(os.path.join(CACHE, "pool_y.npy")).astype(bool)
    Xh = np.load(os.path.join(CACHE, "heldout_X.npy")); yh = np.load(os.path.join(CACHE, "heldout_y.npy")).astype(bool)
    tok = pd.read_csv(os.path.join(RESULTS_DIR, "exp1", "token_metadata.csv.gz"))
    assert np.array_equal(tok.label.values.astype(bool), yp)
    folds = [("stratified", h, k, tr, te) for k, (h, tr, te) in enumerate(make_folds("stratified", tok, yp)[:args.strat_folds])]
    folds += [("loco", h, k, tr, te) for k, (h, tr, te) in enumerate(make_folds("loco", tok, yp))]
    folds += [("heldout", "swirl-rumfold-t", 0, np.arange(len(yp)), None)]
    out_csv = os.path.join(args.out_dir, "per_fold.csv")
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {(r["model"], r["features"], r["scheme"], r["fold"]) for r in rows}
    for kind in args.models:
        for fs in args.features:
            if kind in ("mlp", "pls", "rf", "pca_lr") and fs == "stats":
                continue                       # stats-only reported for xgb (the strongest learner) only
            for scheme, h, k, tr, te in folds:
                if (kind, fs, scheme, k) in done:
                    continue
                c = COLS[fs]; t1 = time.time()
                Xtr, ytr = Xp[tr][:, c], yp[tr]
                Xte, yte = (Xh[:, c], yh) if scheme == "heldout" else (Xp[te][:, c], yp[te])
                s, yhat = fit_predict(kind, Xtr, ytr, Xte, PROBE_SEED, args.device)
                rows.append({"model": kind, "features": fs, "scheme": scheme, "held_out": h, "fold": k,
                             "auroc": roc_auc_score(yte, s), "auprc": average_precision_score(yte, s), "prevalence": yte.mean(),
                             "macro_f1": f1_score(yte, yhat, average="macro"), "precision": precision_score(yte, yhat, zero_division=0),
                             "recall": recall_score(yte, yhat, zero_division=0), "fit_s": time.time() - t1})
                print(f"{kind:7s} {fs:13s} {scheme:10s} {h:22s} AUROC {rows[-1]['auroc']:.3f} AUPRC {rows[-1]['auprc']:.3f} "
                      f"(prev {rows[-1]['prevalence']:.3f}) F1 {rows[-1]['macro_f1']:.3f}  {time.time() - t1:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(out_csv, index=False)
    df = pd.DataFrame(rows); summ = []
    for (m, fs, sch), g in df.groupby(["model", "features", "scheme"], sort=False):
        r = {"model": m, "features": fs, "scheme": sch, "n_folds": len(g)}
        for met in ["auroc", "auprc", "macro_f1", "precision", "recall"]:
            r[f"{met}_mean"] = g[met].mean(); r[f"{met}_std"] = g[met].std(ddof=0)
        mu, lo, hi = bootstrap_ci((g.auprc / g.prevalence).values, seed=PROBE_SEED)
        r.update(lift_mean=mu, lift_ci_low=lo, lift_ci_high=hi, prevalence_mean=g.prevalence.mean())
        summ.append(r)
    S = pd.DataFrame(summ); S.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)
    save_json(run_metadata(PROBE_SEED, vars(args), extra={"features": "Task J cache (embeddings/classical)", "elapsed_min": (time.time() - t0) / 60}),
              os.path.join(args.out_dir, "metadata.json"))
    print(S.pivot_table(index=["model", "features"], columns="scheme", values=["auroc_mean", "auprc_mean", "macro_f1_mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
