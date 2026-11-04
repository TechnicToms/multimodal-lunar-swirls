"""Task O: completes the threshold-free probe metrics of Task L for the paper model (CPU).

  (a) LOI under the stratified protocol (first 5 folds), so that Figure 4 can show LOO and LOI under both protocols in AUROC;
  (b) permutation importance (Task E embeddings, 5 shuffles) scored by AUROC / AUPRC of the base probe, stratified (first 5
      folds) and LOCO (7 folds);
  (c) rank agreement between LOO drop, permutation drop (both AUROC), attention mass received and mean RSA similarity.
Outputs: revision_results/expO/{loi_stratified.csv, permutation_auc_raw.csv, permutation_auc.csv, rank_agreement.csv, consistency.csv}
"""
import os, sys, argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from common import RESULTS_DIR, REVISION_DIR, IMAGE_MODALITIES, fit_probe, l2n, bootstrap_ci, run_metadata, save_json, PROBE_SEED
from exp1_loco_probe import make_folds

D = os.path.join(REVISION_DIR, "embeddings", "paper"); DP = os.path.join(REVISION_DIR, "embeddings", "paper_perm")
OUT = os.path.join(RESULTS_DIR, "expO"); N_SEEDS = 5


def Xs(path, idx):
    return np.asarray(np.load(path, mmap_mode="r")[idx], dtype=np.float32)


def loi_fold(k, tr, te, y):
    rows = []
    for m in IMAGE_MODALITIES:
        p = os.path.join(D, f"pool_loi_{m}_X.npy")
        clf = fit_probe(Xs(p, tr), y[tr]); s = clf.decision_function(l2n(Xs(p, te)))
        rows.append({"scheme": "stratified", "fold": k, "condition": f"loi:{m}", "auroc": roc_auc_score(y[te], s), "auprc": average_precision_score(y[te], s)})
    return rows


def perm_fold(scheme, held, k, tr, te, y):
    clf = fit_probe(Xs(os.path.join(D, "pool_base_X.npy"), tr), y[tr])
    sb = clf.decision_function(l2n(Xs(os.path.join(D, "pool_base_X.npy"), te)))
    ab, pb = roc_auc_score(y[te], sb), average_precision_score(y[te], sb)
    rows = []
    for m in IMAGE_MODALITIES:
        for s in range(N_SEEDS):
            sp = clf.decision_function(l2n(Xs(os.path.join(DP, f"perm_{m}_s{s}_X.npy"), te)))
            rows.append({"scheme": scheme, "held_out": held, "fold": k, "modality": m, "seed": s, "auroc_base": ab, "auprc_base": pb,
                         "auroc_drop": ab - roc_auc_score(y[te], sp), "auprc_drop": pb - average_precision_score(y[te], sp)})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n_jobs", type=int, default=12); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    y = np.load(os.path.join(D, "pool_y.npy")).astype(bool)
    tok = pd.read_csv(os.path.join(RESULTS_DIR, "exp1", "token_metadata.csv.gz"))
    strat = make_folds("stratified", tok, y)[:5]; loco = make_folds("loco", tok, y)
    jobs = [delayed(loi_fold)(k, tr, te, y) for k, (h, tr, te) in enumerate(strat)]
    jobs += [delayed(perm_fold)("stratified", h, k, tr, te, y) for k, (h, tr, te) in enumerate(strat)]
    jobs += [delayed(perm_fold)("loco", h, k, tr, te, y) for k, (h, tr, te) in enumerate(loco)]
    res = Parallel(n_jobs=a.n_jobs, backend="loky", verbose=5)(jobs)
    loi = pd.DataFrame([r for rr in res[:5] for r in rr]); loi.to_csv(os.path.join(OUT, "loi_stratified.csv"), index=False)
    perm = pd.DataFrame([r for rr in res[5:] for r in rr]); perm.to_csv(os.path.join(OUT, "permutation_auc_raw.csv"), index=False)
    out = []
    for (sch, m), g in perm.groupby(["scheme", "modality"]):
        r = {"scheme": sch, "modality": m}
        for met in ["auroc_drop", "auprc_drop"]:
            mu, lo, hi = bootstrap_ci(g[met].values, seed=PROBE_SEED); r.update({met: mu, f"{met}_ci_low": lo, f"{met}_ci_high": hi})
        out.append(r)
    P = pd.DataFrame(out); P.to_csv(os.path.join(OUT, "permutation_auc.csv"), index=False)
    # (c) consistency table and rank agreement
    S = pd.read_csv(os.path.join(RESULTS_DIR, "expL", "auc_summary.csv")); S = S[(S.model == "paper") & (S.metric == "auroc")]
    att = pd.read_csv(os.path.join(RESULTS_DIR, "exp4", "attention_received.csv")).set_index("source")["mass_received_rownorm"]
    rsa = pd.read_csv(os.path.join(RESULTS_DIR, "exp6", "rsa_cosine.csv"), index_col=0)
    C = pd.DataFrame(index=IMAGE_MODALITIES)
    for sch in ["stratified", "loco"]:
        C[f"loo_{sch}"] = [float(S[(S.scheme == sch) & (S.condition == f"loo:{m}")].diff_mean.iloc[0]) for m in IMAGE_MODALITIES]
        C[f"perm_{sch}"] = [float(P[(P.scheme == sch) & (P.modality == m)].auroc_drop.iloc[0]) for m in IMAGE_MODALITIES]
    C["attention_received"] = att.reindex(IMAGE_MODALITIES).values
    C["rsa_mean"] = [float(rsa.loc[m, [c for c in IMAGE_MODALITIES if c != m]].mean()) for m in IMAGE_MODALITIES]
    C.to_csv(os.path.join(OUT, "consistency.csv"))
    rows = []
    cols = list(C.columns)
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            r, p = spearmanr(C[c1], C[c2]); rows.append({"a": c1, "b": c2, "spearman": r, "p": p})
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "rank_agreement.csv"), index=False)
    save_json(run_metadata(PROBE_SEED, vars(a), extra={"folds": "first 5 stratified folds, 7 LOCO folds", "perm": "Task E embeddings, 5 shuffles (seeds 1000-1004)",
                                                      "metric": "AUROC / AUPRC of the decision function of the base probe"}), os.path.join(OUT, "metadata.json"))
    print(loi.groupby("condition")[["auroc", "auprc"]].mean().round(3).to_string())
    print(P.round(4).to_string(index=False)); print(C.round(3).to_string()); print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
