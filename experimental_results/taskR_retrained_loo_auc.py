"""Task R: LOCO LOO drops in AUROC for the three models trained from scratch (full_mae_scratch, run A, run B), for the
checkpoint-specificity check of the paper model's LOO ranking.  Output: revision_results/expR/loo_auc.csv, summary.csv"""
import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from common import RESULTS_DIR, REVISION_DIR, IMAGE_MODALITIES, fit_probe, l2n, bootstrap_ci, PROBE_SEED
from exp1_loco_probe import make_folds
from taskL_threshold_free import MODELS

OUT = os.path.join(RESULTS_DIR, "expR"); os.makedirs(OUT, exist_ok=True)


def fold(tag, d, h, tr, te, y):
    X = lambda c, i: np.asarray(np.load(os.path.join(d, f"pool_{c}_X.npy"), mmap_mode="r")[i], dtype=np.float32)
    clf = fit_probe(X("base", tr), y[tr]); ab = roc_auc_score(y[te], clf.decision_function(l2n(X("base", te))))
    return [{"model": tag, "held_out": h, "modality": m, "auroc_base": ab,
             "drop": ab - roc_auc_score(y[te], clf.decision_function(l2n(X(f"loo_{m}", te)))) } for m in IMAGE_MODALITIES]


jobs = []
for tag in ["full_mae_scratch", "runA_scratch", "runB_scratch"]:
    emb, meta, _ = MODELS[tag]; d = os.path.join(REVISION_DIR, "embeddings", emb)
    if not os.path.exists(os.path.join(d, "pool_loo_plagioclase_X.npy")):
        print("no LOO embeddings for", tag); continue
    tok = pd.read_csv(os.path.join(RESULTS_DIR, meta, "token_metadata.csv.gz")); y = np.load(os.path.join(d, "pool_y.npy")).astype(bool)
    jobs += [delayed(fold)(tag, d, h, tr, te, y) for h, tr, te in make_folds("loco", tok, y)]
R = pd.DataFrame([r for rr in Parallel(n_jobs=12, backend="loky")(jobs) for r in rr]); R.to_csv(os.path.join(OUT, "loo_auc.csv"), index=False)
S = []
for (t, m), g in R.groupby(["model", "modality"]):
    mu, lo, hi = bootstrap_ci(g["drop"].values, seed=PROBE_SEED); S.append({"model": t, "modality": m, "drop": mu, "ci_low": lo, "ci_high": hi})
S = pd.DataFrame(S); S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
print(S.pivot_table(index="modality", columns="model", values="drop").round(3).to_string())
print(S[S.modality.isin(["plagioclase", "pyroxene"])].round(3).to_string(index=False))
