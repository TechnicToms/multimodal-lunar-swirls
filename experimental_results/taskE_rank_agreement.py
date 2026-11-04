"""Task E step 2: agreement between modality-importance rankings (CPU, seconds).

Measures per modality (11 image modalities, 'pos' excluded where absent):
  loo_stratified / loo_loco : exp1 leave-one-out probe drop Delta_i = F1(base) - F1(loo:i) (delta_mean_paired, paper checkpoint)
  perm_stratified / perm_loco : exp7 permutation-importance drop (mean over seeds x folds)
  attention_received : exp4 attention mass received (row-normalised, averaged over queries)
  rsa_mean_similarity : exp6 mean RSA cosine similarity to the other modalities (off-diagonal mean)
"""
import os, sys, itertools
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
from common import RESULTS_DIR, run_metadata, save_json

R = RESULTS_DIR
loco = pd.read_csv(f"{R}/exp1/loco_summary.csv")
loco = loco[(loco.model == "paper") & loco.condition.str.startswith("loo:")].copy()
loco["modality"] = loco.condition.str[4:]
perm = pd.read_csv(f"{R}/exp7/permutation_importance.csv")
perm = perm[perm.held_out == "all"]
att = pd.read_csv(f"{R}/exp4/attention_received.csv").set_index("source")
rsa = pd.read_csv(f"{R}/exp6/rsa_cosine.csv").set_index("modality")
rsa_mean = pd.Series({m: rsa.loc[m].drop(m).mean() for m in rsa.index})

mods = sorted(perm.modality.unique())
tab = pd.DataFrame(index=mods)
tab["loo_stratified"] = loco[loco.scheme == "stratified"].set_index("modality").delta_mean_paired.reindex(mods)
tab["loo_loco"] = loco[loco.scheme == "loco"].set_index("modality").delta_mean_paired.reindex(mods)
tab["perm_stratified"] = perm[perm.scheme == "stratified"].set_index("modality")["drop"].reindex(mods)
tab["perm_loco"] = perm[perm.scheme == "loco"].set_index("modality")["drop"].reindex(mods)
tab["attention_received"] = att.mass_received_rownorm.reindex(mods)
tab["rsa_mean_similarity"] = rsa_mean.reindex(mods)
measures = list(tab.columns)
ranks = tab.rank(ascending=False)
ranks.columns = [f"rank_{c}" for c in measures]
cons = pd.concat([tab, ranks], axis=1)
cons["mean_rank"] = ranks.mean(axis=1)
cons["rank_std"] = ranks.std(axis=1)
cons["rank_range"] = ranks.max(axis=1) - ranks.min(axis=1)
cons.index.name = "modality"
cons.sort_values("mean_rank").to_csv(f"{R}/exp7/modality_consistency.csv")

rows = []
for a, b in itertools.combinations(measures, 2):
    x, y = tab[a].values, tab[b].values
    ok = ~(np.isnan(x) | np.isnan(y))
    rs, ps = spearmanr(x[ok], y[ok]); kt, pk = kendalltau(x[ok], y[ok])
    rows.append({"measure_a": a, "measure_b": b, "n": int(ok.sum()), "spearman_rho": rs, "spearman_p": ps, "kendall_tau": kt, "kendall_p": pk})
ra = pd.DataFrame(rows)
ra.to_csv(f"{R}/exp7/rank_agreement.csv", index=False)
print(cons.round(3).to_string()); print(ra.round(3).to_string())
save_json(run_metadata(42, {"measures": measures, "sources": ["exp1/loco_summary.csv", "exp7/permutation_importance.csv", "exp4/attention_received.csv", "exp6/rsa_cosine.csv"]},
          extra={"note": "all measures oriented so that larger = more important (LOO Delta_i is already a drop)"}), f"{R}/exp7/rank_agreement_metadata.json")
