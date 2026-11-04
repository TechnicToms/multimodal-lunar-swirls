"""Task F: Pearson correlation between the 11 normalised image modalities on the probe-pool training tiles (pixel level
and 8x8-token-mean level)."""
import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from common import COMPLEXES, PAPER_TEST_COMPLEX, RESULTS_DIR, IMAGE_MODALITIES, PAPER_MODALITIES, reproduce_paper_split, run_metadata, save_json
from exp1_loco_probe import build_pool

train_complexes = [c for c in COMPLEXES if c != PAPER_TEST_COMPLEX]
full_ds, _ = build_pool(train_complexes, PAPER_MODALITIES, stride=64)
tr, _ = reproduce_paper_split([len(d) for d in full_ds.datasets])
pool = Subset(full_ds, np.sort(tr).tolist())
loader = DataLoader(pool, batch_size=32, shuffle=False, num_workers=8)
M = len(IMAGE_MODALITIES)
acc = {k: {"n": 0, "s": np.zeros(M), "ss": np.zeros((M, M))} for k in ["pixel", "token"]}
for batch in loader:
    x = torch.cat([batch[m]['tensor'].float() for m in IMAGE_MODALITIES], dim=1)        # (B, M, 128, 128)
    tok = x.unfold(2, 8, 8).unfold(3, 8, 8).mean(dim=(-1, -2))                              # (B, M, 16, 16)
    for k, t in [("pixel", x), ("token", tok)]:
        v = t.permute(1, 0, 2, 3).reshape(M, -1).double().numpy()
        acc[k]["n"] += v.shape[1]; acc[k]["s"] += v.sum(1); acc[k]["ss"] += v @ v.T
out = os.path.join(RESULTS_DIR, "exp6"); os.makedirs(out, exist_ok=True)
for k, a in acc.items():
    mean = a["s"] / a["n"]; cov = a["ss"] / a["n"] - np.outer(mean, mean); sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    pd.DataFrame(corr, index=IMAGE_MODALITIES, columns=IMAGE_MODALITIES).to_csv(os.path.join(out, f"input_correlation_{k}.csv"), index_label="modality")
    print(k, a["n"]); print(pd.DataFrame(corr, index=IMAGE_MODALITIES, columns=IMAGE_MODALITIES).round(2).to_string())
save_json(run_metadata(42, {"pool": "probe pool (train complexes, stride 64, 90 % split)", "n_tiles": len(pool), "n_pixel": acc["pixel"]["n"], "n_token": acc["token"]["n"],
                            "inputs": "normalised tiles (transformation_dict), pixel values and 8x8 token means"}), os.path.join(out, "input_correlation_metadata.json"))
