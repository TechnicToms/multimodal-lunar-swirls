"""Task B: attention (final decoder cross-attention) and RSA on verified normalised inputs, Rumfold-T, stride 64.
Reuses the functions of exp4_attention_analysis.py / exp6_rsa.py; data via experiment_utils.get_dataloader (normalised)."""
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch, tqdm
from common import RESULTS_DIR, run_metadata, save_json, seed_everything
from experiment_utils import load_pretrained_model, get_dataloader, tc
from exp4_attention_analysis import get_attention_maps
import types
if 'seaborn' not in sys.modules:
    sys.modules['seaborn'] = types.ModuleType('seaborn')   # exp6_rsa imports seaborn only for its png heatmap
from exp6_rsa import extract_modality_latents, compute_rsa_matrix

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
seed_everything(42)
model = load_pretrained_model(device=dev)
phys = [m for m in model.modality_info if m not in ['pos', 'swirl-mask']]
srcs = phys + ['pos']

# ---- attention (exp4 protocol: 100 test patches, batch 1, un-shuffled test loader = first 100 Rumfold-T tiles) ----
out4 = os.path.join(RESULTS_DIR, "exp4"); os.makedirs(out4, exist_ok=True)
loader = get_dataloader(srcs, batch_size=1, split='test')
raw = pd.DataFrame(0.0, index=phys, columns=srcs)
n = 0
for batch in tqdm.tqdm(loader, total=100, desc="attention"):
    if n >= 100: break
    for t in phys:
        s_mods = [m for m in srcs if m != t]
        attn, enc_mask, dec_mask = get_attention_maps(model, batch, t, s_mods)
        for s in s_mods:
            idx = (enc_mask == model.modality_info[s]['id'])
            if idx.any():
                raw.loc[t, s] += attn[:, idx].sum(dim=1).mean().item()
    n += 1
raw = raw / n                                   # mean attention mass per target token, averaged over heads and patches
raw.to_csv(os.path.join(out4, "attention_matrix_raw.csv"), index_label="target")
norm = raw.div(raw.sum(axis=1) + 1e-9, axis=0)
norm.to_csv(os.path.join(out4, "attention_matrix.csv"), index_label="target")
rec = pd.DataFrame({"source": srcs, "mass_received_rownorm": norm.sum(axis=0).values, "mass_received_raw": raw.sum(axis=0).values,
                    "mean_received_rownorm": norm.sum(axis=0).values / (len(phys) - 1 + (1 if False else 0))})
rec.loc[rec.source == 'pos', "mean_received_rownorm"] = norm['pos'].sum() / len(phys)
rec["mean_received_rownorm"] = [norm[s].sum() / (len(phys) - (1 if s != 'pos' else 0)) for s in srcs]
rec.to_csv(os.path.join(out4, "attention_received.csv"), index=False)
largest = norm.stack().idxmax()
save_json(run_metadata(42, {"n_patches": n, "split": "test (Rumfold-T)", "stride": 64, "protocol": "exp4_attention_analysis.get_attention_maps: target fully masked, other modalities fully visible, final decoder cross-attention, mean over heads, sum over source tokens, mean over target tokens"},
                       extra={"largest_entry": {"target": largest[0], "source": largest[1], "value": float(norm.stack().max())}}), os.path.join(out4, "metadata.json"))
print("largest attention entry:", largest, float(norm.stack().max()))

# ---- RSA (exp6 protocol: 1000 test patches, batch 8, all modalities visible, per-sample mean token, l2-normalised) ----
out6 = os.path.join(RESULTS_DIR, "exp6"); os.makedirs(out6, exist_ok=True)
loader = get_dataloader(srcs, batch_size=8, split='test')
lat = extract_modality_latents(model, loader, dev, max_samples=1000)
res = {}
for method in ["cosine", "pearson"]:
    M, mods = compute_rsa_matrix(lat, similarity_method=method)
    df = pd.DataFrame(M, index=mods, columns=mods)
    df.to_csv(os.path.join(out6, f"rsa_{method}.csv"), index_label="modality")
    res[method] = {"pos_vs_physical": {m: float(df.loc['pos', m]) for m in mods if m != 'pos'}}
save_json(run_metadata(42, {"n_patches": 1000, "split": "test (Rumfold-T)", "stride": 64, "protocol": "exp6_rsa.extract_modality_latents / compute_rsa_matrix"}, extra=res), os.path.join(out6, "metadata.json"))
print(json.dumps(res, indent=1))
