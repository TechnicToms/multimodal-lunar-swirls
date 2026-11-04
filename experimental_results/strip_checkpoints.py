"""Write release checkpoints without the frozen Cosmos tokenizer weights (which make every mae.ckpt ~6 GB).
The stripped files contain encoder / decoder / embeddings / merger weights + hparams and load with
experimental_results/experiment_utils.load_pretraining_state (which never reads tokenizer keys)."""
import os, sys, torch, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from common import REVISION_DIR, PAPER_TB_PATH, STAGE1_TB_PATH
out = os.path.join(REVISION_DIR, "release_checkpoints"); os.makedirs(out, exist_ok=True)
runs = {"paper_model_stage2_pos-v2": PAPER_TB_PATH, "paper_model_stage1_11mod": STAGE1_TB_PATH}
runs.update({r: os.path.join(REVISION_DIR, "runs", r) for r in sorted(os.listdir(os.path.join(REVISION_DIR, "runs")))})
info = {}
for name, d in runs.items():
    ck = torch.load(os.path.join(d, "checkpoints", "mae.ckpt"), map_location="cpu", mmap=True, weights_only=False)
    sd = {k: v.clone() for k, v in ck["state_dict"].items() if not k.startswith("tokenizers.")}
    slim = {"state_dict": sd, "epoch": ck.get("epoch"), "global_step": ck.get("global_step"), "hyper_parameters": ck.get("hyper_parameters"),
            "pytorch-lightning_version": ck.get("pytorch-lightning_version"), "note": "frozen Cosmos tokenizer weights removed; load tokenizers from .tokenizerCosmos8px"}
    p = os.path.join(out, f"{name}.ckpt"); torch.save(slim, p)
    info[name] = {"path": p, "size_MB": round(os.path.getsize(p) / 1e6, 1), "original_size_GB": round(os.path.getsize(os.path.join(d, "checkpoints", "mae.ckpt")) / 1e9, 2),
                  "global_step": ck.get("global_step"), "n_params": int(sum(v.numel() for v in sd.values()))}
    print(name, info[name], flush=True)
json.dump(info, open(os.path.join(out, "index.json"), "w"), indent=2)
