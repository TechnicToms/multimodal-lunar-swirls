"""Build revision_results/exp3/summary.csv (one row per model) from the per-model outputs."""
import os, sys, json, glob
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from common import RESULTS_DIR

MODELS = ["paper_full_mae", "full_mae_scratch", "single_wac", "single_plagioclase", "nonmasked_mae", "cnn"]


def f1_of(summ, scheme, cond):
    r = summ[(summ.scheme == scheme) & (summ.condition == cond)]
    return (float(r.macro_f1_mean.iloc[0]), float(r.macro_f1_std.iloc[0])) if len(r) else (np.nan, np.nan)


def main():
    rows = []
    for m in MODELS:
        d = os.path.join(RESULTS_DIR, "exp3", m)
        if not os.path.isdir(d):
            continue
        row = {"model": m}
        cfg_p = os.path.join(d, "config.json")
        if os.path.exists(cfg_p):
            cfg = json.load(open(cfg_p))
            hp = cfg.get("hparams", {})
            row.update({"params_encoder": cfg.get("params_encoder"), "params_trainable": cfg.get("params_trainable"),
                        "optimizer_steps": cfg.get("global_step"), "epochs": cfg.get("epoch"), "wall_clock_hours": cfg.get("wall_clock_hours"),
                        "visible_token_fraction": hp.get("visible_token_fraction", hp.get("visible_fraction")),
                        "masking_ratio": None if hp.get("visible_token_fraction", hp.get("visible_fraction")) is None else 1 - hp.get("visible_token_fraction", hp.get("visible_fraction")),
                        "modalities": "+".join(hp.get("used_modalities", [])), "init": hp.get("init", cfg.get("args", {}).get("init"))})
        sp = os.path.join(d, "loco_summary.csv")
        if os.path.exists(sp):
            s = pd.read_csv(sp)
            for scheme in ["stratified", "loco", "heldout"]:
                for cond in ["base", "pos"]:
                    mu, sd = f1_of(s, scheme, cond)
                    row[f"P_{cond}_{scheme}"] = mu
                    row[f"P_{cond}_{scheme}_std"] = sd
        rp = os.path.join(d, "recon_metrics.csv")
        if os.path.exists(rp):
            r = pd.read_csv(rp)
            for mode, g in r[r.ssim.notna()].groupby("mode"):
                row[f"mean_ssim_{mode}"] = float(g.ssim.mean()); row[f"mean_psnr_{mode}"] = float(g.psnr.mean())
        cp = os.path.join(d, "coupling_contrasts.csv")
        if os.path.exists(cp):
            c = pd.read_csv(cp)
            c = c[c.metric == "deviation"]
            for _, rr in c.iterrows():
                row[f"delta_{rr.target}|{rr.group}|{rr.variant}"] = rr.delta
                row[f"delta_{rr.target}|{rr.group}|{rr.variant}_ci"] = f"[{rr.ci_low:.4f},{rr.ci_high:.4f}]"
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "exp3", "summary.csv"), index=False)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
