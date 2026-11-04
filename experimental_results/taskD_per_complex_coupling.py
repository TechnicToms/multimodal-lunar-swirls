"""Task D: per-complex coupling contrasts from the saved deviation maps (CPU)."""
import os, sys, json, glob
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import RESULTS_DIR, COMPLEXES, bootstrap_contrast, run_metadata, save_json

SOURCES = {"paper_full_mae": "exp3/paper_full_mae_allcomplexes", "runA_scratch": "exp2/runA_heldout_rainer-gamma",
           "runB_scratch": "exp2/runB_heldout_mare-ingenii", "full_mae_scratch": "exp3/full_mae_scratch"}


def analyse(model, src, out_dir):
    dev = os.path.join(RESULTS_DIR, src, "deviation_maps")
    grid = json.load(open(os.path.join(dev, "grid.json")))
    tiles = pd.DataFrame(grid["tiles"])
    pm = np.load(os.path.join(dev, "patch_swirl_mask.npy"))
    rows = []
    for f in sorted(glob.glob(os.path.join(dev, "*_deviation.npy")) + glob.glob(os.path.join(dev, "*_kl_div.npy"))):
        name = os.path.basename(f)[:-4]
        metric = "deviation" if name.endswith("_deviation") else "kl_div"
        stem = name[:-(len(metric) + 1)]
        variant = stem[-3:]; stem = stem[:-4]
        target = next(t for t in ["brightness_temperature", "sc-pol", "wac"] if stem.startswith(t + "_"))
        group = stem[len(target) + 1:]
        arr = np.load(f)
        for ck in list(dict.fromkeys(tiles["complex"])) + ["ALL"]:
            sel = np.ones(len(tiles), bool) if ck == "ALL" else (tiles["complex"] == ck).values
            a, m = arr[sel].reshape(-1), pm[sel].reshape(-1)
            if m.sum() == 0:
                continue
            d, lo, hi = bootstrap_contrast(a[m], a[~m], n_boot=1000, seed=42)
            rows.append({"model": model, "complex": ck, "target": target, "group": group, "variant": variant, "metric": metric,
                         "delta": d, "ci_low": lo, "ci_high": hi, "ci_half_width": (hi - lo) / 2, "mean_in": float(a[m].mean()),
                         "mean_off": float(a[~m].mean()), "n_in": int(m.sum()), "n_off": int((~m).sum()), "n_tiles": int(sel.sum())})
    df = pd.DataFrame(rows)
    df["sign"] = np.where(df.ci_low > 0, "+", np.where(df.ci_high < 0, "-", "0"))
    return df


def main():
    out = os.path.join(RESULTS_DIR, "exp9b"); os.makedirs(out, exist_ok=True)
    all_df = pd.concat([analyse(m, s, out) for m, s in SOURCES.items()], ignore_index=True)
    all_df.to_csv(os.path.join(out, "per_complex_coupling.csv"), index=False)
    # sign table for the paper checkpoint
    p = all_df[all_df.model == "paper_full_mae"]
    cks = [c for c in COMPLEXES if c in set(p.complex)]
    rows = []
    for (t, g, v, met), gg in p.groupby(["target", "group", "variant", "metric"]):
        pooled = gg[gg.complex == "ALL"].iloc[0]
        r = {"target": t, "group": g, "variant": v, "metric": met, "pooled_delta": pooled.delta, "pooled_ci_low": pooled.ci_low,
             "pooled_ci_high": pooled.ci_high, "pooled_ci_half_width": pooled.ci_half_width, "pooled_sign": pooled.sign}
        for ck in cks:
            r[ck] = gg[gg.complex == ck].sign.iloc[0] if (gg.complex == ck).any() else ""
        r["n_consistent"] = sum(1 for ck in cks if r[ck] == pooled.sign and pooled.sign != "0")
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "sign_table.csv"), index=False)
    save_json(run_metadata(42, {"sources": SOURCES}, extra={"note": "ALL = pooled over the complexes present in the source; held-out models have only their held-out complex"}), os.path.join(out, "metadata.json"))
    st = pd.DataFrame(rows)
    print(st[(st.metric == "deviation")][["target", "group", "variant", "pooled_delta", "pooled_ci_half_width", "pooled_sign"] + cks + ["n_consistent"]].to_string(index=False))


if __name__ == "__main__":
    main()
