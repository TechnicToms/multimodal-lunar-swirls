"""Task H: export figure data (.npy + .json index) with lon/lat per patch.
  H1 site deviation maps (three representative sites, loo m3_derived, all targets) + swirl mask + full loss
  H2 per-complex coupling maps for the wac target
  H3 probe boundary maps (success / failure site of the LOCO base probe)  [needs Task E output]
  H4 held-out full-input error maps (Rumfold-T paper ckpt, Reiner Gamma run A, Mare Ingenii run B)
"""
import os, sys, json, argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import RESULTS_DIR, COMPLEXES, run_metadata, save_json

FD = os.path.join(RESULTS_DIR, "figdata")
TARGETS = ["wac", "brightness_temperature", "sc-pol"]


def patch_lonlat(tile):
    """(16,16,2) lon/lat of patch centres for one grid.json tile entry."""
    rows = np.arange(16); cols = np.arange(16)
    lon = tile["long_range"][0] + (tile["x0"] + cols * 8 + 4) / 300.0
    lat = tile["lat_range"][1] - (tile["y0"] + rows * 8 + 4) / 300.0
    return np.stack(np.meshgrid(lon, lat, indexing='xy'), axis=-1)      # [row, col, (lon, lat)]


def site_block(src, complex_key, site, keys):
    dev = os.path.join(RESULTS_DIR, src, "deviation_maps")
    tiles = pd.DataFrame(json.load(open(os.path.join(dev, "grid.json")))["tiles"])
    sel = ((tiles.complex == complex_key) & (tiles.site == site)).values
    out = {"tiles": tiles[sel].to_dict(orient="records"), "swirl_mask": np.load(os.path.join(dev, "patch_swirl_mask.npy"))[sel],
           "lonlat": np.stack([patch_lonlat(t) for t in tiles[sel].to_dict(orient="records")])}
    for k in keys:
        out[k] = np.load(os.path.join(dev, f"{k}.npy"))[sel]
    return out


def dump(block, folder, note):
    os.makedirs(folder, exist_ok=True)
    index = {"note": note, "arrays": {}, "tiles": block.pop("tiles")}
    for k, v in block.items():
        np.save(os.path.join(folder, f"{k}.npy"), v); index["arrays"][k] = list(v.shape)
    save_json(index, os.path.join(folder, "index.json"))


def h1_h2_h4():
    src = "exp3/paper_full_mae_allcomplexes"
    keys = [f"{t}_m3_derived_loo_deviation" for t in TARGETS] + [f"{t}_full_loss" for t in TARGETS]
    tiles = pd.DataFrame(json.load(open(os.path.join(RESULTS_DIR, src, "deviation_maps", "grid.json")))["tiles"])
    pm = np.load(os.path.join(RESULTS_DIR, src, "deviation_maps", "patch_swirl_mask.npy"))
    # representative site = site with the most in-swirl patches in each complex
    tiles["n_in"] = pm.reshape(len(pm), -1).sum(1)
    for ck in ["rainer-gamma", "swirl-mare-ingenii", "swirl-rumfold-t"]:
        site = tiles[tiles.complex == ck].groupby("site").n_in.sum().idxmax()
        dump(site_block(src, ck, site, keys), os.path.join(FD, "H1_site_deviation_maps", f"{ck}_{site}"),
             f"paper checkpoint, normalised inputs; loo m3_derived deviation per patch (nats) for wac/bt/sc-pol, full-input loss, swirl mask; lonlat[tile,row,col,(lon,lat)]")
    # H2: per-complex wac maps (all sites of each complex)
    for ck in COMPLEXES:
        sel = (tiles.complex == ck).values
        blk = {"tiles": tiles[sel].drop(columns="n_in").to_dict(orient="records"), "swirl_mask": pm[sel],
               "lonlat": np.stack([patch_lonlat(t) for t in tiles[sel].to_dict(orient="records")])}
        for g in ["m3_derived", "radar", "phys_thermal"]:
            for v in ["loo", "loi"]:
                blk[f"wac_{g}_{v}_deviation"] = np.load(os.path.join(RESULTS_DIR, src, "deviation_maps", f"wac_{g}_{v}_deviation.npy"))[sel]
        blk["wac_full_loss"] = np.load(os.path.join(RESULTS_DIR, src, "deviation_maps", "wac_full_loss.npy"))[sel]
        dump(blk, os.path.join(FD, "H2_complex_wac_coupling_maps", ck), "paper checkpoint; wac target; deviation maps per group/variant for every tile of the complex")
    # H4: held-out full-input loss maps
    for name, s, ck in [("rumfold-t_paper_ckpt", "exp3/paper_full_mae", "swirl-rumfold-t"), ("reiner-gamma_runA", "exp2/runA_heldout_rainer-gamma", "rainer-gamma"),
                        ("mare-ingenii_runB", "exp2/runB_heldout_mare-ingenii", "swirl-mare-ingenii")]:
        d = os.path.join(RESULTS_DIR, s, "deviation_maps")
        tl = pd.DataFrame(json.load(open(os.path.join(d, "grid.json")))["tiles"])
        blk = {"tiles": tl.to_dict(orient="records"), "swirl_mask": np.load(os.path.join(d, "patch_swirl_mask.npy")),
               "lonlat": np.stack([patch_lonlat(t) for t in tl.to_dict(orient="records")])}
        for t in TARGETS:
            blk[f"{t}_full_loss"] = np.load(os.path.join(d, f"{t}_full_loss.npy"))
        dump(blk, os.path.join(FD, "H4_heldout_error_maps", name), f"full-input per-patch token cross-entropy (nats) on the held-out complex {ck}")


def h3():
    src = os.path.join(FD, "probe_maps_source")
    ps = pd.read_csv(os.path.join(RESULTS_DIR, "exp7", "loco_per_site_f1.csv"), dtype={"site": str}).dropna()
    tok = pd.read_csv(os.path.join(src, "token_metadata.csv.gz"), dtype={"site": str})
    pr = np.load(os.path.join(src, "loco_token_probabilities.npz"))
    ps = ps[ps.n_pos >= 256]                       # sites with at least one tile worth of positive tokens
    best, worst = ps.loc[ps.macro_f1.idxmax()], ps.loc[ps.macro_f1.idxmin()]
    for tag, r in [("success", best), ("failure", worst)]:
        sel = (tok.site == r.site).values
        t = tok[sel]
        tiles = t.groupby("tile_idx").first()[["complex", "site", "x0", "y0"]].reset_index()
        n = len(tiles)
        blk = {"tiles": tiles.to_dict(orient="records"), "label": pr["label"][sel].reshape(n, 16, 16).astype(bool)}
        for k in ["base", "loo_plagioclase", "loo_wac"]:
            blk[f"prob_{k}"] = pr[k][sel].reshape(n, 16, 16)
        dump(blk, os.path.join(FD, "H3_probe_boundary_maps", f"{tag}_{r.complex}_{r.site}"),
             f"LOCO base probe (held-out complex {r.complex}), per-token P(in-swirl); site macro-F1={r.macro_f1:.3f}; x0,y0 = tile origin in site pixels (lon/lat via site lat/long ranges in exp1 metadata)")
    ps.to_csv(os.path.join(FD, "H3_probe_boundary_maps", "per_site_f1_used.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="*", default=["124"]); a = ap.parse_args()
    os.makedirs(FD, exist_ok=True)
    if "124" in a.parts: h1_h2_h4()
    if "3" in a.parts: h3()
    save_json(run_metadata(42, vars(a)), os.path.join(FD, "metadata.json"))
    print("done", a.parts)
