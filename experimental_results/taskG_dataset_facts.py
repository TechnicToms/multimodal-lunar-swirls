"""Task G: dataset facts (sites, tile counts at stride 16 / 64, positive ratios at token / pixel / tile level)."""
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from common import (COMPLEXES, DATA_DIR, RESULTS_DIR, IMAGE_MODALITIES, PAPER_TEST_COMPLEX, build_site_dataset, swirl_mask_of_site,
                    token_labels_from_mask, reproduce_paper_split, run_metadata, save_json, PATCH)


def site_stats(ck, sid):
    out = {"site_folder": f"{ck}/{sid}", "complex": ck, "complex_label": COMPLEXES[ck]['label']}
    mask = swirl_mask_of_site(ck, sid)
    out["site_px_h"], out["site_px_w"] = mask.shape
    out["site_pixel_pos_ratio"] = float(mask.float().mean())
    for stride in [16, 64]:
        ds = build_site_dataset(ck, sid, IMAGE_MODALITIES, stride=stride, with_mask=False, with_transform=False)
        pts = ds.points.numpy()
        n = len(pts)
        tok_pos = pix_pos = tiles_any = tiles_major = 0
        tok_total = n * 256
        tok_in_swirl_tiles = pos_in_swirl_tiles = 0
        for x0, y0 in pts:
            t = mask[y0:y0 + 128, x0:x0 + 128]
            lab = token_labels_from_mask(t.float())[0]
            tp = int(lab.sum()); tok_pos += tp
            pp = float(t.float().mean()); pix_pos += pp
            if t.any():
                tiles_any += 1; tok_in_swirl_tiles += 256; pos_in_swirl_tiles += tp
            if pp > 0.5:
                tiles_major += 1
        out[f"n_tiles_stride{stride}"] = n
        out[f"pos_ratio_token_stride{stride}"] = tok_pos / max(tok_total, 1)
        out[f"pos_ratio_pixel_stride{stride}"] = pix_pos / max(n, 1)
        out[f"tile_ratio_any_swirl_stride{stride}"] = tiles_any / max(n, 1)
        out[f"tile_ratio_majority_swirl_stride{stride}"] = tiles_major / max(n, 1)
        out[f"pos_ratio_token_within_swirl_tiles_stride{stride}"] = pos_in_swirl_tiles / max(tok_in_swirl_tiles, 1)
        out[f"n_pos_tokens_stride{stride}"] = tok_pos
    out["used_in_training"] = ck != PAPER_TEST_COMPLEX
    out["used_in_test"] = ck == PAPER_TEST_COMPLEX
    return out


def main():
    out = os.path.join(RESULTS_DIR, "taskG"); os.makedirs(out, exist_ok=True)
    # 1. folders on disk vs. registry
    folders = sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)) and not d.startswith('.'))
    disk = {}
    for f in folders:
        m3 = os.path.join(DATA_DIR, f, "m3")
        ids = sorted({d.replace("rainer_gamma_", "").replace("swirl_", "").replace("_normalisation", "") for d in os.listdir(m3)}) if os.path.isdir(m3) else []
        masks = sorted(os.listdir(os.path.join(DATA_DIR, f, "masks"))) if os.path.isdir(os.path.join(DATA_DIR, f, "masks")) else []
        disk[f] = {"m3_ids": ids, "mask_dirs": masks, "in_registry": f in COMPLEXES,
                   "registry_ids": COMPLEXES.get(f, {}).get("ids", []),
                   "ids_on_disk_not_in_registry": [i for i in ids if i not in COMPLEXES.get(f, {}).get("ids", [])]}
    rows = [site_stats(ck, sid) for ck in COMPLEXES for sid in COMPLEXES[ck]['ids']]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "site_list.csv"), index=False)
    # aggregate train / test
    agg = {}
    for role, sel in [("train", df.used_in_training), ("test_rumfold_t", df.used_in_test)]:
        g = df[sel]
        a = {"n_sites": int(len(g))}
        for s in [16, 64]:
            n = g[f"n_tiles_stride{s}"].sum()
            a[f"n_tiles_stride{s}"] = int(n)
            a[f"pos_ratio_token_stride{s}"] = float(g[f"n_pos_tokens_stride{s}"].sum() / (256 * n))
            a[f"pos_ratio_pixel_stride{s}"] = float((g[f"pos_ratio_pixel_stride{s}"] * g[f"n_tiles_stride{s}"]).sum() / n)
            a[f"tile_ratio_any_swirl_stride{s}"] = float((g[f"tile_ratio_any_swirl_stride{s}"] * g[f"n_tiles_stride{s}"]).sum() / n)
            a[f"tile_ratio_majority_swirl_stride{s}"] = float((g[f"tile_ratio_majority_swirl_stride{s}"] * g[f"n_tiles_stride{s}"]).sum() / n)
            a[f"pos_ratio_token_within_swirl_tiles_stride{s}"] = float((g[f"pos_ratio_token_within_swirl_tiles_stride{s}"] * g[f"tile_ratio_any_swirl_stride{s}"] * g[f"n_tiles_stride{s}"]).sum() / max((g[f"tile_ratio_any_swirl_stride{s}"] * g[f"n_tiles_stride{s}"]).sum(), 1))
        a["site_pixel_pos_ratio_mean"] = float(g.site_pixel_pos_ratio.mean())
        agg[role] = a
    n16 = df[df.used_in_training]["n_tiles_stride16"].sum()
    tr, va = reproduce_paper_split(df[df.used_in_training]["n_tiles_stride16"].tolist())
    agg["train"]["n_train_after_90_10_split_stride16"] = int(len(tr)); agg["train"]["n_val_stride16"] = int(len(va))
    per_complex = df.groupby("complex").agg(n_sites=("site_folder", "size"), n_tiles_16=("n_tiles_stride16", "sum"), n_tiles_64=("n_tiles_stride64", "sum"),
                                            pos16=("n_pos_tokens_stride16", "sum"), pos64=("n_pos_tokens_stride64", "sum")).reset_index()
    per_complex["pos_ratio_token_stride16"] = per_complex.pos16 / (256 * per_complex.n_tiles_16)
    per_complex["pos_ratio_token_stride64"] = per_complex.pos64 / (256 * per_complex.n_tiles_64)
    per_complex.to_csv(os.path.join(out, "per_complex_tiles.csv"), index=False)
    save_json({"disk_folders": disk, "aggregates": agg, **run_metadata(42, {})}, os.path.join(out, "dataset_facts.json"))
    print(json.dumps(agg, indent=1)); print(per_complex.to_string()); print(json.dumps({k: v["ids_on_disk_not_in_registry"] for k, v in disk.items()}, indent=1))


if __name__ == "__main__":
    main()
