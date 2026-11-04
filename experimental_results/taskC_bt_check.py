"""Task C: why does the normalised re-run give bt SSIM 0.79 / RMSE 93 K while the paper table says 0.9055 / 20.98 K?
Per-tile diagnostics of the cross-modal LOO reconstruction of brightness_temperature on Rumfold-T."""
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch, tqdm
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
from common import COMPLEXES, PAPER_TB_PATH, RESULTS_DIR, PAPER_MODALITIES, build_site_dataset, run_metadata, save_json
from experiment_utils import load_pretrained_model, tc
from exp7_recon_acc import denormalize_tensor

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
model = load_pretrained_model(device=dev)
mods = PAPER_MODALITIES
stats = torch.load("data/transformations/overall_statistics.pt", weights_only=True)
rows = []
dss = []
for sid in COMPLEXES['swirl-rumfold-t']['ids']:
    ds = build_site_dataset('swirl-rumfold-t', sid, mods, stride=64)
    dss.append((sid, ds))
d_range = 403.851 - 226.086
with torch.no_grad():
    for sid, ds in dss:
        raw_bt = ds.raw_data['brightness_temperature']
        loader = DataLoader(ds, batch_size=5, shuffle=False, num_workers=2)
        for bi, batch in enumerate(tqdm.tqdm(loader, desc=sid, leave=False)):
            bd = {m: {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in d.items()} for m, d in batch.items() if m in mods}
            res = model.predict_step(bd)
            pred = denormalize_tensor(res['brightness_temperature']['tensor'].float(), stats['brightness_temperature'])
            gt = denormalize_tensor(res['brightness_temperature']['gt_tensor'].float(), stats['brightness_temperature'])
            for i in range(gt.shape[0]):
                j = bi * 5 + i
                x0, y0 = int(ds.points[j][0]), int(ds.points[j][1])
                raw_tile = raw_bt[y0:y0 + 128, x0:x0 + 128]
                g, p = gt[i:i + 1], pred[i:i + 1]
                valid = (raw_tile != 0).to(dev)
                err = (p - g)[0, 0]
                ssim = StructuralSimilarityIndexMeasure(data_range=d_range).to(dev)(p, g).item()
                rows.append({"site": sid, "tile": j, "x0": x0, "y0": y0, "frac_zero_px": float((raw_tile == 0).float().mean()),
                             "gt_min": float(g.min()), "gt_max": float(g.max()), "gt_mean": float(g.mean()), "pred_mean": float(p.mean()),
                             "rmse_all": float(err.pow(2).mean().sqrt()), "rmse_valid": float(err[valid].pow(2).mean().sqrt()) if valid.any() else np.nan,
                             "rmse_invalid": float(err[~valid].pow(2).mean().sqrt()) if (~valid).any() else np.nan, "ssim": ssim,
                             "mae_all": float(err.abs().mean())})
df = pd.DataFrame(rows)
out = os.path.join(RESULTS_DIR, "taskC"); os.makedirs(out, exist_ok=True)
df.to_csv(os.path.join(out, "bt_per_tile.csv"), index=False)
mse_all = (df.rmse_all ** 2).mean(); 
summary = {
    "n_tiles": len(df), "dataset_rmse_all_px": float(np.sqrt(mse_all)), "dataset_psnr_all_px": float(10 * np.log10(d_range ** 2 / mse_all)),
    "mean_tile_ssim": float(df.ssim.mean()), "median_tile_rmse": float(df.rmse_all.median()),
    "frac_tiles_with_zero_px": float((df.frac_zero_px > 0).mean()), "mean_frac_zero_px": float(df.frac_zero_px.mean()),
    "rmse_valid_px_only": float(np.sqrt(np.nanmean(df.rmse_valid ** 2))),
    "rmse_tiles_without_zero_px": float(np.sqrt((df[df.frac_zero_px == 0].rmse_all ** 2).mean())) if (df.frac_zero_px == 0).any() else None,
    "ssim_tiles_without_zero_px": float(df[df.frac_zero_px == 0].ssim.mean()) if (df.frac_zero_px == 0).any() else None,
    "gt_min_over_tiles": float(df.gt_min.min()), "gt_max_over_tiles": float(df.gt_max.max()), "data_range_used": d_range,
    "per_site": df.groupby("site").agg(n=("tile", "size"), rmse=("rmse_all", lambda x: float(np.sqrt((x ** 2).mean()))), ssim=("ssim", "mean"), frac_zero=("frac_zero_px", "mean")).reset_index().to_dict(orient="records"),
}
save_json({**summary, **run_metadata(42, {})}, os.path.join(out, "bt_check_summary.json"))
print(json.dumps(summary, indent=1))
