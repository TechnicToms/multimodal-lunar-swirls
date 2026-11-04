"""Task C part 2: brightness-temperature metrics on Rumfold-T with the 226.086 K no-data fill masked out (pixel level),
plus the standard all-pixel metrics for every modality (= corrected recon_metrics.csv with an extra bt row)."""
import os, sys, json
sys.path.append(os.path.dirname(os.path.abspath(__file__))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch, tqdm
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics.image import StructuralSimilarityIndexMeasure
from common import COMPLEXES, RESULTS_DIR, PAPER_MODALITIES, build_site_dataset, run_metadata, save_json
from experiment_utils import load_pretrained_model
from exp7_recon_acc import denormalize_tensor

FILL = 226.086
dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:1")
model = load_pretrained_model(device=dev)
stats = torch.load("data/transformations/overall_statistics.pt", weights_only=True)
dss = [build_site_dataset('swirl-rumfold-t', sid, PAPER_MODALITIES, stride=64) for sid in COMPLEXES['swirl-rumfold-t']['ids']]
loader = DataLoader(ConcatDataset(dss), batch_size=5, shuffle=False, num_workers=4)
d_range = 403.851 - 226.086
se_valid = n_valid = se_all = n_all = 0.0
ssim_fillfree, n_fillfree, ssim_all = [], 0, []
fill_frac = []
ssim_m = StructuralSimilarityIndexMeasure(data_range=d_range, reduction='none').to(dev)
with torch.no_grad():
    for batch in tqdm.tqdm(loader):
        bd = {m: {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in d.items()} for m, d in batch.items() if m in PAPER_MODALITIES}
        res = model.predict_step(bd)
        p = denormalize_tensor(res['brightness_temperature']['tensor'].float(), stats['brightness_temperature'])
        g = denormalize_tensor(res['brightness_temperature']['gt_tensor'].float(), stats['brightness_temperature'])
        valid = (g - FILL).abs() > 0.05
        err2 = (p - g) ** 2
        se_valid += float(err2[valid].sum()); n_valid += float(valid.sum()); se_all += float(err2.sum()); n_all += err2.numel()
        s = ssim_m(p, g)
        ff = valid.flatten(1).all(1)
        ssim_all += s.tolist(); ssim_fillfree += s[ff].tolist(); fill_frac += (~valid).float().flatten(1).mean(1).tolist()
out = os.path.join(RESULTS_DIR, "taskC")
res = {"fill_value_K": FILL, "frac_fill_px_rumfold_t": 1 - n_valid / n_all, "frac_tiles_fill_free": len(ssim_fillfree) / len(ssim_all),
       "rmse_all_px": (se_all / n_all) ** 0.5, "psnr_all_px": 10 * np.log10(d_range ** 2 / (se_all / n_all)), "ssim_all_tiles": float(np.mean(ssim_all)),
       "rmse_valid_px": (se_valid / n_valid) ** 0.5, "psnr_valid_px": 10 * np.log10(d_range ** 2 / (se_valid / n_valid)), "ssim_fill_free_tiles": float(np.mean(ssim_fillfree)),
       "n_tiles": len(ssim_all), "data_range": d_range}
save_json({**res, **run_metadata(42, {})}, os.path.join(out, "bt_masked_metrics.json"))
# corrected recon table = the normalised re-run plus the fill-masked bt row
rm = pd.read_csv(os.path.join(RESULTS_DIR, "exp3", "paper_full_mae", "recon_metrics.csv"))
rm = rm[rm["mode"] == "cross_modal_loo"].copy()
rm["note"] = ""
rm.loc[rm.modality == "brightness_temperature", "note"] = f"all pixels incl. {FILL} K no-data fill ({res['frac_fill_px_rumfold_t']*100:.1f} % of Rumfold-T px)"
extra = pd.DataFrame([{"modality": "brightness_temperature", "mode": "cross_modal_loo_fill_masked", "ssim": res["ssim_fill_free_tiles"], "psnr": res["psnr_valid_px"],
                       "rmse": res["rmse_valid_px"], "note": "no-data fill pixels excluded (RMSE/PSNR over valid px; SSIM over fill-free tiles)"}])
pd.concat([rm, extra], ignore_index=True).to_csv(os.path.join(out, "recon_metrics_corrected.csv"), index=False)
print(json.dumps(res, indent=1))
