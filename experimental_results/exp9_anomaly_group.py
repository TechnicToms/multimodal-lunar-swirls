import os
import sys
import torch
import numpy as np
import tqdm
import json
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiment_utils import load_pretrained_model, tc
from data.mmSwirlData import SwirlData
from data.mmRainerGammaData import RainerGammaData
from data.loadMAT.loadmat import load_swirl_mask
from data.transformations.transformation_dict import transformation_dict
from trainModel import MaeModel

# Reuse helpers from exp8
from exp8_anomaly import (
    parse_position, patch_lonlat, predict_target_tokens, get_gt_tokens,
    _compute_patch_mask, _compute_swirl_zscore, PATCHES_PER_SIDE, IMG_SIZE_PX,
)

# Fine-grained modality groups based on physical domains
MODALITY_GROUPS = {
    "compositional": ["titan", "iron", "calcium", "aluminum", "magnesium", "oxygen", "silicium"],
    "mineralogical": ["pyroxene", "plagioclase", "olivine", "ilmenite", "orthopyroxene", "pigeonite", "agglutinates"],
    "spectral": ["lmin1", "bd1", "fwhm1", "csl1", "ibd1", "lmin2", "bd2", "fwhm2", "csl2", "ibd2"],
    "radar": ["stokes", "sc-pol", "op-pol", "cp-pol", "degree-pol"],
    "phys_thermal": ["brightness_temperature", "albedo"],
    "geometry": ["dem"],
}

# Combined M3-derived super-group (compositional + mineralogical + spectral)
MODALITY_GROUPS_COMBINED = {
    "m3_derived": (MODALITY_GROUPS["compositional"] + MODALITY_GROUPS["mineralogical"] + MODALITY_GROUPS["spectral"]),
    "radar": MODALITY_GROUPS["radar"],
    "phys_thermal": MODALITY_GROUPS["phys_thermal"],
    "geometry": MODALITY_GROUPS["geometry"],
}

# Modalities that are never excluded (metadata)
METADATA_MODS = {"pos", "swirl-mask"}
NO_TRANSFORM = False

# Okabe-Ito colorblind-safe qualitative palette — high hue/value separation.
OKABE_ITO = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
             '#0072B2', '#D55E00', '#CC79A7', '#000000']


def _get_available_groups(model_mods: List[str], target_mod: str,
                          combined: bool = False) -> Dict[str, List[str]]:
    """Filters the groups to only include modalities present in the model, excluding the target."""
    source = MODALITY_GROUPS_COMBINED if combined else MODALITY_GROUPS
    available = {}
    for group, mods in source.items():
        present = [m for m in mods if m in model_mods and m != target_mod]
        if present:
            available[group] = present
    return available


@torch.no_grad()
def run_multi_condition_analysis(model: MaeModel, batch: Dict, target_mod: str,
                                 groups: Dict[str, List[str]], all_data_mods: List[str]
                                 ) -> Dict[str, Dict[str, torch.Tensor]]:
    """Runs Full, Group-LOO, and Group-LOI conditions for a batch.

    For each group G:
      - LOO: exclude G, keep everything else -> measures unique contribution of G
      - LOI: keep only G, exclude everything else -> measures sufficiency of G alone
    """
    device = model.device
    ce_loss = torch.nn.CrossEntropyLoss(reduction='none')
    gt_tokens = get_gt_tokens(model, batch, target_mod)
    B = gt_tokens.shape[0]

    results = {}

    # --- 1. Full Baseline ---
    _, logits_full, latent_full = predict_target_tokens(model, batch, target_mod, exclude_mods=[])
    loss_full = ce_loss(logits_full.reshape(-1, logits_full.shape[-1]),
                        gt_tokens.reshape(-1).long()).reshape(B, -1)

    results["full"] = {
        "loss": loss_full.cpu().reshape(B, PATCHES_PER_SIDE, PATCHES_PER_SIDE),
        "logits": logits_full,
        "latent": latent_full,
    }

    # --- 2. Per-Group Analysis ---
    for group_name, group_mods in groups.items():
        # LOO: remove this group
        _, logits_loo, latent_loo = predict_target_tokens(model, batch, target_mod, exclude_mods=group_mods)
        loss_loo = ce_loss(logits_loo.reshape(-1, logits_loo.shape[-1]),
                           gt_tokens.reshape(-1).long()).reshape(B, -1)

        # LOI: keep only this group (exclude everything that's not in the group and not the target)
        other_mods = [m for m in all_data_mods if m not in group_mods and m != target_mod]
        _, logits_loi, latent_loi = predict_target_tokens(model, batch, target_mod, exclude_mods=other_mods)
        loss_loi = ce_loss(logits_loi.reshape(-1, logits_loi.shape[-1]),
                           gt_tokens.reshape(-1).long()).reshape(B, -1)

        def _get_metrics(logits_cond, latent_cond, loss_cond):
            # KL Divergence: KL(Full || Cond)
            log_p_cond = torch.nn.functional.log_softmax(logits_cond, dim=-1)
            p_full = torch.softmax(logits_full, dim=-1)
            kl = torch.nn.functional.kl_div(log_p_cond, p_full, reduction='none', log_target=False).sum(dim=-1)
            # Latent Representational Shift
            lrs = torch.norm(latent_full - latent_cond, dim=-1)
            return {
                "loss": loss_cond.cpu().reshape(B, PATCHES_PER_SIDE, PATCHES_PER_SIDE),
                "deviation": (loss_cond - loss_full).cpu().reshape(B, PATCHES_PER_SIDE, PATCHES_PER_SIDE),
                "kl_div": kl.cpu().reshape(B, PATCHES_PER_SIDE, PATCHES_PER_SIDE),
                "lrs": lrs.cpu().reshape(B, PATCHES_PER_SIDE, PATCHES_PER_SIDE),
            }

        results[f"loo_{group_name}"] = _get_metrics(logits_loo, latent_loo, loss_loo)
        results[f"loi_{group_name}"] = _get_metrics(logits_loi, latent_loi, loss_loi)

    return results


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def _save_loo_loi_bar_charts(all_data: Dict, groups: List[str], target_mod: str, output_dir: str):
    """LOO vs LOI anomaly contrast bar charts (deviation & KL)."""
    patch_mask = _compute_patch_mask(all_data['swirl_masks'])
    valid_mask = ~torch.isnan(all_data['coords'][:, 0, 0, 0])
    in_swirl = patch_mask[valid_mask]

    metrics = ["deviation", "kl_div"]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 10))

    for mi, metric in enumerate(metrics):
        ax = axes[mi]
        x = np.arange(len(groups))
        width = 0.35

        loo_vals, loi_vals = [], []
        for g in groups:
            def get_contrast(key):
                vals = all_data[f"{key}_{metric}"][valid_mask]
                return float(vals[in_swirl].mean() - vals[~in_swirl].mean())
            loo_vals.append(get_contrast(f"loo_{g}"))
            loi_vals.append(get_contrast(f"loi_{g}"))

        ax.bar(x - width / 2, loo_vals, width, label='LOO (Contribution)', color='#d62728', alpha=0.8)
        ax.bar(x + width / 2, loi_vals, width, label='LOI (Sufficiency)', color='#1f77b4', alpha=0.8)
        ax.set_ylabel(f"Anomaly Contrast (In - Off) | {metric}")
        ax.set_title(f"Group Impact on {target_mod} Anomaly: {metric}")
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=15)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "group_loo_loi_bars.png"), dpi=150)
    plt.close()


def _save_geographic_importance_map(all_data: Dict, groups: List[str], target_mod: str, output_dir: str,
                                    anomaly_percentile: float = 90.0):
    """Geographic scatter plot coloured by which group's LOO removal causes the highest deviation.

    Points above the `anomaly_percentile` of |max_dev| are drawn larger, opaque, with an
    edge. Everything else is drawn small and faded so anomaly regions pop visually.
    """
    valid_mask = ~torch.isnan(all_data['coords'][:, 0, 0, 0])
    coords = all_data['coords'][valid_mask]
    lons = coords[..., 0].flatten().numpy()
    lats = coords[..., 1].flatten().numpy()

    loo_devs = torch.stack([all_data[f"loo_{g}_deviation"][valid_mask] for g in groups], dim=0)
    best_group = loo_devs.argmax(dim=0).flatten().numpy()
    max_dev = loo_devs.max(dim=0).values.flatten().numpy()

    palette = OKABE_ITO[:len(groups)]
    cmap = plt.matplotlib.colors.ListedColormap(palette)

    thresh = np.nanpercentile(max_dev, anomaly_percentile)
    strong = max_dev >= thresh

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.scatter(lons[~strong], lats[~strong], c=best_group[~strong], cmap=cmap,
               s=0.5, alpha=0.15, vmin=-0.5, vmax=len(groups) - 0.5,
               rasterized=True)
    sc = ax.scatter(lons[strong], lats[strong], c=best_group[strong], cmap=cmap,
                    s=8, alpha=0.9, edgecolors='black', linewidths=0.25,
                    vmin=-0.5, vmax=len(groups) - 0.5, rasterized=True)
    cbar = plt.colorbar(sc, ticks=range(len(groups)))
    cbar.ax.set_yticklabels(groups)
    cbar.set_label("Most impactful group (LOO)")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(f"Group Importance Map for {target_mod}  "
                 f"(highlighted: top {100 - anomaly_percentile:.0f}% |Δloss|)")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 60)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "group_importance_geographic.png"), dpi=150)
    plt.close()


def _save_site_group_heatmap(all_data: Dict, groups: List[str], valid_mask: torch.Tensor,
                             output_dir: str, mode: str = "loo"):
    """Site x Group heatmap of mean in-swirl deviation Z-scores."""
    unique_sites = sorted(set(all_data["site_ids"]))
    matrix = np.zeros((len(unique_sites), len(groups)))
    valid_indices = torch.where(valid_mask)[0]

    for gi, g in enumerate(groups):
        z_vals = all_data[f"{mode}_{g}_deviation_z"][valid_mask]
        for si, s_id in enumerate(unique_sites):
            site_mask = torch.tensor([all_data["site_ids"][int(i)] == s_id for i in valid_indices])
            in_swirl = _compute_patch_mask(all_data["swirl_masks"][valid_mask][site_mask])
            if in_swirl.any():
                matrix[si, gi] = float(z_vals[site_mask][in_swirl].mean())

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=45, ha='right')
    ax.set_yticks(range(len(unique_sites)))
    ax.set_yticklabels(unique_sites)

    # Annotate cells
    for si in range(len(unique_sites)):
        for gi in range(len(groups)):
            val = matrix[si, gi]
            color = 'white' if abs(val) > 1.5 else 'black'
            ax.text(gi, si, f"{val:.1f}", ha='center', va='center', fontsize=7, color=color)

    plt.colorbar(im, label="Mean In-Swirl Deviation Z-Score")
    ax.set_title(f"Site-wise Sensitivity to Group Removal ({mode.upper()})")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"site_group_heatmap_{mode}.png"), dpi=150)
    plt.close()

    return unique_sites, matrix


def _export_tikz_bars(all_data: Dict, groups: List[str], target_mod: str, output_dir: str):
    """Export LOO vs LOI anomaly contrast as a TikZ standalone bar chart + CSV."""
    patch_mask = _compute_patch_mask(all_data['swirl_masks'])
    valid_mask = ~torch.isnan(all_data['coords'][:, 0, 0, 0])
    in_swirl = patch_mask[valid_mask]

    rows = []
    for g in groups:
        for mode, label in [("loo", "LOO"), ("loi", "LOI")]:
            vals = all_data[f"{mode}_{g}_deviation"][valid_mask]
            contrast = float(vals[in_swirl].mean() - vals[~in_swirl].mean())
            rows.append({"group": g, "mode": label, "contrast": contrast})

    csv_path = os.path.join(output_dir, "group_deviation_bars.csv")
    with open(csv_path, "w") as f:
        f.write("group,mode,contrast\n")
        for r in rows:
            f.write(f"{r['group']},{r['mode']},{r['contrast']:.6f}\n")

    # TikZ standalone
    tex_path = os.path.join(output_dir, "group_deviation_bars.tex")
    with open(tex_path, "w") as f:
        f.write("% Compile with: lualatex group_deviation_bars.tex\n")
        f.write("\\documentclass[border=5pt]{standalone}\n")
        f.write("\\usepackage{pgfplots}\n")
        f.write("\\pgfplotsset{compat=1.18}\n")
        f.write("\\usepgfplotslibrary{groupplots}\n")
        f.write("\\begin{document}\n")
        f.write("\\begin{tikzpicture}\n")
        f.write("\\begin{axis}[\n")
        f.write("    width=14cm, height=7cm,\n")
        f.write(f"    title={{Group Anomaly Contrast (In$-$Off) for {target_mod}}},\n")
        f.write("    ylabel={Deviation Contrast},\n")
        f.write("    ybar,\n")
        f.write("    bar width=8pt,\n")
        f.write("    symbolic x coords={" + ",".join(groups) + "},\n")
        f.write("    xtick=data,\n")
        f.write("    x tick label style={rotate=20, anchor=east},\n")
        f.write("    legend style={at={(0.02,0.98)}, anchor=north west},\n")
        f.write("    grid=major,\n")
        f.write("    grid style={dashed, gray!30},\n")
        f.write("]\n")

        for mode, color, label in [("LOO", "red!70!black", "LOO (Contribution)"),
                                   ("LOI", "blue!70!black", "LOI (Sufficiency)")]:
            f.write(f"\\addplot[fill={color}, draw={color}!80!black] coordinates {{\n")
            for r in rows:
                if r["mode"] == mode:
                    f.write(f"    ({r['group']}, {r['contrast']:.6f})\n")
            f.write(f"}};\n\\addlegendentry{{{label}}}\n")

        f.write("\\end{axis}\n")
        f.write("\\end{tikzpicture}\n")
        f.write("\\end{document}\n")

    tc.info(f"TikZ bar chart -> {tex_path}")


def _save_summary_json(all_data: Dict, groups: List[str], valid_mask: torch.Tensor,
                       unique_sites: List[str], heatmap_matrix: np.ndarray,
                       target_mod: str, output_dir: str):
    """Save a consolidated JSON summary of group-level results."""
    patch_mask = _compute_patch_mask(all_data['swirl_masks'])
    in_swirl = patch_mask[valid_mask]

    summary = {"target_mod": target_mod, "groups": {}}
    for gi, g in enumerate(groups):
        grp = {}
        for mode in ["loo", "loi"]:
            vals_dev = all_data[f"{mode}_{g}_deviation"][valid_mask]
            vals_kl = all_data[f"{mode}_{g}_kl_div"][valid_mask]
            grp[mode] = {
                "deviation_in": float(vals_dev[in_swirl].mean()),
                "deviation_off": float(vals_dev[~in_swirl].mean()),
                "deviation_contrast": float(vals_dev[in_swirl].mean() - vals_dev[~in_swirl].mean()),
                "kl_in": float(vals_kl[in_swirl].mean()),
                "kl_off": float(vals_kl[~in_swirl].mean()),
                "kl_contrast": float(vals_kl[in_swirl].mean() - vals_kl[~in_swirl].mean()),
            }
        # Per-site Z-score from heatmap
        grp["site_zscores"] = {s: float(heatmap_matrix[si, gi]) for si, s in enumerate(unique_sites)}
        summary["groups"][g] = grp

    json_path = os.path.join(output_dir, "group_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    tc.info(f"Summary JSON -> {json_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_pretrained_model(device=device)

    target_mod = "plagioclase"
    output_dir = "tb_logs/experiments/exp9_anomaly_group"
    os.makedirs(output_dir, exist_ok=True)

    all_data_mods = [m for m in model.modality_info if m not in METADATA_MODS]

    # Run both fine-grained and combined groupings
    for combined, suffix in [(False, "fine"), (True, "combined")]:
        groups_dict = _get_available_groups(all_data_mods, target_mod, combined=combined)
        groups = list(groups_dict.keys())

        sub_dir = os.path.join(output_dir, suffix)
        os.makedirs(sub_dir, exist_ok=True)

        tc.info(f"=== Grouping: {suffix} ===")
        tc.info(f"Target: {target_mod}")
        tc.info(f"Groups: {groups}")
        for g, mods in groups_dict.items():
            tc.info(f"  {g}: {mods}")

        data_dir = "/media/hdds/tsa/data/swirl-correlations"
        all_sites = {
            'rainer-gamma': ['01461', '01806', '01806_2', '01807', '03026', '03027', '03028', '03029', '03373'],
            'swirl': ['02082', '02608', '02609', '03648', '06602', '06603'],
            'swirl-airy': ['02094', '02619', '02620', '06613', '06614', '06615', '06616'],
            'swirl-goddard-c': ['01671', '06538'],
            'swirl-moscoviense': ['02305', '02307', '02308', '02833', '05786', '06129', '06824'],
            'swirl-mare-ingenii': ['01591', '02289', '02290', '02465', '02818', '03161', '03162', '03163', '03164', '04547', '04728'],
            'swirl-gerasimovich': ['02396', '02741', '02742', '02743'],
            'swirl-rumfold-t': ['02263', '02266', '03137', '03138', '04521', '04702', '04704'],
        }

        # Accumulators
        accumulators = {"coords": [], "swirl_masks": [], "loss_full": [], "site_ids": []}
        for g in groups:
            for mode in ["loo", "loi"]:
                for m in ["loss", "deviation", "kl_div", "lrs"]:
                    accumulators[f"{mode}_{g}_{m}"] = []

        for site_type, ids in all_sites.items():
            root = os.path.join(data_dir, site_type)
            DatasetClass = RainerGammaData if site_type == 'rainer-gamma' else SwirlData

            for site_id in ids:
                tc.info(f"Processing {site_id} ({suffix})...")
                # Normalise exactly like training unless --no_transform is given (diagnostic only).
                dataset = DatasetClass(root, site_id, model.modality_info, img_size=128, stride=64,
                                       transform=None if NO_TRANSFORM else transformation_dict[site_id])

                mask_prefix = "rainer_gamma" if site_type == 'rainer-gamma' else "swirl"
                site_swirl_mask = load_swirl_mask(os.path.join(root, "masks", f"{mask_prefix}_{site_id}"))

                loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False, num_workers=2)

                for batch_idx, batch in enumerate(tqdm.tqdm(loader, desc=site_id, leave=False)):
                    batch = {mod: {k: v.to(device) if isinstance(v, torch.Tensor) else v
                                   for k, v in d.items()} for mod, d in batch.items()}

                    results = run_multi_condition_analysis(model, batch, target_mod, groups_dict, all_data_mods)

                    B = results["full"]["loss"].shape[0]
                    for i in range(B):
                        pos_text = batch["pos"]["text"][i]
                        try:
                            lon, lat = parse_position(pos_text)
                            accumulators["coords"].append(torch.from_numpy(patch_lonlat(lon, lat)))
                        except Exception:
                            accumulators["coords"].append(
                                torch.full((PATCHES_PER_SIDE, PATCHES_PER_SIDE, 2), float('nan')))

                        idx = batch_idx * 4 + i
                        pt = dataset.points[idx]
                        x0, y0 = int(pt[0]), int(pt[1])
                        accumulators["swirl_masks"].append(site_swirl_mask[y0:y0 + 128, x0:x0 + 128].float())

                        accumulators["loss_full"].append(results["full"]["loss"][i])
                        accumulators["site_ids"].append(site_id)

                        for g in groups:
                            for mode in ["loo", "loi"]:
                                for m in ["loss", "deviation", "kl_div", "lrs"]:
                                    accumulators[f"{mode}_{g}_{m}"].append(results[f"{mode}_{g}"][m][i])

        # --- Convert to tensors ---
        final_data = {k: torch.stack(v) if isinstance(v[0], torch.Tensor) else v
                      for k, v in accumulators.items()}

        # --- Z-Scores ---
        valid_mask = ~torch.isnan(final_data['coords'][:, 0, 0, 0])
        for g in groups:
            for mode in ["loo", "loi"]:
                patch_data_subset = {
                    'swirl_masks': final_data['swirl_masks'],
                    'deviation': final_data[f"{mode}_{g}_deviation"],
                    'kl_div': final_data[f"{mode}_{g}_kl_div"],
                }
                zscores = _compute_swirl_zscore(patch_data_subset, valid_mask, fields=['deviation', 'kl_div'])
                final_data[f"{mode}_{g}_deviation_z"] = zscores['deviation_zscore']
                final_data[f"{mode}_{g}_kl_div_z"] = zscores['kl_div_zscore']

        torch.save(final_data, os.path.join(sub_dir, "group_anomaly_results.pt"))
        tc.success(f"Saved tensors to {sub_dir}")

        # --- Visualizations ---
        _save_loo_loi_bar_charts(final_data, groups, target_mod, sub_dir)
        _save_geographic_importance_map(final_data, groups, target_mod, sub_dir)
        unique_sites, heatmap_matrix = _save_site_group_heatmap(
            final_data, groups, valid_mask, sub_dir, mode="loo")
        _save_site_group_heatmap(final_data, groups, valid_mask, sub_dir, mode="loi")
        _export_tikz_bars(final_data, groups, target_mod, sub_dir)
        _save_summary_json(final_data, groups, valid_mask, unique_sites, heatmap_matrix, target_mod, sub_dir)

    tc.success(f"Exp 9 completed. Results in {output_dir}")


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--no_transform", action="store_true", help="DIAGNOSTIC ONLY: feed un-normalised tiles (reproduces the pre-revision behaviour)")
    NO_TRANSFORM = _ap.parse_args().no_transform
    main()
