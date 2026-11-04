import os
import sys
import math
import re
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
from data.modalityInfo import MODALITY_INFO
from data.loadMAT.loadmat import load_swirl_mask
from data.transformations.transformation_dict import transformation_dict
from trainModel import MaeModel
NO_TRANSFORM = False


def parse_dms(s: str) -> float:
    """Parse a coordinate string, handling both decimal and DMS formats.

    Args:
        s: Coordinate string, either a plain decimal number (e.g. "12.345")
            or a DMS string like ``47°30'15.5"N``.

    Returns:
        Decimal degrees as a signed float (negative for S/W).

    Raises:
        ValueError: If the string is neither a valid float nor a recognised DMS format.
    """
    try:
        return float(s)
    except ValueError:
        pass
    m = re.match(r"(\d+)°(\d+)'([\d.]+)\"([NSEW])", s)
    if not m:
        raise ValueError(f"Cannot parse coordinate: {s}")
    deg, mins, secs, direction = float(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4)
    dd = deg + mins / 60 + secs / 3600
    if direction in ('S', 'W'):
        dd = -dd
    return dd


def parse_position(pos_text: str) -> Tuple[float, float]:
    """Parse position text into (lon, lat) decimal degrees.

    Args:
        pos_text: Position string of the form ``"long=<value> lat=<value>"``,
            where each value may be decimal or DMS.

    Returns:
        Tuple of (longitude, latitude) in decimal degrees with longitude
        mapped to [-180, 180].
    """
    lon_part = pos_text.split(" ")[0].split("=")[1]
    lat_part = pos_text.split(" ")[1].split("=")[1]
    lon = parse_dms(lon_part)
    lat = parse_dms(lat_part)
    # Map longitude from 0..360 to -180..180
    if lon > 180:
        lon -= 360
    return lon, lat


# Equirectangular projection constants (data is map-projected at 300 ppd)
PPD = 300                                      # pixels per degree
DEG_PER_PIXEL = 1.0 / PPD                     # degrees per pixel
PATCH_SIZE_PX = 8
IMG_SIZE_PX = 128
PATCHES_PER_SIDE = IMG_SIZE_PX // PATCH_SIZE_PX  # 16
PATCH_DEG = PATCH_SIZE_PX * DEG_PER_PIXEL     # angular size of one patch = 8/300°


def patch_lonlat(center_lon: float, center_lat: float) -> np.ndarray:
    """Compute per-patch (lon, lat) for a 16x16 patch grid.

    Data is in equirectangular projection at 300 ppd, so each pixel
    is exactly 1/300 deg in both lon and lat (no cos(lat) correction).
    Patch ``(py, px)`` center offset from image center::

        dlon = (px - 7.5) * PATCH_DEG   (positive = east)
        dlat = (7.5 - py) * PATCH_DEG   (positive = north, row 0 = top)

    Args:
        center_lon: Longitude of the image centre in decimal degrees.
        center_lat: Latitude of the image centre in decimal degrees.

    Returns:
        ndarray of shape ``[16, 16, 2]`` with ``(lon, lat)`` per patch.
    """
    half = (PATCHES_PER_SIDE - 1) / 2.0  # 7.5
    coords = np.empty((PATCHES_PER_SIDE, PATCHES_PER_SIDE, 2), dtype=np.float64)
    for py in range(PATCHES_PER_SIDE):
        for px in range(PATCHES_PER_SIDE):
            coords[py, px, 0] = center_lon + (px - half) * PATCH_DEG
            coords[py, px, 1] = center_lat + (half - py) * PATCH_DEG
    return coords


@torch.no_grad()
def predict_target_tokens(model: MaeModel, batch: Dict, target_mod: str, exclude_mods: List[str] = []) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predict a target modality while excluding specified modalities.

    Args:
        model: Pretrained MAE model.
        batch: Batch dictionary mapping modality names to their data dicts
            (each containing at least a ``"tensor"`` key).
        target_mod: Name of the modality to predict (e.g. ``"wac"``).
        exclude_mods: Modality names to exclude from the encoder input
            (used for leave-one-out analysis).

    Returns:
        Tuple of ``(predicted_tokens, logits, latent)`` where
        ``predicted_tokens`` has shape ``[B, num_tokens]``,
        ``logits`` has shape ``[B, num_tokens, vocab_size]``, and
        ``latent`` has shape ``[B, num_tokens, embed_dim]`` (decoder
        hidden state before the logit head).
    """
    device = model.device
    batch_size = batch[list(batch.keys())[0]]["tensor"].shape[0]

    # Filter batch to only include allowed modalities
    filtered_batch = {mod: d for mod, d in batch.items() if mod not in exclude_mods and mod != target_mod}

    # Tokenize available modalities
    mod_dict = model.forward_tokenizers(filtered_batch)

    from prediction.prediction_utils import init_full_input_modality, init_empty_target_modality
    for mod in mod_dict.keys():
        mod_dict = init_full_input_modality(mod_dict, model.modality_info, mod)

    # Initialize empty target
    token_per_target = model.modality_info[target_mod]["max_tokens"]
    if target_mod not in mod_dict:
        ref_mod = list(mod_dict.keys())[0]
        ref_device = mod_dict[ref_mod]["tokens"].device
        mod_dict[target_mod] = {"tokens": torch.zeros((batch_size, token_per_target), device=ref_device)}

    mod_dict = init_empty_target_modality(mod_dict, model.modality_info, target_mod, batch_size, token_per_target)

    # Embed
    encoder_mod_dict = {mod: model.encoder_embeddings[mod](d) for mod, d in mod_dict.items() if mod in model.encoder_embeddings}
    decoder_mod_dict = {mod: model.decoder_embeddings[mod].forward_embed(d) for mod, d in mod_dict.items() if mod in model.decoder_embeddings}

    # Forward through Merger Modules
    encoder_tokens, encoder_emb, encoder_mask, _ = model.encoderMergerModule.forward_predict(encoder_mod_dict)
    decoder_tokens, decoder_emb, decoder_mask, _, _ = model.decoderMergerModule.forward_predict(decoder_mod_dict=decoder_mod_dict, target_mod=target_mod)

    # Transformer pass
    enc_x = encoder_tokens + encoder_emb
    dec_y = decoder_tokens + decoder_emb
    y = model(enc_x, encoder_mask, dec_y, encoder_emb, decoder_attention_mask=None)

    # Get logits and predicted tokens
    logits = model.decoder_embeddings[target_mod].forward_logits(y)  # [B, num_tokens, vocab_size]
    predicted_tokens = torch.argmax(logits, dim=-1)  # [B, num_tokens]

    return predicted_tokens, logits, y


@torch.no_grad()
def get_gt_tokens(model: MaeModel, batch: Dict, target_mod: str) -> torch.Tensor:
    """Get ground truth tokens for a target modality.

    Args:
        model: Pretrained MAE model (used for its tokenizers).
        batch: Batch dictionary mapping modality names to data dicts.
        target_mod: Name of the modality whose ground truth tokens to extract.

    Returns:
        Token tensor of shape ``[B, num_tokens]``.
    """
    target_data = {target_mod: batch[target_mod]}
    tokenized = model.forward_tokenizers(target_data)
    return tokenized[target_mod]["tokens"]  # [B, num_tokens]


def _save_overlay_pngs(patch_data: Dict, valid_mask: torch.Tensor, output_dir: str):
    """Save transparent RGBA overlay PNGs that can be placed on top of a WAC basemap.

    Crops tightly around the data extent and records geographic bounds in a
    companion JSON (``overlay_bounds.json``) so the overlay can be placed
    correctly on a basemap.

    Args:
        patch_data: Dictionary containing at least ``'coords'``, ``'deviation'``,
            ``'loss_full'``, ``'loss_loo'``, ``'target_mod'``, and ``'driver_mod'``.
        valid_mask: Boolean tensor of shape ``[N]`` indicating samples with
            valid (non-NaN) coordinates.
        output_dir: Directory where overlay PNGs and bounds JSON are written.
    """
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from PIL import Image

    coords = patch_data['coords'][valid_mask]  # [M, 16, 16, 2]
    all_lons = coords[..., 0].flatten()
    all_lats = coords[..., 1].flatten()

    margin = 0.05
    lon_min = float(all_lons.min()) - margin
    lon_max = float(all_lons.max()) + margin
    lat_min = float(all_lats.min()) - margin
    lat_max = float(all_lats.max()) + margin

    ppd = 300
    w_px = max(1, int(round((lon_max - lon_min) * ppd)))
    h_px = max(1, int(round((lat_max - lat_min) * ppd)))
    patch_px = PATCH_SIZE_PX  # 8

    overlay_specs = [
        ('deviation', 'RdBu_r'),
        ('loss_full', 'magma'),
        ('loss_loo', 'magma'),
        ('kl_div', 'magma'),
        ('lrs', 'viridis'),
    ]
    # Add Z-score overlays if available
    if 'deviation_zscore' in patch_data:
        overlay_specs.append(('deviation_zscore', 'RdBu_r'))
    if 'kl_div_zscore' in patch_data:
        overlay_specs.append(('kl_div_zscore', 'inferno'))
    if 'lrs_zscore' in patch_data:
        overlay_specs.append(('lrs_zscore', 'viridis'))

    for field, cmap_name in overlay_specs:
        values = patch_data[field][valid_mask]  # [M, 16, 16]
        flat_vals = values.flatten().numpy()
        cmap = plt.get_cmap(cmap_name)

        norm = Normalize(vmin=np.nanmin(flat_vals), vmax=np.nanmax(flat_vals))

        canvas = np.zeros((h_px, w_px, 4), dtype=np.uint8)

        M = coords.shape[0]
        for si in range(M):
            for py in range(PATCHES_PER_SIDE):
                for px in range(PATCHES_PER_SIDE):
                    p_lon = float(coords[si, py, px, 0])
                    p_lat = float(coords[si, py, px, 1])
                    val = float(values[si, py, px])

                    cx = (p_lon - lon_min) * ppd
                    cy = (lat_max - p_lat) * ppd

                    x0 = int(round(cx - patch_px / 2))
                    y0 = int(round(cy - patch_px / 2))
                    x1, y1 = x0 + patch_px, y0 + patch_px

                    x0c, y0c = max(0, x0), max(0, y0)
                    x1c, y1c = min(w_px, x1), min(h_px, y1)
                    if x0c >= x1c or y0c >= y1c:
                        continue

                    rgba = np.array(cmap(norm(val)))
                    canvas[y0c:y1c, x0c:x1c, 0] = int(rgba[0] * 255)
                    canvas[y0c:y1c, x0c:x1c, 1] = int(rgba[1] * 255)
                    canvas[y0c:y1c, x0c:x1c, 2] = int(rgba[2] * 255)
                    canvas[y0c:y1c, x0c:x1c, 3] = 255

        img = Image.fromarray(canvas, 'RGBA')
        img.save(os.path.join(output_dir, f"overlay_{field}.png"))

    bounds = {
        'lon_min': lon_min, 'lon_max': lon_max,
        'lat_min': lat_min, 'lat_max': lat_max,
        'width_px': w_px, 'height_px': h_px,
        'ppd': ppd,
        'target_mod': patch_data['target_mod'],
        'driver_mod': patch_data['driver_mod'],
    }
    with open(os.path.join(output_dir, "overlay_bounds.json"), "w") as f:
        json.dump(bounds, f, indent=4)

    tc.info(f"Saved transparent overlays ({w_px}x{h_px} px) with bounds to {output_dir}")


def _compute_patch_mask(swirl_masks: torch.Tensor, patch_size: int = 8) -> torch.Tensor:
    """Downsample 128x128 swirl masks to 16x16 patch-level boolean masks.

    A patch is considered "in-swirl" if more than half of its pixels are masked.

    Args:
        swirl_masks: Boolean/float masks of shape ``[N, 128, 128]``.
        patch_size: Pixel size of each patch (default 8).

    Returns:
        Boolean tensor of shape ``[N, 16, 16]`` (True = in-swirl).
    """
    # Unfold into [N, 16, 16, 8, 8] then average over the 8x8 pixel blocks
    unfolded = swirl_masks.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
    patch_frac = unfolded.flatten(-2, -1).float().mean(dim=-1)  # [N, 16, 16]
    return patch_frac > 0.5


def _compute_swirl_zscore(patch_data: Dict, valid_mask: torch.Tensor,
                          fields: List[str] = ['deviation', 'kl_div']) -> Dict[str, torch.Tensor]:
    """Compute swirl-relative Z-scores: Z = (val - mu_off) / sigma_off.

    Uses "off-swirl" patches (swirl mask == 0) to estimate the background
    distribution, then standardises all patches relative to that background.

    Args:
        patch_data: Dictionary with patch-level tensors and ``'swirl_masks'``.
        valid_mask: Boolean tensor indicating samples with valid coordinates.
        fields: Metric names to compute Z-scores for.

    Returns:
        Dictionary mapping ``'{field}_zscore'`` to tensors of shape ``[N, 16, 16]``
        (same indexing as ``patch_data``).
    """
    masks_128 = patch_data['swirl_masks']  # [N, 128, 128]
    patch_mask = _compute_patch_mask(masks_128)  # [N, 16, 16]  True = in-swirl

    result = {}
    for field in fields:
        vals = patch_data[field]  # [N, 16, 16]
        # Use only valid samples for statistics
        v = vals[valid_mask]
        m = patch_mask[valid_mask]

        off_swirl_vals = v[~m]  # 1-D tensor of all off-swirl patch values
        mu_off = float(off_swirl_vals.mean())
        sigma_off = float(off_swirl_vals.std())
        if sigma_off < 1e-12:
            sigma_off = 1.0

        zscore = (vals - mu_off) / sigma_off  # [N, 16, 16]
        result[f'{field}_zscore'] = zscore
        tc.info(f"Z-score ({field}): off-swirl mu={mu_off:.4f}, sigma={sigma_off:.4f}, "
                f"in-swirl mean Z={float(zscore[valid_mask][patch_mask[valid_mask]].mean()):.4f}")

    return result


def _export_kl_div_tikz(patch_data: Dict, valid_mask: torch.Tensor, output_dir: str,
                        grid_res: float = 1.0):
    """Export KL Divergence (full || LOO) as a gridded pgfplots matrix plot.

    Bins all patch-level KL values into a regular lon/lat grid and writes
    a ``matrix plot`` TikZ file — far more memory-efficient than scatter.

    Args:
        patch_data: Dictionary with ``'coords'``, ``'kl_div'``,
            ``'target_mod'``, and ``'driver_mod'``.
        valid_mask: Boolean tensor indicating samples with valid coordinates.
        output_dir: Directory where outputs are written.
        grid_res: Grid resolution in degrees (default 1.0).
    """
    coords = patch_data['coords'][valid_mask]  # [M, 16, 16, 2]
    kl_vals = patch_data['kl_div'][valid_mask].flatten().numpy()
    lons = coords[..., 0].flatten().numpy()
    lats = coords[..., 1].flatten().numpy()

    # Build regular grid and bin mean KL into cells
    lon_edges = np.arange(-180, 180 + grid_res, grid_res)
    lat_edges = np.arange(-90, 90 + grid_res, grid_res)
    n_lon = len(lon_edges) - 1
    n_lat = len(lat_edges) - 1

    lon_idx = np.clip(np.digitize(lons, lon_edges) - 1, 0, n_lon - 1)
    lat_idx = np.clip(np.digitize(lats, lat_edges) - 1, 0, n_lat - 1)

    grid_sum = np.zeros((n_lat, n_lon), dtype=np.float64)
    grid_cnt = np.zeros((n_lat, n_lon), dtype=np.int64)
    np.add.at(grid_sum, (lat_idx, lon_idx), kl_vals)
    np.add.at(grid_cnt, (lat_idx, lon_idx), 1)

    grid_mean = np.full((n_lat, n_lon), np.nan)
    occupied = grid_cnt > 0
    grid_mean[occupied] = grid_sum[occupied] / grid_cnt[occupied]

    # Write CSV — only occupied cells to keep the file small
    csv_path = os.path.join(output_dir, "kl_div_grid.csv")
    n_written = 0
    with open(csv_path, "w") as f:
        f.write("lon,lat,val\n")
        for yi in range(n_lat):
            for xi in range(n_lon):
                if grid_cnt[yi, xi] > 0:
                    clon = lon_edges[xi] + grid_res / 2
                    clat = lat_edges[yi] + grid_res / 2
                    f.write(f"{clon:.2f},{clat:.2f},{grid_mean[yi, xi]:.6f}\n")
                    n_written += 1

    vmax = float(np.nanmax(grid_mean[occupied])) if occupied.any() else 1.0
    if vmax < 1e-9:
        vmax = 1.0

    target_mod = patch_data['target_mod']
    driver_mod = patch_data['driver_mod']

    tex_path = os.path.join(output_dir, "kl_div_grid.tex")
    with open(tex_path, "w") as f:
        f.write("% Compile with: lualatex kl_div_grid.tex\n")
        f.write("\\documentclass[border=5pt]{standalone}\n")
        f.write("\\usepackage{pgfplots}\n")
        f.write("\\pgfplotsset{compat=1.18}\n")
        f.write("\\begin{document}\n")
        f.write("\\begin{tikzpicture}\n")
        f.write("\\begin{axis}[\n")
        f.write("    width=12cm,\n")
        f.write("    height=8cm,\n")
        f.write(f"    title={{KL Divergence (full $\\|$ LOO) | {target_mod} $\\leftarrow$ {driver_mod}}},\n")
        f.write("    xlabel={Longitude (\\textdegree)},\n")
        f.write("    ylabel={Latitude (\\textdegree)},\n")
        f.write("    colorbar,\n")
        f.write("    colorbar style={title={$D_\\mathrm{{KL}}$}},\n")
        f.write("    colormap={magma}{%\n")
        f.write("        rgb255=(0,0,4) rgb255=(40,11,84) rgb255=(101,0,168) rgb255=(159,42,99) %\n")
        f.write("        rgb255=(212,72,66) rgb255=(245,125,21) rgb255=(250,193,39) rgb255=(252,253,191) %\n")
        f.write("    },\n")
        f.write(f"    point meta min=0,\n")
        f.write(f"    point meta max={vmax:.4f},\n")
        f.write("    xmin=-180, xmax=180,\n")
        f.write("    ymin=-60, ymax=60,\n")
        f.write("]\n")
        f.write("\\addplot[only marks, mark=square*, mark size=1.2pt,\n")
        f.write("    scatter, scatter src=explicit] table[\n")
        f.write("    col sep=comma, x=lon, y=lat, meta=val\n")
        f.write("]{kl_div_grid.csv};\n")
        f.write("\\end{axis}\n")
        f.write("\\end{tikzpicture}\n")
        f.write("\\end{document}\n")

    tc.info(f"Saved TikZ KL-div grid to {tex_path} ({n_written} cells at {grid_res}° resolution)")


def _export_deviation_tikz(patch_data: Dict, valid_mask: torch.Tensor, output_dir: str,
                           grid_res: float = 0.25):
    """Export LOO Deviation as a gridded pgfplots CSV + standalone TikZ file.

    Same binning strategy as :func:`_export_kl_div_tikz` but for the
    ``deviation`` field with an RdBu_r-style diverging colormap centred at 0.
    """
    coords = patch_data['coords'][valid_mask]  # [M, 16, 16, 2]
    dev_vals = patch_data['deviation'][valid_mask].flatten().numpy()
    lons = coords[..., 0].flatten().numpy()
    lats = coords[..., 1].flatten().numpy()

    # Hybrid strategy: grid-average normal points, keep raw outliers.
    # This preserves extreme values (lost by averaging) while staying compact.
    max_points = 3000

    q1, q3 = np.nanpercentile(dev_vals, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_mask = (dev_vals < lo) | (dev_vals > hi)

    # --- Outlier points: keep most extreme from each side separately ---
    o_lons, o_lats, o_vals = lons[outlier_mask], lats[outlier_mask], dev_vals[outlier_mask]
    half_budget = max_points // 4  # quarter each for neg/pos outliers

    neg_sel = o_vals < 0
    pos_sel = ~neg_sel
    parts = []
    for sel, budget in [(neg_sel, half_budget), (pos_sel, half_budget)]:
        s_lons, s_lats, s_vals = o_lons[sel], o_lats[sel], o_vals[sel]
        if len(s_vals) > budget:
            extremity = np.abs(s_vals)
            top_idx = np.argpartition(extremity, -budget)[-budget:]
            s_lons, s_lats, s_vals = s_lons[top_idx], s_lats[top_idx], s_vals[top_idx]
        if len(s_vals) > 0:
            parts.append(np.column_stack([s_lons, s_lats, s_vals]))
    outlier_rows = np.concatenate(parts, axis=0) if parts else np.empty((0, 3))

    # --- Normal points: grid-average for compactness ---
    n_mask = ~outlier_mask
    n_lons, n_lats, n_vals = lons[n_mask], lats[n_mask], dev_vals[n_mask]

    lon_edges = np.arange(-180, 180 + grid_res, grid_res)
    lat_edges = np.arange(-90, 90 + grid_res, grid_res)
    n_lon_bins = len(lon_edges) - 1
    n_lat_bins = len(lat_edges) - 1

    lon_idx = np.clip(np.digitize(n_lons, lon_edges) - 1, 0, n_lon_bins - 1)
    lat_idx = np.clip(np.digitize(n_lats, lat_edges) - 1, 0, n_lat_bins - 1)

    grid_sum = np.zeros((n_lat_bins, n_lon_bins), dtype=np.float64)
    grid_cnt = np.zeros((n_lat_bins, n_lon_bins), dtype=np.int64)
    np.add.at(grid_sum, (lat_idx, lon_idx), n_vals)
    np.add.at(grid_cnt, (lat_idx, lon_idx), 1)

    normal_rows = []
    for yi in range(n_lat_bins):
        for xi in range(n_lon_bins):
            if grid_cnt[yi, xi] > 0:
                clon = lon_edges[xi] + grid_res / 2
                clat = lat_edges[yi] + grid_res / 2
                normal_rows.append((clon, clat, grid_sum[yi, xi] / grid_cnt[yi, xi]))
    normal_rows = np.array(normal_rows) if normal_rows else np.empty((0, 3))

    normal_budget = max(0, max_points - len(outlier_rows))
    if len(normal_rows) > normal_budget:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(normal_rows), size=normal_budget, replace=False)
        normal_rows = normal_rows[idx]

    sampled = np.concatenate([normal_rows, outlier_rows], axis=0)

    csv_path = os.path.join(output_dir, "deviation_grid.csv")
    n_written = len(sampled)
    with open(csv_path, "w") as f:
        f.write("lon,lat,val\n")
        for clon, clat, val in sampled:
            f.write(f"{clon:.4f},{clat:.4f},{val:.6f}\n")

    vabs = float(np.nanmax(np.abs(dev_vals)))
    if vabs < 1e-9:
        vabs = 1.0

    target_mod = patch_data['target_mod']
    driver_mod = patch_data['driver_mod']

    tex_path = os.path.join(output_dir, "deviation_grid.tex")
    with open(tex_path, "w") as f:
        f.write("% Compile with: lualatex deviation_grid.tex\n")
        f.write("\\documentclass[border=5pt]{standalone}\n")
        f.write("\\usepackage{pgfplots}\n")
        f.write("\\pgfplotsset{compat=1.18}\n")
        f.write("\\begin{document}\n")
        f.write("\\begin{tikzpicture}\n")
        f.write("\\begin{axis}[\n")
        f.write("    width=12cm,\n")
        f.write("    height=8cm,\n")
        f.write(f"    title={{LOO Deviation | {target_mod} $\\leftarrow$ {driver_mod}}},\n")
        f.write("    xlabel={Longitude (\\textdegree)},\n")
        f.write("    ylabel={Latitude (\\textdegree)},\n")
        f.write("    colorbar,\n")
        f.write("    colorbar style={title={$\\Delta$}},\n")
        f.write("    colormap={RdBu_r}{%\n")
        f.write("        rgb255=(103,0,31) rgb255=(178,24,43) rgb255=(214,96,77) rgb255=(244,165,130) %\n")
        f.write("        rgb255=(247,247,247) %\n")
        f.write("        rgb255=(146,197,222) rgb255=(67,147,195) rgb255=(33,102,172) rgb255=(5,48,97) %\n")
        f.write("    },\n")
        f.write(f"    point meta min={-vabs:.4f},\n")
        f.write(f"    point meta max={vabs:.4f},\n")
        f.write("    xmin=-180, xmax=180,\n")
        f.write("    ymin=-60, ymax=60,\n")
        f.write("]\n")
        f.write("\\addplot[only marks, mark=square*, mark size=1.2pt,\n")
        f.write("    scatter, scatter src=explicit] table[\n")
        f.write("    col sep=comma, x=lon, y=lat, meta=val\n")
        f.write("]{deviation_grid.csv};\n")
        f.write("\\end{axis}\n")
        f.write("\\end{tikzpicture}\n")
        f.write("\\end{document}\n")

    tc.info(f"Saved TikZ deviation grid to {tex_path} ({n_written} cells at {grid_res}° resolution)")


def _save_anomaly_highlights(patch_data: Dict, valid_mask: torch.Tensor, output_dir: str,
                              top_k: int = 10, context_size: int = 256):
    """Save zoomed-in plots of the most anomalous patches with surrounding context.

    Ranks samples by mean LOO deviation (highest = most anomalous) and saves
    a three-panel figure for each of the top-k samples.  Each panel shows the
    WAC image as a grayscale background (cropped to ``context_size`` around the
    original 128x128 sample) with the respective map (deviation, full-loss,
    LOO-loss) overlaid semi-transparently on the central region and the swirl
    mask drawn as contour border lines.

    In addition to the matplotlib composite, each panel is saved as a
    standalone raw PNG and a TikZ ``.tex`` file is generated for LaTeX
    inclusion.

    Args:
        patch_data: Dictionary containing ``'coords'``, ``'deviation'``,
            ``'loss_full'``, ``'loss_loo'``, ``'wac_imgs'``, ``'swirl_masks'``,
            ``'site_ids'``, ``'meta'``, and ``'driver_mod'``.
        valid_mask: Boolean tensor of shape ``[N]`` indicating samples with
            valid (non-NaN) coordinates.
        output_dir: Root output directory; highlights are saved into a
            ``highlights/`` subdirectory.
        top_k: Number of most-anomalous samples to save.
        context_size: Size in pixels of the larger crop centred on the
            original 128x128 sample (default 256).  Clamped to available data.
    """
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from skimage.measure import find_contours
    from scipy.ndimage import zoom
    from PIL import Image as PILImage
    from data.loadMAT.loadmat import load_wac, load_swirl_mask

    coords = patch_data['coords'][valid_mask]       # [M, 16, 16, 2]
    devs = patch_data['deviation'][valid_mask]       # [M, 16, 16]
    lf = patch_data['loss_full'][valid_mask]
    ll = patch_data['loss_loo'][valid_mask]
    site_ids_all = patch_data['site_ids']
    meta_all = patch_data['meta']
    valid_indices = torch.where(valid_mask)[0].tolist()

    # Rank samples by mean deviation (highest = most anomalous)
    mean_devs = devs.mean(dim=(1, 2))  # [M]
    top_k = min(top_k, len(mean_devs))
    top_indices = torch.argsort(mean_devs, descending=True)[:top_k]

    highlights_dir = os.path.join(output_dir, "highlights")
    os.makedirs(highlights_dir, exist_ok=True)

    highlight_info = []
    # Cache raw WAC / mask per (site_type, site_id) to avoid reloading
    _raw_cache: Dict[str, Dict] = {}

    pad = (context_size - IMG_SIZE_PX) // 2  # extra pixels on each side

    for rank, tidx in enumerate(top_indices):
        tidx = int(tidx)
        orig_idx = valid_indices[tidx]
        site_id = site_ids_all[orig_idx]
        meta = meta_all[orig_idx]
        center_lon = float(coords[tidx, 8, 8, 0])
        center_lat = float(coords[tidx, 8, 8, 1])

        # --- Load raw WAC + mask for this site (cached) ---
        cache_key = f"{meta['site_type']}_{meta['site_id']}"
        if cache_key not in _raw_cache:
            prefix = "rainer_gamma" if meta['site_type'] == 'rainer-gamma' else "swirl"
            m3_path = os.path.join(meta['data_root'], "m3", f"{prefix}_{meta['site_id']}_normalisation")
            mask_dir = os.path.join(meta['data_root'], "masks", f"{prefix}_{meta['site_id']}")
            try:
                raw_wac = load_wac(m3_path).numpy()  # [H, W]
            except Exception as e:
                tc.warning(f"Could not load raw WAC for {cache_key}: {e}")
                raw_wac = None
            try:
                raw_mask = load_swirl_mask(mask_dir).numpy().astype(np.float32)
            except Exception:
                raw_mask = None
            _raw_cache[cache_key] = {'wac': raw_wac, 'mask': raw_mask}

        raw = _raw_cache[cache_key]

        # --- Compute larger crop centred on the original 128x128 sample ---
        ox, oy = meta['crop_origin']  # original crop top-left in raw image

        if raw['wac'] is not None:
            H_raw, W_raw = raw['wac'].shape
            # Expand crop with context, clamped to image bounds
            x0 = max(0, ox - pad)
            y0 = max(0, oy - pad)
            x1 = min(W_raw, ox + IMG_SIZE_PX + pad)
            y1 = min(H_raw, oy + IMG_SIZE_PX + pad)
            wac = raw['wac'][y0:y1, x0:x1]
            # Offset of the original 128x128 region within the larger crop
            inner_x = ox - x0
            inner_y = oy - y0
        else:
            # Fallback to stored 128x128
            wac = patch_data['wac_imgs'][valid_mask][tidx].numpy()
            inner_x, inner_y = 0, 0
            x0, y0 = ox, oy
            x1, y1 = ox + IMG_SIZE_PX, oy + IMG_SIZE_PX

        crop_h, crop_w = wac.shape

        if raw['mask'] is not None:
            H_raw, W_raw = raw['mask'].shape
            mx0 = max(0, ox - pad)
            my0 = max(0, oy - pad)
            mx1 = min(W_raw, ox + IMG_SIZE_PX + pad)
            my1 = min(H_raw, oy + IMG_SIZE_PX + pad)
            mask = raw['mask'][my0:my1, mx0:mx1]
        else:
            mask = patch_data['swirl_masks'][valid_mask][tidx].numpy()

        dev_map = devs[tidx].numpy()        # [16, 16]
        lf_map = lf[tidx].numpy()
        ll_map = ll[tidx].numpy()

        # Upscale patch-level maps (16x16) to pixel-level (128x128) for overlay
        scale = IMG_SIZE_PX // PATCHES_PER_SIDE  # 8
        dev_up = zoom(dev_map, scale, order=0)   # [128, 128]
        lf_up = zoom(lf_map, scale, order=0)
        ll_up = zoom(ll_map, scale, order=0)

        # Embed 128x128 overlay into the larger crop canvas (transparent outside)
        def _embed_overlay(small, crop_shape):
            canvas = np.full(crop_shape, np.nan)
            canvas[inner_y:inner_y+IMG_SIZE_PX, inner_x:inner_x+IMG_SIZE_PX] = small
            return canvas

        dev_embed = _embed_overlay(dev_up, (crop_h, crop_w))
        lf_embed = _embed_overlay(lf_up, (crop_h, crop_w))
        ll_embed = _embed_overlay(ll_up, (crop_h, crop_w))

        # Find swirl mask contours for border overlay
        contours = find_contours(mask, level=0.5)

        # --- Matplotlib composite figure ---
        fig, axes = plt.subplots(1, 3, figsize=(24, 7))
        overlay_alpha = 0.55

        # Panel 0: LOO Deviation over WAC
        axes[0].imshow(wac, cmap='gray', origin='upper')
        vabs = max(abs(dev_map.min()), abs(dev_map.max()))
        if vabs < 1e-9:
            vabs = 1.0
        im0 = axes[0].imshow(dev_embed, cmap='RdBu_r', vmin=-vabs, vmax=vabs,
                              origin='upper', alpha=overlay_alpha)
        axes[0].set_title("LOO Deviation")
        plt.colorbar(im0, ax=axes[0])

        # Panel 1: Full Recon Loss over WAC
        axes[1].imshow(wac, cmap='gray', origin='upper')
        im1 = axes[1].imshow(lf_embed, cmap='magma', origin='upper', alpha=overlay_alpha)
        axes[1].set_title("Full Recon Loss")
        plt.colorbar(im1, ax=axes[1])

        # Panel 2: LOO Recon Loss over WAC
        axes[2].imshow(wac, cmap='gray', origin='upper')
        im2 = axes[2].imshow(ll_embed, cmap='magma', origin='upper', alpha=overlay_alpha)
        axes[2].set_title(f"LOO Recon Loss\n(without {patch_data['driver_mod']})")
        plt.colorbar(im2, ax=axes[2])

        # Draw swirl mask contours on all panels
        for ax in axes:
            for contour in contours:
                ax.plot(contour[:, 1], contour[:, 0], color='lime', linewidth=1.5, alpha=0.9)
            ax.set_xlabel("Pixel X")
            ax.set_ylabel("Pixel Y")

        fig.suptitle(
            f"Highlight #{rank+1} | Site {site_id} | "
            f"Lon={center_lon:.3f}\u00b0 Lat={center_lat:.3f}\u00b0 | "
            f"Mean Dev={float(mean_devs[tidx]):.4f}",
            fontsize=12)
        plt.tight_layout()
        fname_base = f"highlight_{rank+1:02d}_site_{site_id}"
        plt.savefig(os.path.join(highlights_dir, f"{fname_base}.png"), dpi=200)
        plt.close()

        # --- Save raw panel images (no axes, for TikZ) ---
        raw_dir = os.path.join(highlights_dir, fname_base)
        os.makedirs(raw_dir, exist_ok=True)

        # WAC background
        wac_norm = ((wac - wac.min()) / (wac.max() - wac.min() + 1e-9) * 255).astype(np.uint8)
        PILImage.fromarray(wac_norm, 'L').save(os.path.join(raw_dir, "wac.png"))

        # Overlay maps as RGBA (transparent outside the 128x128 region)
        overlay_specs = [
            ('deviation', dev_embed, 'RdBu_r', -vabs, vabs),
            ('loss_full', lf_embed, 'magma', float(np.nanmin(lf_embed)), float(np.nanmax(lf_embed))),
            ('loss_loo', ll_embed, 'magma', float(np.nanmin(ll_embed)), float(np.nanmax(ll_embed))),
        ]
        for oname, odata, cmap_name, vmin, vmax in overlay_specs:
            cmap = plt.get_cmap(cmap_name)
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
            rgba = cmap(norm(np.nan_to_num(odata, nan=0.0)))  # [H, W, 4]
            # Set alpha=0 where original data was NaN (outside 128x128 region)
            nan_mask = np.isnan(odata)
            rgba[nan_mask, 3] = 0.0
            rgba[~nan_mask, 3] = overlay_alpha
            rgba_uint8 = (rgba * 255).astype(np.uint8)
            PILImage.fromarray(rgba_uint8, 'RGBA').save(os.path.join(raw_dir, f"{oname}.png"))

        # Swirl mask contour as transparent overlay
        fig_c, ax_c = plt.subplots(figsize=(crop_w / 100, crop_h / 100), dpi=100)
        ax_c.set_xlim(0, crop_w)
        ax_c.set_ylim(crop_h, 0)
        for contour in contours:
            ax_c.plot(contour[:, 1], contour[:, 0], color='lime', linewidth=1.5)
        ax_c.axis('off')
        fig_c.patch.set_alpha(0)
        ax_c.patch.set_alpha(0)
        fig_c.savefig(os.path.join(raw_dir, "contour.png"), dpi=100,
                       transparent=True, bbox_inches='tight', pad_inches=0)
        plt.close(fig_c)

        # --- Generate TikZ .tex file ---
        tex_content = rf"""\documentclass[border=1pt]{{standalone}}
\usepackage{{tikz}}
\usepackage{{graphicx}}
\begin{{document}}
\begin{{tikzpicture}}
  % Panel 1: LOO Deviation
  \begin{{scope}}[xshift=0cm]
    \node[anchor=south west, inner sep=0] (wac1) at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/wac.png}}}};
    \node[anchor=south west, inner sep=0] at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/deviation.png}}}};
    \node[anchor=south west, inner sep=0] at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/contour.png}}}};
    \node[anchor=south, font=\small\bfseries] at (2.5,5.1) {{LOO Deviation}};
  \end{{scope}}
  % Panel 2: Full Recon Loss
  \begin{{scope}}[xshift=5.5cm]
    \node[anchor=south west, inner sep=0] at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/wac.png}}}};
    \node[anchor=south west, inner sep=0] at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/loss_full.png}}}};
    \node[anchor=south west, inner sep=0] at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/contour.png}}}};
    \node[anchor=south, font=\small\bfseries] at (2.5,5.1) {{Full Recon Loss}};
  \end{{scope}}
  % Panel 3: LOO Recon Loss
  \begin{{scope}}[xshift=11cm]
    \node[anchor=south west, inner sep=0] at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/wac.png}}}};
    \node[anchor=south west, inner sep=0] at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/loss_loo.png}}}};
    \node[anchor=south west, inner sep=0] at (0,0) {{\includegraphics[width=5cm]{{{fname_base}/contour.png}}}};
    \node[anchor=south, font=\small\bfseries] at (2.5,5.1) {{LOO Recon Loss (w/o {patch_data['driver_mod']})}};
  \end{{scope}}
  % Caption
  \node[anchor=north, font=\footnotesize] at (8.25,-0.2) {{Site {site_id} | Lon={center_lon:.3f}\textdegree{{}} Lat={center_lat:.3f}\textdegree{{}} | Mean Dev={float(mean_devs[tidx]):.4f}}};
\end{{tikzpicture}}
\end{{document}}
"""
        with open(os.path.join(highlights_dir, f"{fname_base}.tex"), "w") as f:
            f.write(tex_content)

        highlight_info.append({
            'rank': rank + 1,
            'site': site_id,
            'lon': center_lon,
            'lat': center_lat,
            'mean_deviation': float(mean_devs[tidx]),
            'max_deviation': float(devs[tidx].max()),
        })

    with open(os.path.join(highlights_dir, "highlight_summary.json"), "w") as f:
        json.dump(highlight_info, f, indent=4)

    tc.info(f"Saved {top_k} anomaly highlights to {highlights_dir}")


WAC_MOSAIC_PATH = "/home/tsa/lunar-data/global100m/wac/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif"


def _save_overlays_on_wac_mosaic(output_dir: str):
    """Overlay the transparent overlay PNGs onto a crop of the global WAC mosaic.

    Reads ``overlay_bounds.json`` to determine the geographic extent, crops the
    corresponding region from the WAC mosaic TIF, rescales each overlay to
    match, and alpha-composites them together.

    Args:
        output_dir: Directory that contains the ``overlay_*.png`` files and
            ``overlay_bounds.json`` produced by :func:`_save_overlay_pngs`.
            Composited results are written back into the same directory as
            ``wac_overlay_{name}.png``.
    """
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    bounds_path = os.path.join(output_dir, "overlay_bounds.json")
    if not os.path.exists(bounds_path):
        tc.warning("No overlay_bounds.json found, skipping WAC mosaic overlay.")
        return

    with open(bounds_path) as f:
        bounds = json.load(f)

    lon_min, lon_max = bounds['lon_min'], bounds['lon_max']
    lat_min, lat_max = bounds['lat_min'], bounds['lat_max']

    # WAC mosaic covers -180..180 lon, -90..90 lat
    # Size: 109164 x 54582  =>  ppd_x = 109164/360, ppd_y = 54582/180
    wac_img = Image.open(WAC_MOSAIC_PATH)
    wac_w, wac_h = wac_img.size  # (109164, 54582)
    ppd_x = wac_w / 360.0
    ppd_y = wac_h / 180.0

    # Convert lon/lat bounds to pixel coordinates in the mosaic
    # Pixel (0,0) is top-left = (-180, 90)
    px_left = int(round((lon_min + 180.0) * ppd_x))
    px_right = int(round((lon_max + 180.0) * ppd_x))
    px_top = int(round((90.0 - lat_max) * ppd_y))
    px_bottom = int(round((90.0 - lat_min) * ppd_y))

    # Clamp to image bounds
    px_left = max(0, min(px_left, wac_w - 1))
    px_right = max(px_left + 1, min(px_right, wac_w))
    px_top = max(0, min(px_top, wac_h - 1))
    px_bottom = max(px_top + 1, min(px_bottom, wac_h))

    wac_crop = wac_img.crop((px_left, px_top, px_right, px_bottom))
    crop_w, crop_h = wac_crop.size

    # Convert WAC crop (grayscale 'L') to RGBA for compositing
    wac_rgba = wac_crop.convert('RGBA')

    overlay_names = ['deviation', 'loss_full', 'loss_loo']
    for name in overlay_names:
        overlay_path = os.path.join(output_dir, f"overlay_{name}.png")
        if not os.path.exists(overlay_path):
            tc.warning(f"Overlay {overlay_path} not found, skipping.")
            continue

        overlay = Image.open(overlay_path).convert('RGBA')
        # Rescale overlay to match the WAC crop size (preserving geographic alignment)
        overlay_resized = overlay.resize((crop_w, crop_h), Image.LANCZOS)

        # Composite: overlay on top of WAC
        composite = Image.alpha_composite(wac_rgba, overlay_resized)
        out_path = os.path.join(output_dir, f"wac_overlay_{name}.png")
        composite.save(out_path)
        tc.info(f"Saved WAC mosaic overlay: {out_path} ({crop_w}x{crop_h} px)")


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_pretrained_model(device=device)
    patches_per_side = PATCHES_PER_SIDE  # 16

    # Configuration
    target_mod = "wac" # The modality we want to predict and analyze; we will see how much the prediction degrades when we remove the driver modality (anomaly analysis)
    driver_mod = "titan" # The modality we suspect has the most influence on the target; we will do LOO by removing this driver modality to see where it causes the biggest prediction degradation (anomaly)

    if target_mod not in model.modality_info or driver_mod not in model.modality_info:
        tc.error(f"Selected modalities {target_mod} or {driver_mod} not in model.")
        return

    output_dir = "tb_logs/experiments/exp8_anomaly"
    os.makedirs(output_dir, exist_ok=True)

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

    # Collect per-patch results as tensors (saved as .pt)
    # Each sample produces: patch_coords [16,16,2], deviation [16,16], loss_full [16,16],
    #                        loss_loo [16,16], kl_div [16,16]
    patch_coords_list = []   # [N, 16, 16, 2] lonlat per patch (NaN if unparsed)
    patch_deviation_list = []  # [N, 16, 16]
    patch_loss_full_list = []  # [N, 16, 16]
    patch_loss_loo_list = []   # [N, 16, 16]
    patch_kl_div_list = []     # [N, 16, 16]
    patch_lrs_list = []        # [N, 16, 16] Latent Representational Shift
    patch_wac_list = []        # [N, 128, 128] raw WAC images
    patch_swirl_mask_list = [] # [N, 128, 128] swirl mask images
    patch_site_ids = []        # [N] site id strings
    patch_meta = []            # [N] dicts with site_type, site_id, point_idx, data_root for larger crops

    all_sample_results = []  # small per-sample aggregates (saved as JSON)

    tc.info(f"Running Patch-Level Anomaly Analysis: Target={target_mod}, Driver={driver_mod}")

    for site_type, ids in all_sites.items():
        root = os.path.join(data_dir, site_type)
        DatasetClass = RainerGammaData if site_type == 'rainer-gamma' else SwirlData

        for site_id in ids:
            tc.info(f"Processing Site: {site_id}")
            # Normalise exactly like training unless --no_transform is given (diagnostic only).
            dataset = DatasetClass(root, site_id, model.modality_info, img_size=128, stride=64,
                                   transform=None if NO_TRANSFORM else transformation_dict[site_id])

            # Load swirl mask for this site (may not be in model modalities)
            mask_prefix = "rainer_gamma" if site_type == 'rainer-gamma' else "swirl"
            mask_dir = os.path.join(root, "masks", f"{mask_prefix}_{site_id}")
            site_swirl_mask = None
            try:
                site_swirl_mask = load_swirl_mask(mask_dir)  # full-size bool tensor
            except Exception as e:
                tc.warning(f"No swirl mask for site {site_id}: {e}")
            loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False, num_workers=2)

            site_anomaly_maps = []  # [N, 16, 16] anomaly score grids
            site_coords = []
            site_sample_counter = 0  # tracks dataset index for swirl mask cropping

            for batch in tqdm.tqdm(loader, desc=f"Site {site_id}", leave=False):
                # Move to device
                batch = {mod: {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in d.items()} for mod, d in batch.items()}

                # Ground truth tokens for target modality [B, 256]
                gt_tokens = get_gt_tokens(model, batch, target_mod)

                # Full prediction (all modalities except target) -> [B, 256]
                pred_full, logits_full, latent_full = predict_target_tokens(model, batch, target_mod, exclude_mods=[])

                # LOO prediction (without driver) -> [B, 256]
                pred_loo, logits_loo, latent_loo = predict_target_tokens(model, batch, target_mod, exclude_mods=[driver_mod])

                B = gt_tokens.shape[0]

                # Per-token cross-entropy loss as error signal (more granular than argmax match)
                ce_loss = torch.nn.CrossEntropyLoss(reduction='none')

                # logits: [B, num_tokens, vocab] -> reshape for CE: [B*num_tokens, vocab]
                # gt_tokens: [B, num_tokens] -> [B*num_tokens]
                loss_full = ce_loss(logits_full.reshape(-1, logits_full.shape[-1]), gt_tokens.reshape(-1).long())
                loss_loo = ce_loss(logits_loo.reshape(-1, logits_loo.shape[-1]), gt_tokens.reshape(-1).long())

                # Reshape back to [B, num_tokens]
                loss_full = loss_full.reshape(B, -1)
                loss_loo = loss_loo.reshape(B, -1)

                # Per-patch LOO deviation: how much worse is prediction without the driver?
                patch_deviation = (loss_loo - loss_full)  # [B, num_tokens]

                # KL divergence: how much does removing the driver change the
                # model's full prediction distribution? KL(full || loo) per token.
                log_p_loo = torch.nn.functional.log_softmax(logits_loo, dim=-1)
                p_full = torch.softmax(logits_full, dim=-1)
                kl_div = torch.nn.functional.kl_div(
                    log_p_loo, p_full, reduction='none', log_target=False
                ).sum(dim=-1)  # [B, num_tokens]

                # Latent Representational Shift: Euclidean distance between
                # decoder hidden states before the logit head.
                lrs = torch.norm(latent_full - latent_loo, dim=-1)  # [B, num_tokens]

                # Reshape all to [B, 16, 16]
                dev_maps = patch_deviation.cpu().reshape(B, patches_per_side, patches_per_side)
                lf_maps = loss_full.cpu().reshape(B, patches_per_side, patches_per_side)
                ll_maps = loss_loo.cpu().reshape(B, patches_per_side, patches_per_side)
                kl_maps = kl_div.cpu().reshape(B, patches_per_side, patches_per_side)
                lrs_maps = lrs.cpu().reshape(B, patches_per_side, patches_per_side)

                for i in range(B):
                    # Parse image center position
                    pos_text = batch["pos"]["text"][i]
                    try:
                        center_lon, center_lat = parse_position(pos_text)
                        coords = torch.from_numpy(patch_lonlat(center_lon, center_lat))  # [16,16,2]
                    except Exception as e:
                        tc.warning(f"Failed to parse position '{pos_text}': {e}")
                        center_lon, center_lat = None, None
                        coords = torch.full((patches_per_side, patches_per_side, 2), float('nan'))

                    # Collect raw WAC image [128, 128]
                    wac_img = batch['wac']['tensor'][i, 0].cpu()  # [128, 128]
                    patch_wac_list.append(wac_img)

                    # Crop swirl mask to match this sample's grid position
                    if site_swirl_mask is not None and site_sample_counter + i < len(dataset.points):
                        pt = dataset.points[site_sample_counter + i]
                        x0, y0 = int(pt[0]), int(pt[1])
                        mask_crop = site_swirl_mask[y0:y0+128, x0:x0+128].float()
                    else:
                        mask_crop = torch.zeros(128, 128)
                    patch_swirl_mask_list.append(mask_crop)
                    pt = dataset.points[site_sample_counter + i] if (site_sample_counter + i) < len(dataset.points) else torch.tensor([0, 0])
                    patch_meta.append({
                        'site_type': site_type, 'site_id': site_id,
                        'crop_origin': (int(pt[0]), int(pt[1])), 'data_root': root,
                    })

                    # Append tensors
                    patch_coords_list.append(coords)
                    patch_deviation_list.append(dev_maps[i])
                    patch_loss_full_list.append(lf_maps[i])
                    patch_loss_loo_list.append(ll_maps[i])
                    patch_kl_div_list.append(kl_maps[i])
                    patch_lrs_list.append(lrs_maps[i])
                    patch_site_ids.append(site_id)

                    # Per-sample aggregate (small, stays as JSON)
                    all_sample_results.append({
                        'lon': center_lon, 'lat': center_lat, 'site': site_id,
                        'mean_deviation': float(dev_maps[i].mean()),
                        'max_deviation': float(dev_maps[i].max()),
                        'mean_loss_full': float(lf_maps[i].mean()),
                        'mean_loss_loo': float(ll_maps[i].mean()),
                        'kl_divergence': float(kl_maps[i].mean()),
                        'lrs': float(lrs_maps[i].mean()),
                    })

                    # For per-site visualization
                    if center_lon is not None:
                        site_anomaly_maps.append(dev_maps[i].numpy())
                        site_coords.append((center_lon, center_lat))

                site_sample_counter += B

            # Per-site visualization at patch-level geographic resolution
            # Gather this site's indices from the accumulated lists
            site_idxs = [j for j, s in enumerate(patch_site_ids) if s == site_id and not torch.isnan(patch_coords_list[j][0, 0, 0])]
            if site_idxs:
                s_coords = torch.stack([patch_coords_list[j] for j in site_idxs])  # [N,16,16,2]
                s_devs = torch.stack([patch_deviation_list[j] for j in site_idxs])  # [N,16,16]
                s_lf = torch.stack([patch_loss_full_list[j] for j in site_idxs])
                s_ll = torch.stack([patch_loss_loo_list[j] for j in site_idxs])

                p_lons = s_coords[..., 0].flatten().numpy()
                p_lats = s_coords[..., 1].flatten().numpy()

                fig, axes = plt.subplots(1, 3, figsize=(8, 20))

                sc0 = axes[0].scatter(p_lons, p_lats, c=s_devs.flatten().numpy(), cmap='RdBu_r', s=4, marker='s')
                axes[0].set_title("LOO Deviation\n(loss_loo - loss_full)")
                plt.colorbar(sc0, ax=axes[0])

                sc1 = axes[1].scatter(p_lons, p_lats, c=s_lf.flatten().numpy(), cmap='magma', s=4, marker='s')
                axes[1].set_title("Full Recon Loss\n(all modalities)")
                plt.colorbar(sc1, ax=axes[1])

                sc2 = axes[2].scatter(p_lons, p_lats, c=s_ll.flatten().numpy(), cmap='magma', s=4, marker='s')
                axes[2].set_title(f"LOO Recon Loss\n(without {driver_mod})")
                plt.colorbar(sc2, ax=axes[2])

                for ax in axes:
                    ax.set_xlabel("Longitude (°)")
                    ax.set_ylabel("Latitude (°)")
                    ax.set_aspect('equal')

                fig.suptitle(f"Patch-Level Anomaly - Site {site_id} | Target: {target_mod} | Driver: {driver_mod}", fontsize=13)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"site_{site_id}_patch_anomaly.png"), dpi=150)
                plt.close()

    # --- Save results ---
    # Small per-sample aggregates -> JSON (add Z-scores after computation)
    if all_sample_results:
        with open(os.path.join(output_dir, "anomaly_sample_results.json"), "w") as f:
            json.dump(all_sample_results, f, indent=4)
        tc.info(f"Saved {len(all_sample_results)} sample results to JSON")

    # Large per-patch tensors -> .pt
    N = len(patch_deviation_list)
    if N > 0:
        patch_data = {
            'coords': torch.stack(patch_coords_list),       # [N, 16, 16, 2]
            'deviation': torch.stack(patch_deviation_list),  # [N, 16, 16]
            'loss_full': torch.stack(patch_loss_full_list),  # [N, 16, 16]
            'loss_loo': torch.stack(patch_loss_loo_list),    # [N, 16, 16]
            'kl_div': torch.stack(patch_kl_div_list),        # [N, 16, 16]
            'lrs': torch.stack(patch_lrs_list),              # [N, 16, 16]
            'wac_imgs': torch.stack(patch_wac_list),         # [N, 128, 128]
            'swirl_masks': torch.stack(patch_swirl_mask_list),  # [N, 128, 128]
            'site_ids': patch_site_ids,                      # list[str] length N
            'meta': patch_meta,                                # list[dict] length N
            'target_mod': target_mod,
            'driver_mod': driver_mod,
            'modality_info': model.modality_info,
        }
        torch.save(patch_data, os.path.join(output_dir, "anomaly_patch_results.pt"))
        tc.info(f"Saved {N} samples x {patches_per_side}x{patches_per_side} patch results to .pt")

    # Filter to samples with valid coordinates
    valid_mask = ~torch.isnan(patch_data['coords'][:, 0, 0, 0]) if N > 0 else torch.zeros(0, dtype=torch.bool)

    # --- Swirl-Relative Z-Score ---
    if valid_mask.any():
        zscore_maps = _compute_swirl_zscore(patch_data, valid_mask, fields=['deviation', 'kl_div', 'lrs'])
        for k, v in zscore_maps.items():
            patch_data[k] = v
        # Re-save .pt with Z-scores included
        torch.save(patch_data, os.path.join(output_dir, "anomaly_patch_results.pt"))
        tc.info("Re-saved .pt with Z-score fields")

    # Global geographic visualization at patch resolution
    if valid_mask.any():
        g_coords = patch_data['coords'][valid_mask]       # [M, 16, 16, 2]
        g_devs = patch_data['deviation'][valid_mask]       # [M, 16, 16]
        g_lf = patch_data['loss_full'][valid_mask]
        g_kl = patch_data['kl_div'][valid_mask]
        g_lrs = patch_data['lrs'][valid_mask]

        g_lons = g_coords[..., 0].flatten().numpy()
        g_lats = g_coords[..., 1].flatten().numpy()

        # Base panels: deviation, full loss, KL, LRS  (4)
        # + Z-score panels if available: deviation_z, kl_z, lrs_z  (3)
        has_zscore = 'deviation_zscore' in patch_data and 'lrs_zscore' in patch_data
        n_panels = 7 if has_zscore else 4

        fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))

        sc0 = axes[0].scatter(g_lons, g_lats, c=g_devs.flatten().numpy(), cmap='RdBu_r', s=2, marker='s')
        plt.colorbar(sc0, ax=axes[0], label='LOO Deviation')
        axes[0].set_title("LOO Deviation\n(loss_loo - loss_full)")

        sc1 = axes[1].scatter(g_lons, g_lats, c=g_lf.flatten().numpy(), cmap='magma', s=2, marker='s')
        plt.colorbar(sc1, ax=axes[1], label='Loss (Full)')
        axes[1].set_title("Full Reconstruction Loss")

        sc2 = axes[2].scatter(g_lons, g_lats, c=g_kl.flatten().numpy(), cmap='magma', s=2, marker='s')
        plt.colorbar(sc2, ax=axes[2], label='KL Divergence')
        axes[2].set_title("KL Divergence\n(full || LOO)")

        sc3 = axes[3].scatter(g_lons, g_lats, c=g_lrs.flatten().numpy(), cmap='viridis', s=2, marker='s')
        plt.colorbar(sc3, ax=axes[3], label='LRS (L2)')
        axes[3].set_title("Latent Representational Shift\n||latent_full - latent_loo||")

        if has_zscore:
            from matplotlib.colors import TwoSlopeNorm

            dev_z_vals = patch_data['deviation_zscore'][valid_mask].flatten().numpy()
            vabs = max(abs(np.nanpercentile(dev_z_vals, 1)), abs(np.nanpercentile(dev_z_vals, 99)))
            sc4 = axes[4].scatter(g_lons, g_lats, c=dev_z_vals, cmap='RdBu_r', s=2, marker='s',
                                  norm=TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs))
            plt.colorbar(sc4, ax=axes[4], label='Z-score')
            axes[4].set_title("Deviation Z-score\n(rel. off-swirl)")

            kl_z_vals = patch_data['kl_div_zscore'][valid_mask].flatten().numpy()
            sc5 = axes[5].scatter(g_lons, g_lats, c=kl_z_vals, cmap='inferno', s=2, marker='s')
            plt.colorbar(sc5, ax=axes[5], label='Z-score')
            axes[5].set_title("KL Divergence Z-score\n(rel. off-swirl)")

            lrs_z_vals = patch_data['lrs_zscore'][valid_mask].flatten().numpy()
            sc6 = axes[6].scatter(g_lons, g_lats, c=lrs_z_vals, cmap='viridis', s=2, marker='s')
            plt.colorbar(sc6, ax=axes[6], label='Z-score')
            axes[6].set_title("LRS Z-score\n(rel. off-swirl)")

        for ax in axes:
            ax.set_xlabel("Longitude (°)")
            ax.set_ylabel("Latitude (°)")
            ax.grid(True, alpha=0.3)

        fig.suptitle(f"Global Patch-Level Anomaly Map | Target: {target_mod} | Driver: {driver_mod}", fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "global_patch_anomaly.png"), dpi=150)
        plt.close()

    # --- TikZ export of KL divergence scatter ---
    if valid_mask.any():
        _export_kl_div_tikz(patch_data, valid_mask, output_dir)

    # --- TikZ export of LOO deviation scatter ---
    if valid_mask.any():
        _export_deviation_tikz(patch_data, valid_mask, output_dir)

    # --- Transparent overlay PNGs for WAC basemap ---
    if valid_mask.any():
        _save_overlay_pngs(patch_data, valid_mask, output_dir)

    # --- Overlay on global WAC mosaic TIF ---
    #if valid_mask.any():
    #    _save_overlays_on_wac_mosaic(output_dir)

    # --- Highlight most anomalous patches ---
    if valid_mask.any():
        _save_anomaly_highlights(patch_data, valid_mask, output_dir, top_k=10)

    tc.success(f"Experiment 8 finished. Results saved in {output_dir}")


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--no_transform", action="store_true", help="DIAGNOSTIC ONLY: feed un-normalised tiles (reproduces the pre-revision behaviour)")
    NO_TRANSFORM = _ap.parse_args().no_transform
    main()
