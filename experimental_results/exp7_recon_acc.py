import os
import sys
import re
import math
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import json
import tqdm
from typing import Dict, List, Any

from trainModel import MaeModel
from experiment_utils import load_pretrained_model, get_dataloader, tc

# Class-based TorchMetrics for correct dataset-level aggregation
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
from torchmetrics import MeanSquaredError

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def denormalize_tensor(x: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    """Reverse ``transforms.Normalize`` applied with the given per-modality stats.

    ``transforms.Normalize`` computes ``output = (input - mean) / std``, so the
    inverse is ``input = output * std + mean``.

    Args:
        x (torch.Tensor): Normalised tensor of shape ``(B, C, H, W)`` or
            ``(C, H, W)``.
        stats (torch.Tensor): 1-D tensor ``[mean, std]`` for single-channel
            modalities, or shape ``(2, C)`` for multi-channel modalities where
            ``stats[0]`` is the per-channel mean and ``stats[1]`` is the
            per-channel std.

    Returns:
        torch.Tensor: Denormalised tensor with the same shape as *x*.
    """
    if stats.dim() == 1 and stats.shape[0] == 2:
        # Single-channel: stats = [mean, std]
        mean = stats[0]
        std  = stats[1]
    else:
        # Multi-channel: stats shape (2, C) → reshape to (1, C, 1, 1)
        mean = stats[0].view(1, -1, 1, 1)
        std  = stats[1].view(1, -1, 1, 1)

    return x.float() * std.to(x.device) + mean.to(x.device)

# Regex for the coordinate format: long=303°42'28.17"E lat=21°53'46.34"N
# Seconds use \d+(?:\.\d+)? to accept only valid decimals (e.g. rejects '5.9.9'). 
_COORD_RE = re.compile(
    r"long=(?P<lon_d>\d+)°(?P<lon_m>\d+)'(?P<lon_s>\d+(?:\.\d+)?)\"(?P<lon_dir>[EW])"
    r"\s+"
    r"lat=(?P<lat_d>\d+)°(?P<lat_m>\d+)'(?P<lat_s>\d+(?:\.\d+)?)\"(?P<lat_dir>[NS])"
)

def _dms_to_decimal(deg: float, minutes: float, seconds: float, direction: str) -> float:
    """Convert degrees/minutes/seconds + cardinal direction to signed decimal degrees.

    Out-of-range components from malformed model predictions are clamped so the
    resulting MAE stays bounded: minutes/seconds are clamped to ``[0, 60)``,
    latitudes (N/S) to magnitude ``<= 90``, and longitudes (E/W) wrapped into
    ``[0, 360)`` before applying the sign from the cardinal direction.
    """
    minutes = min(max(minutes, 0.0), 60.0 - 1e-9)
    seconds = min(max(seconds, 0.0), 60.0 - 1e-9)
    decimal = deg + minutes / 60.0 + seconds / 3600.0
    if direction in ("N", "S"):
        decimal = min(decimal, 90.0)
    else:  # E, W
        decimal = decimal % 360.0
    if direction in ("S", "W"):
        decimal = -decimal
    return decimal

def parse_coord_string(s: str):
    """Parse a coordinate string to ``(lon_decimal, lat_decimal)`` or ``None``.

    Expected format: ``long=303°42'28.17"E lat=21°53'46.34"N``

    Args:
        s (str): Coordinate string to parse.

    Returns:
        tuple[float, float] | None: ``(longitude, latitude)`` in decimal degrees,
        or ``None`` if the string does not match the expected regex format.
        Out-of-range numeric components are clamped by ``_dms_to_decimal``
        rather than treated as parse failures.
    """
    m = _COORD_RE.search(s)
    if m is None:
        return None
    try:
        lon = _dms_to_decimal(float(m["lon_d"]), float(m["lon_m"]), float(m["lon_s"]), m["lon_dir"])
        lat = _dms_to_decimal(float(m["lat_d"]), float(m["lat_m"]), float(m["lat_s"]), m["lat_dir"])
    except (ValueError, TypeError):
        return None
    return lon, lat


def _lon_angular_distance(lon_pred: float, lon_true: float) -> float:
    """Wrapped angular distance between two longitudes, in ``[0, 180]`` degrees."""
    d = abs(lon_pred - lon_true) % 360
    return min(d, 360 - d)

def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compute the great-circle distance between two points in kilometres.

    Args:
        lon1 (float): Longitude of point 1 (decimal degrees).
        lat1 (float): Latitude  of point 1 (decimal degrees).
        lon2 (float): Longitude of point 2 (decimal degrees).
        lat2 (float): Latitude  of point 2 (decimal degrees).

    Returns:
        float: Distance in kilometres.
    """
    R = 1737.4  # Moon radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi  = math.radians(lat2 - lat1)
    dlam  = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

def levenshtein_distance(s1: str, s2: str) -> int:
    """ Compute the Levenshtein distance between two strings.

    Args:
        s1 (str): First string.
        s2 (str): Second string.

    Returns:
        int: The Levenshtein distance between s1 and s2.
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


class ReconstructionEvaluator:
    def __init__(self, device: torch.device, modality_stats: Dict[str, tuple]):
        """ Initialize the ReconstructionEvaluator.

        Metric objects are created lazily per modality on first update.
        Calling :meth:`update_image_metrics` / :meth:`update_text_metrics`
        accumulates state across batches; :meth:`compute` finalises dataset-level
        aggregates in a single pass.

        Predictions and ground-truth tensors are denormalised back to ``[0, 1]``
        before any metric is computed, so ``data_range=1.0`` is used for all
        image modalities.

        Args:
            device (torch.device): Device to run the metrics on.
            modality_stats (Dict[str, tuple]): Per-modality ``(mean, std)`` used
                during dataset normalisation.  The same format as
                ``overall_statistics.pt``: ``{mod: (mean, std)}``.
        """
        self.device = device
        self.modality_stats = modality_stats

        # Image metric objects, keyed by modality name (lazily initialised)
        self._ssim: Dict[str, StructuralSimilarityIndexMeasure] = {}
        self._psnr: Dict[str, PeakSignalNoiseRatio] = {}
        self._mse:  Dict[str, MeanSquaredError] = {}

        # Optional per-modality fill / sentinel value in *physical* units.
        # Pixels matching this value in the ground truth are treated as
        # invalid (e.g. nodata regions for brightness_temperature, where the
        # raw product encodes missing data as the global min). When set, RMSE
        # and PSNR are accumulated only over valid pixels; for SSIM, the
        # prediction is patched to equal the ground truth on fill pixels so
        # those constant regions contribute neutral structural agreement
        # instead of large structured errors.
        self._fill_values: Dict[str, float] = {}
        # Custom accumulators for masked MSE: per-modality (sum_sq_err, n_valid)
        self._masked_sse: Dict[str, float] = {}
        self._masked_n:   Dict[str, int]   = {}
        self._masked_fill_frac: Dict[str, List[float]] = {}

        # Text metric objects, keyed by modality name (lazily initialised)
        # Coordinate-based errors (lists of per-sample values)
        self._coord_dist_km:  Dict[str, List[float]] = {}  # geodesic distance [km]
        self._coord_mae_lon:  Dict[str, List[float]] = {}  # MAE longitude [deg]
        self._coord_mae_lat:  Dict[str, List[float]] = {}  # MAE latitude  [deg]
        self._lev_scores:     Dict[str, List[float]] = {}  # normalised Levenshtein

    def set_data_ranges(self, ranges: Dict[str, Dict[str, float]]) -> None:
        """Supply per-modality physical value ranges for correct metric computation.

        Should be called after :func:`extract_and_save_dataset_stats` and before
        the first :meth:`update_image_metrics` call.

        Args:
            ranges (Dict[str, Dict[str, float]]): Output of
                :func:`extract_and_save_dataset_stats`.  Each entry must contain
                ``'min'`` and ``'max'`` keys.
        """
        self._data_ranges: Dict[str, float] = {
            mod: float(v["max"]) - float(v["min"])
            for mod, v in ranges.items()
            if "min" in v and "max" in v
        }

    def set_fill_values(self, fill_values: Dict[str, float]) -> None:
        """Register per-modality fill / nodata sentinel values (physical units).

        Pixels in the ground truth equal to ``fill_values[mod]`` are treated as
        invalid for ``mod``: excluded from RMSE/PSNR, and patched to the ground
        truth in the prediction before SSIM so they don't contribute structured
        errors. Must be called before the first :meth:`update_image_metrics`.
        """
        self._fill_values = dict(fill_values)

    def _init_image_metrics(self, modality: str) -> None:
        """Lazily create metric objects for an image modality.

        Uses the physical data range (max - min) supplied via
        :meth:`set_data_ranges` when available; falls back to ``1.0``.
        """
        if modality not in self._ssim:
            d_range = getattr(self, "_data_ranges", {}).get(modality, 1.0)
            self._ssim[modality] = StructuralSimilarityIndexMeasure(data_range=d_range).to(self.device)
            self._psnr[modality] = PeakSignalNoiseRatio(data_range=d_range).to(self.device)
            self._mse[modality]  = MeanSquaredError().to(self.device)

    def _init_text_metrics(self, modality: str) -> None:
        """Lazily create accumulator lists for a text modality."""
        if modality not in self._lev_scores:
            self._coord_dist_km[modality] = []
            self._coord_mae_lon[modality] = []
            self._coord_mae_lat[modality] = []
            self._lev_scores[modality]    = []

    def _denormalize(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        """Reverse ``transforms.Normalize`` using stored per-modality stats.

        Args:
            x (torch.Tensor): Normalised tensor.
            modality (str): Modality name used to look up stats.

        Returns:
            torch.Tensor: Denormalised tensor in the original physical value range.
        """
        if modality in self.modality_stats:
            return denormalize_tensor(x, self.modality_stats[modality])
        return x.float()

    def update_image_metrics(self, pred: torch.Tensor, gt: torch.Tensor, modality: str) -> None:
        """ Accumulate image reconstruction metrics for one batch.

        Both tensors are denormalised to their physical value range using
        ``output * std + mean`` before updating metric state.

        Args:
            pred (torch.Tensor): Normalised predicted tensor.
            gt (torch.Tensor): Normalised ground truth tensor.
            modality (str): The name of the modality.
        """
        self._init_image_metrics(modality)
        pred_dn = self._denormalize(pred.float(), modality)
        gt_dn   = self._denormalize(gt.float(),   modality)

        if modality in self._fill_values:
            fill = float(self._fill_values[modality])
            valid = (gt_dn - fill).abs() > 1e-3  # tolerance in physical units
            n_valid = int(valid.sum().item())
            n_total = int(valid.numel())
            self._masked_fill_frac.setdefault(modality, []).append(
                1.0 - n_valid / max(n_total, 1)
            )
            if n_valid > 0:
                sse = float(((pred_dn - gt_dn)[valid] ** 2).sum().item())
                self._masked_sse[modality] = self._masked_sse.get(modality, 0.0) + sse
                self._masked_n[modality]   = self._masked_n.get(modality, 0) + n_valid
            # For SSIM: patch pred to equal gt on fill pixels so constant
            # nodata regions contribute neutral agreement instead of
            # structured errors.
            pred_for_ssim = torch.where(valid, pred_dn, gt_dn)
            self._ssim[modality].update(pred_for_ssim, gt_dn)
            # Skip torchmetrics PSNR/MSE for masked modalities — we report
            # masked variants in compute() instead.
            return

        self._ssim[modality].update(pred_dn, gt_dn)
        self._psnr[modality].update(pred_dn, gt_dn)
        self._mse[modality].update(pred_dn, gt_dn)

    def update_text_metrics(self, pred_texts: List[str], gt_texts: List[str], modality: str) -> None:
        """ Accumulate text reconstruction metrics for one batch.

        For the coordinate modality the primary metrics are geodesic distance
        (haversine, km), MAE on longitude and MAE on latitude.  Normalised
        Levenshtein distance is also recorded as a structural fallback for
        samples where coordinate parsing fails.

        Args:
            pred_texts (List[str]): List of predicted text strings.
            gt_texts (List[str]): List of ground truth text strings.
            modality (str): The name of the modality.
        """
        self._init_text_metrics(modality)
        for p, g in zip(pred_texts, gt_texts):
            # Normalised Levenshtein (structural similarity)
            lev = levenshtein_distance(p, g)
            self._lev_scores[modality].append(lev / max(len(g), 1))

            # Coordinate-based metrics. Predictions that fail to parse (regex
            # mismatch or out-of-range components) are excluded here; the
            # parse-failure rate is reported separately via ``coord_parse_rate``.
            gt_coord   = parse_coord_string(g)
            pred_coord = parse_coord_string(p)
            if gt_coord is not None and pred_coord is not None:
                gt_lon,   gt_lat   = gt_coord
                pred_lon, pred_lat = pred_coord
                self._coord_dist_km[modality].append(haversine_km(pred_lon, pred_lat, gt_lon, gt_lat))
                self._coord_mae_lon[modality].append(_lon_angular_distance(pred_lon, gt_lon))
                self._coord_mae_lat[modality].append(abs(pred_lat - gt_lat))

    def compute(self) -> Dict[str, Dict[str, float]]:
        """ Finalise and return dataset-level metrics for all modalities.

        Calls ``.compute()`` on every accumulated TorchMetrics object to obtain
        correctly weighted dataset-level aggregates, then resets all internal
        states.

        Returns:
            Dict[str, Dict[str, float]]: Nested dict ``{modality: {metric: value}}``.
        """
        results: Dict[str, Dict[str, float]] = {}

        for mod in self._ssim:
            ssim_val = float(self._ssim[mod].compute())
            if mod in self._fill_values and mod in self._masked_n:
                n_valid = self._masked_n[mod]
                rmse_val = float((self._masked_sse[mod] / max(n_valid, 1)) ** 0.5)
                d_range = getattr(self, "_data_ranges", {}).get(mod, 1.0)
                psnr_val = float("inf") if rmse_val == 0.0 else float(
                    20.0 * math.log10(d_range / rmse_val)
                )
                fill_fracs = self._masked_fill_frac.get(mod, [])
                results[mod] = {
                    "ssim": ssim_val,
                    "psnr": psnr_val,
                    "rmse": rmse_val,
                    "fill_fraction": float(sum(fill_fracs) / max(len(fill_fracs), 1)),
                    "n_valid_pixels": n_valid,
                }
            else:
                mse_val = self._mse[mod].compute()
                results[mod] = {
                    "ssim": ssim_val,
                    "psnr": float(self._psnr[mod].compute()),
                    "rmse": float(torch.sqrt(mse_val)),
                }
                self._psnr[mod].reset()
                self._mse[mod].reset()
            self._ssim[mod].reset()
        # Reset masked accumulators
        self._masked_sse.clear()
        self._masked_n.clear()
        self._masked_fill_frac.clear()

        for mod in self._lev_scores:
            dist_km = self._coord_dist_km[mod]
            mae_lon = self._coord_mae_lon[mod]
            mae_lat = self._coord_mae_lat[mod]
            n_total = len(self._lev_scores[mod])
            n_parsed = len(dist_km)
            results[mod] = {
                "levenshtein_norm":         float(np.mean(self._lev_scores[mod])) if self._lev_scores[mod] else float("nan"),
                "coord_dist_km":            float(np.mean(dist_km)) if dist_km else float("nan"),
                "coord_mae_lon_deg":        float(np.mean(mae_lon)) if mae_lon else float("nan"),
                "coord_mae_lat_deg":        float(np.mean(mae_lat)) if mae_lat else float("nan"),
                "coord_parse_rate":         n_parsed / max(n_total, 1),
                "coord_parse_failure_rate": (n_total - n_parsed) / max(n_total, 1),
            }
            self._coord_dist_km[mod] = []
            self._coord_mae_lon[mod] = []
            self._coord_mae_lat[mod] = []
            self._lev_scores[mod]    = []

        return results


def save_examples(results: Dict[str, Any], modality_info: Dict, output_dir: str) -> None:
    """Save one example reconstruction (predicted vs. ground truth) per modality.

    For image modalities a side-by-side PNG is written to
    ``<output_dir>/examples/<modality>_example.png``.
    For text modalities both strings are written to
    ``<output_dir>/examples/<modality>_example.txt``.

    Args:
        results (Dict[str, Any]): Output of ``model.predict_step`` for a single batch.
        modality_info (Dict): ``model.modality_info`` mapping.
        output_dir (str): Root experiment output directory.
    """
    examples_dir = os.path.join(output_dir, "examples")
    os.makedirs(examples_dir, exist_ok=True)

    for mod, res in results.items():
        mod_type = modality_info[mod]["type"]

        if mod_type == "img":
            # Take the first sample in the batch; shape: (C, H, W)
            pred_img = res["tensor"][0].cpu().float()
            gt_img   = res["gt_tensor"][0].cpu().float()

            # Clamp to [0, 1] for display regardless of original data range
            pred_np = pred_img.permute(1, 2, 0).numpy() if pred_img.shape[0] > 1 else pred_img.squeeze(0).numpy()
            gt_np   = gt_img.permute(1, 2, 0).numpy()   if gt_img.shape[0] > 1   else gt_img.squeeze(0).numpy()

            cmap = None 
            if mod == 'wac':
                cmap = 'gray'
            elif mod in ['titan', 'iron', 'aluminum', 'calcium', 'pyroxene', 'plagioclase']:
                cmap = 'viridis'
            elif mod in ['brightness_temperature']:
                cmap = 'magma'
            elif mod in ['ibd1']:
                cmap = 'plasma'

            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(gt_np,   cmap=cmap)
            axes[0].set_title("Ground Truth")
            axes[0].axis("off")
            axes[1].imshow(pred_np, cmap=cmap)
            axes[1].set_title("Predicted")
            axes[1].axis("off")
            fig.suptitle(mod)
            fig.tight_layout()
            out_path = os.path.join(examples_dir, f"{mod}_example.png")
            fig.savefig(out_path, dpi=150)
            plt.close(fig)

            out_path_raw = os.path.join(examples_dir, "raw")
            os.makedirs(out_path_raw, exist_ok=True)
            plt.imsave(os.path.join(out_path_raw, f"{mod}_example_pred.png"), pred_np, cmap=cmap)
            plt.imsave(os.path.join(out_path_raw, f"{mod}_example_gt.png"), gt_np, cmap=cmap)

        elif mod_type == "text":
            pred_text = res["text"][0]    if res["text"]    else ""
            gt_text   = res["gt_text"][0] if res["gt_text"] else ""

            out_path = os.path.join(examples_dir, f"{mod}_example.txt")
            with open(out_path, "w") as fh:
                fh.write(f"Ground Truth:\n{gt_text}\n\nPredicted:\n{pred_text}\n")

def extract_and_save_dataset_stats(
    loader,
    modality_info: Dict,
    modality_stats: Dict[str, tuple],
    output_dir: str,
) -> Dict[str, Dict[str, float]]:
    """Compute per-modality value ranges from the test dataset and save them.

    Iterates over every batch in *loader*, denormalises each image modality
    tensor using the supplied ``(mean, std)`` pairs, and accumulates running
    statistics (min, max, mean, std) without keeping all data in memory.

    Results are written to ``<output_dir>/dataset_ranges.json`` and also
    returned so they can be used downstream.

    Args:
        loader: Iterable data loader whose batches have the form
            ``{modality: {"tensor": torch.Tensor, ...}, ...}``.
        modality_info (Dict): ``model.modality_info`` mapping used to identify
            image modalities.
        modality_stats (Dict[str, tuple]): Per-modality ``(mean, std)`` for
            denormalisation.  Text / position modalities without an entry are
            skipped.
        output_dir (str): Directory in which to write ``dataset_ranges.json``.

    Returns:
        Dict[str, Dict[str, float]]: Nested dict
        ``{modality: {min, max, mean, std}}``.
    """
    # Running accumulators: count, sum, sum_of_squares, running_min, running_max
    accum: Dict[str, Any] = {}

    tc.info("Extracting dataset value ranges from test split ...")
    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc="Scanning dataset ranges"):
            for mod, d in batch.items():
                if modality_info.get(mod, {}).get("type") != "img":
                    continue
                if mod not in modality_stats:
                    continue

                # Reverse transforms.Normalize: x_physical = x_normalised * std + mean
                t = denormalize_tensor(d["tensor"].cpu(), modality_stats[mod])  # (B, C, H, W)

                if mod not in accum:
                    accum[mod] = {
                        "count":  0,
                        "sum":    torch.zeros(1, dtype=torch.float64),
                        "sum_sq": torch.zeros(1, dtype=torch.float64),
                        "min":    torch.tensor(float("inf")),
                        "max":    torch.tensor(float("-inf")),
                    }

                flat = t.reshape(-1).double()
                accum[mod]["count"]  += flat.numel()
                accum[mod]["sum"]    += flat.sum()
                accum[mod]["sum_sq"] += (flat ** 2).sum()
                accum[mod]["min"]    = torch.minimum(accum[mod]["min"], flat.min().float())
                accum[mod]["max"]    = torch.maximum(accum[mod]["max"], flat.max().float())

    ranges: Dict[str, Dict[str, float]] = {}
    for mod, a in accum.items():
        n    = a["count"]
        mean = (a["sum"] / n).item()
        var  = max((a["sum_sq"] / n - (a["sum"] / n) ** 2).item(), 0.0)
        ranges[mod] = {
            "min":  float(a["min"]),
            "max":  float(a["max"]),
            "mean": mean,
            "std":  float(var ** 0.5),
        }

    out_path = os.path.join(output_dir, "dataset_ranges.json")
    with open(out_path, "w") as fh:
        json.dump(ranges, fh, indent=4)
    tc.success(f"Dataset ranges saved to {out_path}")

    return ranges


def _save_latex_table(final_metrics: Dict[str, Dict[str, float]], output_dir: str) -> None:
    """Write reconstruction metrics as LaTeX longtable files (one per metric group).

    Two tables are produced:
    - ``metrics_image.tex``  - SSIM / PSNR / RMSE for image modalities
    - ``metrics_text.tex``   - Normalised Levenshtein / WER for text modalities

    Args:
        final_metrics (Dict[str, Dict[str, float]]): Aggregated metrics per modality.
        output_dir (str): Root experiment output directory.
    """
    IMAGE_METRICS = ["ssim", "psnr", "rmse"]
    TEXT_METRICS  = ["coord_dist_km", "coord_mae_lon_deg", "coord_mae_lat_deg", "levenshtein_norm", "coord_parse_failure_rate"]

    image_mods = {m: v for m, v in final_metrics.items() if any(k in v for k in IMAGE_METRICS)}
    text_mods  = {m: v for m, v in final_metrics.items() if any(k in v for k in TEXT_METRICS)}

    def _build_table(mods: Dict, col_keys: List[str], col_labels: List[str], caption: str, label: str) -> str:
        col_fmt = "l" + "r" * len(col_keys)
        header  = " & ".join(["Modality"] + col_labels) + r" \\"
        lines = [
            r"\begin{table}[ht]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{col_fmt}}}",
            r"\toprule",
            header,
            r"\midrule",
        ]
        for mod, scores in sorted(mods.items()):
            row_vals = [rf"{scores.get(k, float('nan')):.4f}" for k in col_keys]
            lines.append(mod.replace("_", r"\_") + " & " + " & ".join(row_vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines)

    if image_mods:
        tex = _build_table(
            image_mods,
            IMAGE_METRICS,
            ["SSIM $\\uparrow$", "PSNR $\\uparrow$", "RMSE $\\downarrow$"],
            "Image Reconstruction Metrics",
            "tab:recon_image",
        )
        with open(os.path.join(output_dir, "metrics_image.tex"), "w") as fh:
            fh.write(tex + "\n")

    if text_mods:
        tex = _build_table(
            text_mods,
            TEXT_METRICS,
            ["Dist.\\ (km) $\\downarrow$", "MAE Lon.\\ (deg) $\\downarrow$", "MAE Lat.\\ (deg) $\\downarrow$", "Norm.\\ Levenshtein $\\downarrow$", "Parse Fail Rate $\\downarrow$"],
            "Text Reconstruction Metrics",
            "tab:recon_text",
        )
        with open(os.path.join(output_dir, "metrics_text.tex"), "w") as fh:
            fh.write(tex + "\n")


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_pretrained_model(device=device)
    model.eval()
    
    # Use all modalities including 'pos' but excluding 'swirl-mask'
    modalities = [m for m in model.modality_info.keys() if m != 'swirl-mask']
    
    tc.info("Running Experiment 7: Reconstruction Accuracy Evaluation")
    output_dir = "tb_logs/experiments/exp7_acc"
    os.makedirs(output_dir, exist_ok=True)
    
    loader = get_dataloader(modalities, batch_size=5, split='test')

    # Load the per-modality (mean, std) used during dataset normalisation.
    # Format matches overall_statistics.pt: {mod: (mean, std)}
    # You can also override individual entries below if needed.
    stats_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "transformations", "overall_statistics.pt"
    )
    modality_stats: Dict[str, tuple] = torch.load(stats_path, weights_only=True)
    # Example manual override: modality_stats["wac"] = (0.3, 0.25)

    evaluator = ReconstructionEvaluator(device, modality_stats)
    tokenizer_evaluator = ReconstructionEvaluator(device, modality_stats)

    # Extract physical value ranges from the test dataset.
    # These are used to set the correct data_range for SSIM / PSNR.
    dataset_ranges = extract_and_save_dataset_stats(loader, model.modality_info, modality_stats, output_dir)
    evaluator.set_data_ranges(dataset_ranges)
    tokenizer_evaluator.set_data_ranges(dataset_ranges)

    # Register fill / nodata sentinel values so masked metrics are reported
    # only over valid pixels. brightness_temperature in this dataset encodes
    # nodata regions as the global minimum; without masking, those constant
    # patches dominate the RMSE and produce misleadingly bad numbers (the
    # tokenizer-only ceiling has no such issue, which is what made the gap
    # between Tables 2 and 3 diagnosable in the first place).
    fill_values: Dict[str, float] = {}
    if "brightness_temperature" in dataset_ranges:
        fill_values["brightness_temperature"] = float(dataset_ranges["brightness_temperature"]["min"])
    evaluator.set_fill_values(fill_values)
    tokenizer_evaluator.set_fill_values(fill_values)

    examples_saved = False
    with torch.no_grad():
        for i, batch in enumerate(tqdm.tqdm(loader, desc="Evaluating reconstruction")):
            # Move relevant parts of batch to device
            batch_device = {}
            for mod, d in batch.items():
                if mod in model.modality_info:
                    batch_device[mod] = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in d.items()}

            # predict_step performs leave-one-out reconstruction
            results = model.predict_step(batch_device)

            # Save one example image/text per modality from the very first batch
            if not examples_saved and i > 11:
                save_examples(results, model.modality_info, output_dir)
                examples_saved = True

            for mod, res in results.items():
                mod_type = model.modality_info[mod]["type"]
                if mod_type == "img":
                    # Accumulate state in metric objects for dataset-level aggregation
                    evaluator.update_image_metrics(res["tensor"], res["gt_tensor"], mod)
                    # Tokenizer-only reconstruction: detokenize(tokenize(gt)) vs gt
                    tok_recon = model.detokenize_mod(res["gt_tokens"], mod)
                    tokenizer_evaluator.update_image_metrics(tok_recon, res["gt_tensor"], mod)
                elif mod_type == "text":
                    evaluator.update_text_metrics(res["text"], res["gt_text"], mod)
                    # Tokenizer round-trip on the ground-truth token IDs
                    tok_recon_text = model.detokenize_mod(res["gt_tokens"], mod)
                    tokenizer_evaluator.update_text_metrics(tok_recon_text, res["gt_text"], mod)

    # Finalise dataset-level metrics via torchmetrics .compute()
    final_metrics = evaluator.compute()
    tokenizer_metrics = tokenizer_evaluator.compute()

    # Save to file
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=4)

    with open(os.path.join(output_dir, "tokenizer_metrics.json"), "w") as f:
        json.dump(tokenizer_metrics, f, indent=4)

    # Save as LaTeX table
    _save_latex_table(final_metrics, output_dir)

    tc.success(f"Experiment 7 complete. Results saved to {output_dir}")
    print("=== End-to-end reconstruction metrics ===")
    print(json.dumps(final_metrics, indent=4))
    print("=== Tokenizer-only reconstruction metrics ===")
    print(json.dumps(tokenizer_metrics, indent=4))



if __name__ == "__main__":
    main()