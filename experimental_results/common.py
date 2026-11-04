"""Shared helpers for the CAGEO-D-26-00840 revision experiments (Exp 1-3).

Everything that the three revision experiments share lives here:
  * the site/complex registry (mirrors ``data.mmAllLoader.mmAllSwirls.data_info``),
  * tile datasets with per-tile metadata (complex, site, patch origin),
  * reproduction of the paper's patch-level 90/10 ``random_split`` (seed 42),
  * the frozen-encoder logistic-regression probe used in the paper
    (l2-normalised embeddings, class-balanced L2 logistic regression),
  * bootstrap confidence intervals,
  * run-metadata (seed / git commit / config) writers.
"""
import os
import sys
import json
import subprocess
import datetime
from typing import Dict, List, Tuple, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, DataLoader, Subset

from data.mmSwirlData import SwirlData
from data.mmRainerGammaData import RainerGammaData
from data.modalityInfo import MODALITY_INFO
from data.transformations.transformation_dict import transformation_dict
from data.loadMAT.loadmat import load_swirl_mask

DATA_DIR = "/media/hdds/tsa/data/swirl-correlations"
REVISION_DIR = os.path.join(DATA_DIR, ".revision-cageo")           # big artefacts (checkpoints, embeddings, tokens)
PRETOK_DIR = os.path.join(DATA_DIR, ".pretokenized-8px")            # pre-tokenised tiles
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "revision_results")           # paper-facing CSV / JSON
PAPER_TB_PATH = os.path.join(DATA_DIR, ".multi-modal-8px", "ti-fe-al-ca-wac-px-bt-ibd1-sc-op-pi-pos-v2")
STAGE1_TB_PATH = os.path.join(DATA_DIR, ".multi-modal-8px", "ti-fe-al-ca-wac-px-bt-ibd1-sc-op-pi")

PAPER_MODALITIES = ["titan", "iron", "aluminum", "calcium", "wac", "pyroxene", "brightness_temperature",
                    "ibd1", "sc-pol", "op-pol", "plagioclase", "pos"]
IMAGE_MODALITIES = [m for m in PAPER_MODALITIES if m != "pos"]

IMG_SIZE = 128
PATCH = 8
PATCHES_PER_SIDE = IMG_SIZE // PATCH   # 16
TOKENS_PER_IMAGE = PATCHES_PER_SIDE ** 2  # 256
PPD = 300  # pixels per degree

# Folder name -> (complex label used in the paper, dataset class, mask prefix)
# Same folders / ids / order as data.mmAllLoader.mmAllSwirls.data_info.
COMPLEXES: Dict[str, Dict] = {
    'rainer-gamma':       {'label': 'Reiner Gamma',  'ids': ['01461', '01806', '01806_2', '01807', '03026', '03027', '03028', '03029', '03373']},
    'swirl':              {'label': 'Descartes',     'ids': ['02082', '02608', '02609', '03648', '06602', '06603']},
    'swirl-airy':         {'label': 'Airy',          'ids': ['02094', '02619', '02620', '06613', '06614', '06615', '06616']},
    'swirl-goddard-c':    {'label': 'Goddard C',     'ids': ['01671', '06538']},
    'swirl-moscoviense':  {'label': 'Moscoviense',   'ids': ['02305', '02307', '02308', '02833', '05786', '06129', '06824']},
    'swirl-mare-ingenii': {'label': 'Mare Ingenii',  'ids': ['01591', '02289', '02290', '02465', '02818', '03161', '03162', '03163', '03164', '04547', '04728']},
    'swirl-gerasimovich': {'label': 'Gerasimovich',  'ids': ['02396', '02741', '02742', '02743']},
    'swirl-rumfold-t':    {'label': 'Rumfold-T',     'ids': ['02263', '02266', '03137', '03138', '04521', '04702', '04704']},
}
PAPER_TEST_COMPLEX = 'swirl-rumfold-t'
SPLIT_SEED = 42


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode().strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT).decode()
        return len(out.strip()) > 0
    except Exception:
        return True


def run_metadata(seed: int, config: Dict, extra: Optional[Dict] = None) -> Dict:
    md = {
        "seed": seed,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "timestamp": datetime.datetime.now().isoformat(),
        "hostname": os.uname().nodename,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "config": config,
    }
    if extra:
        md.update(extra)
    return md


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Tile datasets with metadata
# ---------------------------------------------------------------------------
def site_root(complex_key: str) -> str:
    return os.path.join(DATA_DIR, complex_key)


def mask_prefix(complex_key: str) -> str:
    return "rainer_gamma" if complex_key == 'rainer-gamma' else "swirl"


def build_site_dataset(complex_key: str, site_id: str, modalities: List[str], stride: int,
                       with_mask: bool = True, with_transform: bool = True):
    """Build the raw-tensor dataset for one site exactly like ``mmAllSwirls.setup`` does."""
    mods = list(modalities) + (['swirl-mask'] if with_mask and 'swirl-mask' not in modalities else [])
    if 'pos' not in mods:
        mods.append('pos')   # the datasets always tokenise the position string; models ignore unused modalities
    mod_info = {m: MODALITY_INFO[m] for m in mods}
    DatasetClass = RainerGammaData if complex_key == 'rainer-gamma' else SwirlData
    transform = transformation_dict[site_id] if with_transform else None
    return DatasetClass(site_root(complex_key), site_id, mod_info, IMG_SIZE, stride, transform)


def swirl_mask_of_site(complex_key: str, site_id: str) -> torch.Tensor:
    return load_swirl_mask(os.path.join(site_root(complex_key), "masks", f"{mask_prefix(complex_key)}_{site_id}"))


def token_labels_from_mask(mask: torch.Tensor) -> np.ndarray:
    """Majority vote per 8x8 token, identical to the probe code (mask_sum > patch_size**2 / 2).

    mask: (B, 1, 128, 128) or (128, 128) bool/float.
    returns: (B, 256) bool
    """
    if mask.dim() == 2:
        mask = mask[None, None]
    mask_unfolded = mask.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)
    mask_sum = mask_unfolded.flatten(0, 3).flatten(1, 2).sum(dim=-1)   # (B*256, 64)... same as probe code
    idx_in = (mask_sum > PATCH ** 2 / 2)
    return idx_in.reshape(mask.shape[0], -1).cpu().numpy()


def reproduce_paper_split(lengths_per_dataset: List[int], seed: int = SPLIT_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduce ``mmAllSwirls.setup`` train / val indices into the ConcatDataset of the non-test sites."""
    n_total = int(sum(lengths_per_dataset))
    n_train = int(round(n_total * 0.90))
    n_val = int(round(n_total * 0.10))
    torch.manual_seed(seed)
    dummy = torch.utils.data.TensorDataset(torch.arange(n_total))
    train_ds, val_ds = torch.utils.data.random_split(dummy, [n_train, n_val], generator=torch.Generator().manual_seed(seed))
    return np.array(train_ds.indices), np.array(val_ds.indices)


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------
PROBE_SEED = 42


def l2n(X: np.ndarray) -> np.ndarray:
    from sklearn.preprocessing import normalize
    return normalize(X, norm='l2')


def fit_probe(X_train: np.ndarray, y_train: np.ndarray):
    """Exactly the paper's probe: l2-normalised features, class-balanced L2 logistic regression."""
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', penalty='l2', random_state=PROBE_SEED)
    clf.fit(l2n(X_train), y_train)
    return clf


def eval_probe(clf, X_eval: np.ndarray, y_eval: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import f1_score, precision_score, recall_score
    y_pred = clf.predict(l2n(X_eval))
    return {
        "macro_f1": float(f1_score(y_eval, y_pred, average='macro')),
        "precision": float(precision_score(y_eval, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_eval, y_pred, pos_label=1, zero_division=0)),
        "f1_pos": float(f1_score(y_eval, y_pred, pos_label=1, zero_division=0)),
        "n_pos_test": int((y_eval == 1).sum()),
        "n_neg_test": int((y_eval == 0).sum()),
        "n_pred_pos": int((y_pred == 1).sum()),
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Percentile bootstrap of the mean over the given per-unit values (folds or patches)."""
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def bootstrap_contrast(in_vals: np.ndarray, off_vals: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Bootstrap CI of mean(in) - mean(off), resampling in- and off-swirl patches independently."""
    in_vals = np.asarray(in_vals, dtype=np.float64)
    off_vals = np.asarray(off_vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    delta = float(in_vals.mean() - off_vals.mean())
    boots = np.empty(n_boot)
    for b in range(n_boot):
        bi = rng.integers(0, len(in_vals), len(in_vals))
        bo = rng.integers(0, len(off_vals), len(off_vals))
        boots[b] = in_vals[bi].mean() - off_vals[bo].mean()
    return delta, float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


# ---------------------------------------------------------------------------
# Raw-tensor cache: the MATLAB site files are several GB each and are re-read per modality; cache the loaded
# per-modality tensors once per site so that every later run loads in seconds instead of ~1 h.
# Purely an I/O optimisation - the cached tensors are exactly what SwirlData.__load_raw_data returns.
# ---------------------------------------------------------------------------
RAW_CACHE_DIR = os.path.join(REVISION_DIR, "raw_cache")


def _make_cached_loader(orig):
    def loader(self):
        key = f"{os.path.basename(os.path.normpath(self.root))}_{self.id}.pt"
        path = os.path.join(RAW_CACHE_DIR, key)
        cached = {}
        if os.path.exists(path):
            try:
                cached = torch.load(path, weights_only=True)
            except Exception:
                cached = {}
        missing = [m for m in self.used_modalities if m not in cached and m != 'pos']
        if not missing:
            return {m: cached[m] for m in self.used_modalities if m in cached}
        saved_mods = self.used_modalities
        self.used_modalities = missing
        fresh = orig(self)
        self.used_modalities = saved_mods
        cached.update(fresh)
        os.makedirs(RAW_CACHE_DIR, exist_ok=True)
        tmp = path + f".tmp{os.getpid()}"
        torch.save(cached, tmp)
        os.replace(tmp, path)
        return {m: cached[m] for m in self.used_modalities if m in cached}
    return loader


def enable_raw_cache():
    if getattr(SwirlData, "_raw_cache_enabled", False):
        return
    SwirlData._SwirlData__load_raw_data = _make_cached_loader(SwirlData._SwirlData__load_raw_data)
    RainerGammaData._RainerGammaData__load_raw_data = _make_cached_loader(RainerGammaData._RainerGammaData__load_raw_data)
    SwirlData._raw_cache_enabled = True
    RainerGammaData._raw_cache_enabled = True


enable_raw_cache()
