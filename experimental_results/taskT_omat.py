"""Task T: Clementine OMAT (Lucey et al. 2000) on the 300 ppd site grids.

Source: /media/hdds/tsa/data/clementine/Clementine_200m_OMAT_single.mat (MATLAB 7.3, one array `OMAT`, 27273 x 54545,
equirectangular, 151.5 px/deg, no georeferencing metadata).  The longitude origin is decided empirically on Reiner Gamma
(--decide_origin): the convention whose OMAT correlates better with WAC after shift estimation wins.
For every cached site (raw_cache/<complex>_<site>.pt, 300 ppd, anchored at the Mini-RF label extent like the data loader):
  1. cut the OMAT window with a margin, bilinear-resample it to the 300 ppd site grid;
  2. estimate a residual translation against WAC by normalised cross-correlation of high-passed images (+-MAX_SHIFT px);
  3. store the shifted OMAT raster (NaN = no data) and the alignment statistics.
Output: /media/hdds/tsa/data/clementine/sites/<complex>_<site>.npy, revision_results/taskT/alignment.csv
"""
import os, sys, re, glob, argparse, json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, h5py
from scipy.ndimage import map_coordinates, gaussian_filter, zoom
from common import DATA_DIR, REVISION_DIR, RESULTS_DIR

OMAT_PATH = "/media/hdds/tsa/data/clementine/Clementine_200m_OMAT_single.mat"
OUT_DIR = "/media/hdds/tsa/data/clementine/sites"
TAB_DIR = os.path.join(RESULTS_DIR, "taskT")
PPD = 300
MARGIN_DEG = 0.25
MAX_SHIFT = 12          # px at 150 ppd, about 2.4 km
VALID = (0.0, 1.5)      # OMAT range considered data (the mosaic holds fill values up to 20)


def site_extent(ck, site):
    d = os.path.join(DATA_DIR, ck, "miniRF", "s1")
    files = [f for f in os.listdir(d) if f.endswith(".lbl") and site in f] or \
            [f for f in os.listdir(d) if f.endswith(".lbl") and site.split("_")[0] in f]
    txt = open(os.path.join(d, files[0])).read()
    g = lambda k: float(re.search(k + r"\s*=\s*([-\d.]+)", txt).group(1))
    return dict(lat1=g("MAXIMUM_LATITUDE"), lat0=g("MINIMUM_LATITUDE"), lon0=g("WESTERNMOST_LONGITUDE"), lon1=g("EASTERNMOST_LONGITUDE"), lbl=files[0])


class Omat:
    def __init__(self, path, origin):
        self.f = h5py.File(path, "r"); self.d = self.f["OMAT"]          # HDF5 order (lon, lat)
        self.nlon, self.nlat = self.d.shape; self.ppd = self.nlon / 360.0; self.origin = origin

    def col(self, lon):
        lon = (lon - self.origin) % 360.0
        return lon * self.ppd

    def row(self, lat):
        return (90.0 - lat) * self.ppd

    def window(self, lat0, lat1, lon0, lon1):
        """OMAT (rows = lat descending, cols = lon ascending) for the box, plus the float index of its top-left corner."""
        c0, c1 = int(np.floor(self.col(lon0))), int(np.ceil(self.col(lon1))) + 1
        r0, r1 = int(np.floor(self.row(lat1))), int(np.ceil(self.row(lat0))) + 1
        r0, r1 = max(r0, 0), min(r1, self.nlat)
        if c1 <= self.nlon:
            w = self.d[c0:c1, r0:r1].T
        else:                                                           # window wraps around the seam
            w = np.concatenate([self.d[c0:, r0:r1], self.d[:c1 - self.nlon, r0:r1]], axis=0).T
        w = w.astype(np.float32); w[(w <= VALID[0]) | (w >= VALID[1]) | ~np.isfinite(w)] = np.nan
        return w, r0, c0


def resample(win, r0, c0, om, lat1, lon0, H, W, dr=0.0, dc=0.0):
    """bilinear sample of the OMAT window on the 300 ppd site grid, with an extra shift (dr, dc) in OMAT pixels."""
    rows = om.row(lat1 - (np.arange(H) + 0.5) / PPD) - r0 + dr
    cols = om.col(lon0 + (np.arange(W) + 0.5) / PPD) - c0 + dc
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    filled = np.where(np.isnan(win), np.nanmean(win), win)
    out = map_coordinates(filled, [rr, cc], order=1, mode="nearest")
    bad = map_coordinates(np.isnan(win).astype(np.float32), [rr, cc], order=1, mode="nearest") > 0.01
    out[bad] = np.nan
    return out.astype(np.float32)


def highpass(a, sigma=6):
    a = np.where(np.isfinite(a), a, np.nanmean(a))
    return a - gaussian_filter(a, sigma)


def best_shift(wac_lo, omat_fn, max_shift, step=1):
    """coarse-to-fine grid search of the shift (in OMAT px) that maximises the correlation of high-passed WAC and OMAT."""
    hw = highpass(wac_lo); best = (-2, 0, 0)
    def score(dr, dc):
        o = omat_fn(dr, dc); m = np.isfinite(o)
        if m.mean() < 0.3:
            return -2
        return np.corrcoef(hw[m], highpass(o)[m])[0, 1]
    for dr in range(-max_shift, max_shift + 1, step):
        for dc in range(-max_shift, max_shift + 1, step):
            r = score(dr, dc)
            if r > best[0]:
                best = (r, dr, dc)
    if step > 1:
        _, dr0, dc0 = best
        for dr in range(dr0 - step + 1, dr0 + step):
            for dc in range(dc0 - step + 1, dc0 + step):
                r = score(dr, dc)
                if r > best[0]:
                    best = (r, dr, dc)
    return best


def process_site(om, ck, site, max_shift=MAX_SHIFT, step=1):
    raw = torch.load(os.path.join(REVISION_DIR, "raw_cache", f"{ck}_{site}.pt"), map_location="cpu", weights_only=False)
    wac = raw["wac"].numpy().astype(np.float32); wac[wac == 0] = np.nan; H, W = wac.shape
    ext = site_extent(ck, site); lat1, lon0 = ext["lat1"], ext["lon0"]
    lat0 = lat1 - H / PPD; lon1 = lon0 + W / PPD
    win, r0, c0 = om.window(lat0 - MARGIN_DEG, lat1 + MARGIN_DEG, lon0 - MARGIN_DEG, lon1 + MARGIN_DEG)
    # shift search at half resolution (150 ppd, close to the OMAT grid)
    f = 2; Hl, Wl = H // f, W // f
    wac_lo = np.nanmean(wac[:Hl * f, :Wl * f].reshape(Hl, f, Wl, f), axis=(1, 3))
    def omat_lo(dr, dc):                                            # OMAT on the 150 ppd grid with an extra shift
        rows = om.row(lat1 - (np.arange(Hl) + 0.5) * f / PPD) - r0 + dr
        cols = om.col(lon0 + (np.arange(Wl) + 0.5) * f / PPD) - c0 + dc
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        filled = np.where(np.isnan(win), np.nanmean(win), win)
        o = map_coordinates(filled, [rr, cc], order=1, mode="nearest")
        bad = map_coordinates(np.isnan(win).astype(np.float32), [rr, cc], order=1, mode="nearest") > 0.01
        o[bad | ~np.isfinite(wac_lo)] = np.nan
        return o
    r_zero = best_shift(wac_lo, omat_lo, 0)[0]
    r_best, dr, dc = best_shift(wac_lo, omat_lo, max_shift, step)
    fallback = (r_best < 0.15) or (abs(dr) == max_shift) or (abs(dc) == max_shift)   # no reliable match: keep the map projection
    if fallback:
        dr, dc = 0, 0
    out = resample(win, r0, c0, om, lat1, lon0, H, W, dr, dc); out[~np.isfinite(wac)] = np.nan
    stats = dict(complex=ck, site=site, H=H, W=W, lat1=lat1, lon0=lon0, lbl=ext["lbl"], corr_noshift=r_zero, corr_best=r_best,
                 shift_rows_px150=dr, shift_cols_px150=dc, shift_m=float(np.hypot(dr, dc) * 200.0),
                 fallback=fallback, nodata_frac=float(np.isnan(out[np.isfinite(wac)]).mean()), omat_median=float(np.nanmedian(out)))
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origin", type=float, default=None, help="longitude of column 0 (-180 or 0); omit to decide on Reiner Gamma")
    ap.add_argument("--sites", nargs="*", default=None)
    ap.add_argument("--max_shift", type=int, default=MAX_SHIFT)
    ap.add_argument("--step", type=int, default=1, help="coarse step of the shift search, refined around the best")
    ap.add_argument("--only_fallback", action="store_true", help="redo the sites flagged fallback in alignment.csv and merge")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(TAB_DIR, exist_ok=True)
    cached = sorted(os.listdir(os.path.join(REVISION_DIR, "raw_cache")))
    pairs = [tuple(f[:-3].split("_", 1)) for f in cached]
    pairs = [(ck, s) for ck, s in pairs if ck.startswith("rainer") or ck.startswith("swirl")]
    if args.sites:
        pairs = [p for p in pairs if f"{p[0]}_{p[1]}" in args.sites]
    prev = None
    if args.only_fallback:
        prev = pd.read_csv(os.path.join(TAB_DIR, "alignment.csv"), dtype={"site": str})
        redo = set(zip(prev[prev.fallback].complex, prev[prev.fallback].site)); pairs = [p for p in pairs if p in redo]
        print(len(pairs), "fallback sites to redo", flush=True)
    origin = args.origin
    if origin is None:
        res = {}
        for o in (-180.0, 0.0):
            om = Omat(OMAT_PATH, o)
            rs = [process_site(om, ck, s, max_shift=6)[1]["corr_best"] for ck, s in pairs if ck == "rainer-gamma"][:4]
            res[o] = float(np.mean(rs)); print(f"origin {o}: mean best corr over Reiner Gamma sites {res[o]:.3f}", flush=True)
        origin = max(res, key=res.get); print("chosen origin", origin, flush=True)
    om = Omat(OMAT_PATH, origin); rows = []
    for ck, s in pairs:
        out, st = process_site(om, ck, s, args.max_shift, args.step); st["origin"] = origin
        np.save(os.path.join(OUT_DIR, f"{ck}_{s}.npy"), out); rows.append(st)
        print(f"{ck:22s} {s:8s} corr {st['corr_noshift']:+.3f} -> {st['corr_best']:+.3f} shift ({st['shift_rows_px150']:+d},{st['shift_cols_px150']:+d}) "
              f"nodata {st['nodata_frac']:.2f} median {st['omat_median']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    if prev is not None:
        keep = prev[~prev.set_index(["complex", "site"]).index.isin(df.set_index(["complex", "site"]).index)]
        df = pd.concat([keep, df]).sort_values(["complex", "site"]).reset_index(drop=True)
    df.to_csv(os.path.join(TAB_DIR, "alignment.csv"), index=False)
    json.dump(dict(source=OMAT_PATH, origin_lon_col0=origin, ppd_omat=om.ppd, max_shift_px150=args.max_shift, valid_range=VALID,
                   note="shift in px of the 150 ppd grid, estimated by NCC of Gaussian high-passed (sigma 6 px) WAC and OMAT"),
              open(os.path.join(TAB_DIR, "metadata.json"), "w"), indent=2)
    print(df[["corr_noshift", "corr_best", "shift_rows_px150", "shift_cols_px150", "nodata_frac"]].describe().round(3))


if __name__ == "__main__":
    main()
