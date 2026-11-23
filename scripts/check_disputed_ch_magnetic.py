"""Are the coronal-hole model's disputed detections coronal holes? The magnetic test.

A coronal hole sits on one dominant magnetic polarity, so much of its flux is unbalanced; a
filament channel lies on a polarity inversion line and is balanced. The measure is the flux
balance R = |sum B_r A| / sum |B_r| A over the region (Hofmeister et al. 2017, ApJ 835, 268,
"percentage of unbalanced flux", 49 +- 16 % for their coronal holes; Heinemann et al. 2019,
Sol. Phys., CATCH "flux balance", mean 36 %; Reiss et al. 2015, SWSC, R2, ideally 1 for
coronal holes and 0 for filament channels). CATCH screens out non-coronal-hole structures
with R < 10 % or field skewness < 1; that screen is applied here as published. Lowder et al.
(2014, ApJ 783, 142) use |skewness| > 0.5, but CATCH finds coronal-hole skewness of 8.2 +- 2.1
at HMI resolution, so that threshold does not transfer and is not used.

None of these papers validates a threshold against independent truth, and Heinemann et al.
recommend relative comparisons. So the decision rests on comparisons within the same data:
the SCSS-Net labelled coronal holes (reference), and, for each disputed detection, its own
shape moved to NULL_COPIES random places on the disk away from coronal holes (a size- and
shape-matched null; a paired Wilcoxon test asks whether disputed regions are more or less
balanced than the same shapes elsewhere).

Per SCSS-Net validation/test frame with a labelled coronal hole:
- magnetogram: the nearest HMI hmi.m_45s line-of-sight magnetogram
  (scripts/fetch_hmi_magnetograms.py; gaps of seconds), corrected to B_r = B_los / mu and
  weighted by true area A = A_proj / mu, as in Hofmeister et al. 2017 (acceptable where the
  field is near radial: Leka et al. 2017); box-averaged to the 1024 cache grid's pixel
  (2.4", ~22 HMI pixels; Hofmeister et al. also work at 1024 x 1024; the 45 s noise of
  7-9 G falls to ~2 G, vs their 1.25 G from 720 s data) and resampled onto the cache's
  north-up disk grid. Both instruments are on SDO, so disk-normalised coordinates map
  directly. Check: the |B_r|-to-AIA-304 A correlation should peak at zero shift.
- regions: the CH model's detections, as in scripts/check_filament_ch_overlap.py (components
  >= 20 px at 512 within 70 deg of the central meridian; matched = overlaps a labelled CH;
  touching = overlaps the 512 filament ensemble's mask), upsampled to 1024; and the labelled
  coronal holes (connected components of the SCSS-Net label in the same region). Pixels with
  mu < MU_MIN are dropped (1/mu blows up at the limb). Small regions are noisy (Hofmeister et
  al. kept areas > 1e10 km2), so results are also given for regions >= 200 px at 512, and
  for regions whose mean mu >= 0.5, since toward the limb the line-of-sight field is mostly
  the horizontal component and 1/mu amplifies the noise.

Writes outputs/analysis/disputed_ch_magnetic/{regions.csv,summary.json,gallery/}.

    python scripts/check_disputed_ch_magnetic.py
"""

import argparse
import json
from pathlib import Path

import astropy.units as u
import cv2
import numpy as np
import pandas as pd
import sunpy.map
import torch
from astropy.coordinates import SkyCoord
from sunpy.coordinates import sun

from solarsight.analysis.diagnostics import load_run, predict
from solarsight.config import DataConfig
from solarsight.data.dataset import ScssNetDataset
from solarsight.preprocessing.geometry import (
    canonical_center,
    canonical_radius,
    central_meridian_distance,
    radius_grid,
)

GRID = 1024
MU_MIN = 0.1
NULL_COPIES = 3
BALANCE_MIN, SKEW_MIN = 0.10, 1.0  # CATCH screen for non-coronal-hole structures
CENTRAL_MU = 0.5  # robustness: regions within ~60 deg of disk centre (LOS field and noise
                  # are worst toward the limb)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--chs-run", default="runs/unet_7ch_scratch")
parser.add_argument("--filament-runs", nargs="+", default=[f"runs/filament_512_lr5e4_s{s}"
                                                            for s in (42, 43, 44)])
parser.add_argument("--splits", nargs="+", default=["validation", "test"])
parser.add_argument("--hmi", type=Path, default=Path("data/raw/hmi_m45s"))
parser.add_argument("--out", type=Path, default=Path("outputs/analysis/disputed_ch_magnetic"))
parser.add_argument("--gallery", type=int, default=12)
args = parser.parse_args()
(args.out / "gallery").mkdir(parents=True, exist_ok=True)
manifest = json.loads((args.hmi / "manifest.json").read_text())["frames"]
rng = np.random.default_rng(0)

device = "cuda" if torch.cuda.is_available() else "cpu"
chs = load_run(args.chs_run, device=device)
fils = [load_run(r, device=device) for r in args.filament_runs]
fil_thr = float(np.mean([r.thresholds["filament"] for r in fils]))
ch_thr = chs.thresholds["coronal_hole"]
cache, size = chs.data_config.cache, chs.data_config.image_size
up = GRID // size

c0, r0 = canonical_center(GRID), canonical_radius(GRID)
yy, xx = np.mgrid[0:GRID, 0:GRID]
X, Y = (xx - c0) / r0, -(yy - c0) / r0  # west, north (solar radii)
MU = np.sqrt(np.clip(1 - X**2 - Y**2, 0, None))
PIXEL_MM2 = (695.7 / r0) ** 2  # projected area of a grid pixel at disk centre (Mm^2)


def radial_field(path: Path) -> tuple[np.ndarray, dict]:
    """HMI LOS magnetogram -> B_r = B_los / mu on the 1024 canonical grid (NaN off-disk)."""
    m = sunpy.map.Map(path)
    data = np.nan_to_num(m.data.astype(np.float32), nan=0.0)
    valid = np.isfinite(m.data).astype(np.float32)
    grid_px = float(m.meta["rsun_obs"]) / r0  # arcsec per 1024-grid pixel
    k = max(1, int(round(grid_px / abs(float(m.meta["cdelt1"])))))
    num, den = cv2.blur(data * valid, (k, k)), cv2.blur(valid, (k, k))
    box = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    on = MU > 0
    rsun = float(m.meta["rsun_obs"])
    coords = SkyCoord(X[on] * rsun * u.arcsec, Y[on] * rsun * u.arcsec,
                      frame=m.coordinate_frame)
    px, py = m.world_to_pixel(coords)
    mx = np.full(MU.shape, -1, np.float32)
    my = np.full(MU.shape, -1, np.float32)
    mx[on], my[on] = px.to_value(u.pix), py.to_value(u.pix)
    blos = cv2.remap(box, mx, my, cv2.INTER_LINEAR, borderValue=np.nan)
    blos[~on] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        br = np.where(MU >= MU_MIN, blos / MU, np.nan)
    return br.astype(np.float32), {"box_px": k, "rsun_obs": rsun,
                                   "crota2": float(m.meta.get("crota2", 0.0))}


def stats(br: np.ndarray, mask: np.ndarray) -> dict:
    sel = mask & np.isfinite(br)
    n = int(sel.sum())
    if n < 10:
        return {"n_px": n, "gamma": np.nan, "balance": np.nan, "mean_br": np.nan,
                "flux_area_mm2": np.nan, "mean_mu": np.nan}
    b, w = br[sel].astype(np.float64), 1.0 / MU[sel]
    mean = np.average(b, weights=w)
    var = np.average((b - mean) ** 2, weights=w)
    gamma = np.average((b - mean) ** 3, weights=w) / var**1.5 if var > 0 else np.nan
    return {"n_px": n, "gamma": float(gamma), "mean_br": float(mean),
            "balance": float(abs((b * w).sum()) / (np.abs(b) * w).sum()),
            "flux_area_mm2": float(w.sum() * PIXEL_MM2),
            "mean_mu": float(MU[sel].mean())}


def shift_check(br: np.ndarray, aia304: np.ndarray, region: np.ndarray, reach: int = 4) -> list:
    """Shift (dx, dy) in 1024 px maximising corr(|B_r|, 304 A) over the region."""
    a = np.abs(np.nan_to_num(br))
    best = (-2.0, 0, 0)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            s = np.roll(a, (dy, dx), axis=(0, 1))
            sel = region & np.isfinite(br)
            c = np.corrcoef(s[sel], aia304[sel])[0, 1]
            if c > best[0]:
                best = (c, dx, dy)
    return [best[1], best[2], round(float(best[0]), 3)]


def null_copies(mask: np.ndarray, allowed: np.ndarray, n: int) -> list[np.ndarray]:
    ys, xs = np.nonzero(mask)
    out = []
    for _ in range(200 * n):
        if len(out) == n:
            break
        dy, dx = rng.integers(-GRID // 2, GRID // 2, size=2)
        ty, tx = ys + dy, xs + dx
        if ty.min() < 0 or tx.min() < 0 or ty.max() >= GRID or tx.max() >= GRID:
            continue
        if allowed[ty, tx].all():
            m = np.zeros_like(mask)
            m[ty, tx] = True
            out.append(m)
    return out


def upsample(a: np.ndarray) -> np.ndarray:
    return np.kron(a, np.ones((up, up), a.dtype)) if up > 1 else a


wavelengths = chs.data_config.use_wavelengths or [94, 131, 171, 193, 211, 304, 335]
c193, c304 = wavelengths.index(193), wavelengths.index(304)
rows, checks, gallery = [], [], []
for split in args.splits:
    cfg = DataConfig.model_validate(json.loads(chs.data_config.model_dump_json()))
    ds = ScssNetDataset(cache, split, cfg)
    fil_cfg = cfg.model_copy(update={"features": ["coronal_hole"], "label_max_cmd_deg": {}})
    fil_mean = np.mean([np.stack([it["probabilities"][0] for it in predict(r.model, ScssNetDataset(
        cache, split, fil_cfg), device)]) for r in fils], axis=0)
    for k, item in enumerate(predict(chs.model, ds, device)):
        row = ds.reader.samples.iloc[int(ds.indices[k])]
        sid = row["sample_id"]
        if not row["has_coronal_hole"] or sid not in manifest:
            continue
        br, info = radial_field(args.hmi / manifest[sid]["file"])
        b0 = float(sun.B0(pd.Timestamp(row["time"]).to_pydatetime()).to_value("deg"))
        region = (MU > 0) & (central_meridian_distance(GRID, b0) <= 70) & (MU >= MU_MIN)
        valid = upsample(item["loss_mask"][0] > 0) & region
        label = upsample(item["target"][0] >= 0.5) & valid
        pred = upsample(item["probabilities"][0] >= ch_thr) & valid
        fil = upsample(fil_mean[k] >= fil_thr) & region
        if len(checks) < 12:
            img304 = cv2.resize(np.asarray(item["image"][c304]), (GRID, GRID),
                                interpolation=cv2.INTER_LINEAR)
            checks.append({"sample_id": sid, "shift_dx_dy_corr": shift_check(br, img304, region),
                           **info})
            print("alignment", checks[-1], flush=True)
        # components on the model's grid, exactly as in check_filament_ch_overlap.py
        region_s = (radius_grid(size) <= 1.0) & (central_meridian_distance(size, b0) <= 70)
        pred_s = (item["probabilities"][0] >= ch_thr) & (item["loss_mask"][0] > 0) & region_s
        n, comp = cv2.connectedComponents(pred_s.astype(np.uint8), connectivity=8)
        comp = upsample(comp.astype(np.int32))
        avoid = cv2.dilate((pred | label).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        allowed = region & ~avoid & np.isfinite(br)
        base = {"split": split, "sample_id": sid, "gap_s": manifest[sid]["gap_seconds"]}
        for c in range(1, n):
            m = (comp == c) & region
            if m.sum() < 20 * up * up:
                continue
            matched = bool((m & label).any())
            kind = "matched" if matched else "disputed"
            r = {**base, "kind": kind, "component": c, "area_px": int(m.sum()),
                 "touches_filament": bool((m & fil).any()),
                 "filament_share": float((m & fil).sum() / m.sum()), **stats(br, m)}
            rows.append(r)
            if not matched:
                for j, nm in enumerate(null_copies(m, allowed, NULL_COPIES)):
                    rows.append({**base, "kind": "null", "component": c, "copy": j,
                                 "area_px": int(nm.sum()),
                                 "touches_filament": bool((nm & fil).any()),
                                 "filament_share": float((nm & fil).sum() / nm.sum()),
                                 **stats(br, nm)})
                gallery.append((r["area_px"], sid, c, item["image"][c193], br, m, label, fil, r))
        nl, lab = cv2.connectedComponents(label.astype(np.uint8), connectivity=8)
        for c in range(1, nl):
            m = lab == c
            if m.sum() < 20 * up * up:
                continue
            rows.append({**base, "kind": "label", "component": c, "area_px": int(m.sum()),
                         "touches_filament": bool((m & fil).any()),
                         "filament_share": float((m & fil).sum() / m.sum()), **stats(br, m)})

t = pd.DataFrame(rows)
t["catch_non_ch"] = (t.balance < BALANCE_MIN) | (t.gamma.abs() < SKEW_MIN)
t.to_csv(args.out / "regions.csv", index=False)


def boot_ci(values: np.ndarray, stat=np.median, n: int = 2000) -> list:
    r = np.random.default_rng(1)
    draws = [stat(r.choice(values, len(values))) for _ in range(n)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def describe(g: pd.DataFrame) -> dict:
    g = g.dropna(subset=["balance"])
    if not len(g):
        return {"regions": 0}
    return {"regions": int(len(g)), "pixels": int(g.area_px.sum()),
            "median_balance": float(g.balance.median()),
            "median_balance_95ci": boot_ci(g.balance.to_numpy()),
            "area_weighted_balance": float((g.balance * g.area_px).sum() / g.area_px.sum()),
            "share_balance_below_0.10": float((g.balance < BALANCE_MIN).mean()),
            "share_catch_non_ch": float(g.catch_non_ch.mean()),
            "median_abs_skew": float(g.gamma.abs().median())}


def paired(mask: pd.Series, null_mask: pd.Series | None = None) -> dict:
    """Disputed regions vs the mean of their own null copies (Wilcoxon signed-rank);
    null_mask restricts which copies count."""
    from scipy.stats import wilcoxon

    d = t[mask & (t.kind == "disputed")].set_index(["sample_id", "component"]).balance
    copies = t[(t.kind == "null") & (True if null_mask is None else null_mask)]
    nul = copies.groupby(["sample_id", "component"]).balance.mean()
    pair = pd.concat([d, nul], axis=1, keys=["region", "null"]).dropna()
    if len(pair) < 5:
        return {"pairs": int(len(pair))}
    diff = pair.region - pair.null
    return {"pairs": int(len(pair)), "median_region": float(pair.region.median()),
            "median_null": float(pair.null.median()), "median_difference": float(diff.median()),
            "share_more_balanced_than_null": float((diff < 0).mean()),
            "wilcoxon_p": float(wilcoxon(diff).pvalue)}


groups = {"label": t.kind == "label", "matched": t.kind == "matched",
          "disputed": t.kind == "disputed",
          "disputed_touching_filament": (t.kind == "disputed") & t.touches_filament,
          "disputed_not_touching": (t.kind == "disputed") & ~t.touches_filament,
          "null": t.kind == "null"}
big = t.area_px >= 200 * up * up
central = t.mean_mu >= CENTRAL_MU
summary = {
    "measure": "flux balance |sum B_r A| / sum |B_r| A (Hofmeister et al. 2017; Heinemann et al. "
               "2019; Reiss et al. 2015); CATCH non-CH screen: balance < 0.10 or |skew| < 1",
    "chs_run": args.chs_run, "filament_runs": args.filament_runs, "splits": args.splits,
    "frames": int(t.sample_id.nunique()), "grid": GRID, "mu_min": MU_MIN,
    "alignment_checks": checks,
    "all_sizes": {k: describe(t[m]) for k, m in groups.items()},
    "regions_>=200px_at_512": {k: describe(t[m & big]) for k, m in groups.items()},
    f"regions_mean_mu>={CENTRAL_MU}": {k: describe(t[m & central]) for k, m in groups.items()},
    "paired_vs_null": {"all": paired(t.kind == "disputed"),
                       "touching_filament": paired(t.touches_filament),
                       "not_touching": paired(~t.touches_filament),
                       ">=200px_at_512": paired(big),
                       f"mean_mu>={CENTRAL_MU}": paired(central, central),
                       f"touching_filament_mean_mu>={CENTRAL_MU}": paired(
                           t.touches_filament & central, central),
                       f"not_touching_mean_mu>={CENTRAL_MU}": paired(
                           ~t.touches_filament & central, central)},
    "note": "CH detections and filament masks are model predictions; labels are SCSS-Net; "
            "magnetograms HMI hmi.m_45s, mu-corrected; null = each disputed shape moved to "
            "random places away from labelled and predicted coronal holes",
}
(args.out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "alignment_checks"}, indent=2))

for g, (_, sid, c, image, br, m, label, fil, r) in enumerate(sorted(gallery, key=lambda x: -x[0])
                                                             [: args.gallery]):
    ys, xs = np.nonzero(m)
    cy, cx, half = int(ys.mean()), int(xs.mean()), 96
    y0, x0 = min(max(cy - half, 0), GRID - 2 * half), min(max(cx - half, 0), GRID - 2 * half)
    sl = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
    img = cv2.resize(np.asarray(image), (GRID, GRID), interpolation=cv2.INTER_LINEAR)[sl]
    left = np.repeat((np.clip((img + 3) / 6, 0, 1) * 255).astype(np.uint8)[..., None], 3, 2)
    mag = np.clip(np.nan_to_num(br[sl]) / 50.0, -1, 1)  # +-50 G
    right = np.stack([(127 + 127 * mag).astype(np.uint8)] * 3, axis=2)
    for tile in (left, right):
        for mask, colour in ((label[sl], (0, 200, 255)), (m[sl], (255, 210, 0)),
                             (fil[sl], (60, 255, 120))):
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(tile, cs, -1, colour, 1)
    name = f"{g:02d}_{sid}_c{c}_balance{r['balance']:.2f}.png"
    pair = np.hstack([cv2.resize(left, (384, 384)), cv2.resize(right, (384, 384))])
    cv2.imwrite(str(args.out / "gallery" / name), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
print("gallery: 193 A left, B_r (+-50 G, white positive) right; label cyan, CH prediction "
      "yellow, filament green")
