"""Latitude profiles for C (the magnetic cycle): per day and latitude bin, the share of the
visible surface that a model calls coronal hole, active region or filament.

Rule: within 70 deg of the central meridian, each pixel weighted by its true area (1/mu), the
share of each latitude bin's area above the model's threshold. Each model is read on its own
grid (CH/AR U-Net at 512, filament ensemble at 1024). Model predictions, not labels.

Output: outputs/art/cycles/profiles_<filament>_<bin>deg.npz with one (days, bins) array per
feature (NaN where a bin has no visible area), the bin edges, sample ids, times and the
thresholds. Geometry is cached per B0 (rounded to 0.1 deg); frames run in parallel.

Run (repo root): .venv/bin/python art/cycles/profiles.py [filament_predictions] [bin_deg]
"""

import json
import sys
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sunpy.coordinates import sun

from solarsight.preprocessing.geometry import canonical_center, canonical_radius

CACHE = Path("data/processed/daily_v1")
FIL = sys.argv[1] if len(sys.argv) > 1 else "filament_1024_ensemble"
BIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
CHS = "unet_7ch_scratch"
OUT = Path("outputs/art/cycles") / f"profiles_{FIL}_{BIN:g}deg.npz"
EDGES = np.arange(-90, 90 + BIN / 2, BIN)
NB = len(EDGES) - 1


@cache
def geometry(size: int, b0_tenths: int):
    """(pixel indices in the region, their latitude bin, their true-area weight, bin areas)."""
    c0, r0 = canonical_center(size), canonical_radius(size)
    yy, xx = np.mgrid[0:size, 0:size]
    x, y = (xx - c0) / r0, -(yy - c0) / r0
    z2 = 1 - x**2 - y**2
    z = np.sqrt(np.clip(z2, 1e-6, None))
    b0 = np.radians(b0_tenths / 10)
    lat = np.degrees(np.arcsin(np.clip(y * np.cos(b0) + z * np.sin(b0), -1, 1)))
    lon = np.degrees(np.arctan2(x, z * np.cos(b0) - y * np.sin(b0)))
    region = (z2 > 0) & (np.abs(lon) <= 70)
    flat = np.flatnonzero(region).astype(np.int32)
    idx = np.clip(np.digitize(lat.ravel()[flat], EDGES) - 1, 0, NB - 1).astype(np.int32)
    w = (1 / z).ravel()[flat].astype(np.float32)
    return flat, idx, w, np.bincount(idx, weights=w, minlength=NB)


def shares(args):
    i, b0_tenths, thr = args
    chs = np.load(CACHE / f"predictions_{CHS}.npy", mmap_mode="r")
    fil = np.load(CACHE / f"predictions_{FIL}.npy", mmap_mode="r")
    out = {}
    for name, array, channel in (("coronal_hole", chs, 0), ("active_region", chs, 1),
                                 ("filament", fil, 0)):
        size = array.shape[-1]
        flat, idx, w, area = geometry(size, b0_tenths)
        on = np.asarray(array[i, channel]).ravel()[flat] >= thr[name] * 255
        hit = np.bincount(idx, weights=w * on, minlength=NB)
        out[name] = np.where(area > 0, hit / np.maximum(area, 1e-9), np.nan).astype(np.float32)
    return i, out


if __name__ == "__main__":
    samples = pd.read_parquet(CACHE / "samples.parquet")
    meta_c = json.loads((CACHE / f"predictions_{CHS}.json").read_text())
    meta_f = json.loads((CACHE / f"predictions_{FIL}.json").read_text())
    for meta in (meta_c, meta_f):
        if meta["sample_ids"] != samples.sample_id.tolist():
            raise ValueError(f"{meta['run']}: sample order differs from the cache")
    thr = {**meta_c["thresholds"], **meta_f["thresholds"]}
    b0 = [int(round(float(sun.B0(pd.Timestamp(t).to_pydatetime()).to_value("deg")) * 10))
          for t in samples.time]
    prof = {k: np.full((len(samples), NB), np.nan, np.float32)
            for k in ("coronal_hole", "active_region", "filament")}
    with Pool(16) as pool:
        for n, (i, out) in enumerate(pool.imap_unordered(
                shares, [(i, b0[i], thr) for i in range(len(samples))], chunksize=32)):
            for k, v in out.items():
                prof[k][i] = v
            if n % 1000 == 0:
                print(f"{n}/{len(samples)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **prof, edges=EDGES,
                        sample_ids=np.array(samples.sample_id.tolist(), dtype=str),
                        times=np.array(samples.time.astype(str).tolist(), dtype=str),
                        thresholds=json.dumps(thr), runs=json.dumps(
                            {"chs": meta_c["run"], "filament": meta_f["run"]}))
    print(OUT)
