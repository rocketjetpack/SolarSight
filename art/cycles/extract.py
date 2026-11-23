"""Cycles, shared extraction: one pass over every day of the 2010-2026 daily sweep (193 Å).

For each day with a usable 193 Å frame (data/processed/daily_v1, relative_log units):
- strip: the band within +-8 deg of the central meridian, resampled onto a heliographic grid
  (latitude -90..90, longitude -8..8 from the central meridian, 0.5 deg steps) through the
  orthographic projection with that day's B0. One day's rotation is ~13.2 deg, so strips
  from consecutive days tile Carrington longitude, as in a classical synoptic map.
- thumb: the whole disk at 96 px.
- the running per-pixel minimum over each Carrington half-rotation, at 512 px (Darkest Pass
  per half-rotation).
- the per-pixel median of each calendar year, at 512 px.
Per day it also records the time, Carrington longitude of the central meridian (L0), the
fractional Carrington rotation number and B0 (sunpy).

Writes outputs/art/cycles/extract_193.npz. Run (repo root):
    nice -n 10 .venv/bin/python art/cycles/extract.py
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sunpy.coordinates import sun

from solarsight.art.sources import SolarArchive
from solarsight.preprocessing.geometry import canonical_center, canonical_radius

WL = 193
SIZE = 1024
LAT = np.arange(-90, 90.01, 0.5)
LON = np.arange(-8, 8.01, 0.5)
OUT = Path("outputs/art/cycles/extract_193.npz")

archive = SolarArchive("data/processed/daily_v1")
samples = archive.samples.sort_values("time")
samples = samples[samples[f"available_{WL}"].astype(bool)]
c0, r0 = canonical_center(SIZE), canonical_radius(SIZE)
lat_r, lon_r = np.meshgrid(np.radians(LAT), np.radians(LON), indexing="ij")


def strip_maps(b0_deg: float):
    """Canonical-pixel coordinates of the heliographic grid, and its visibility."""
    b0 = np.radians(b0_deg)
    x = np.cos(lat_r) * np.sin(lon_r)
    y = np.sin(lat_r) * np.cos(b0) - np.cos(lat_r) * np.cos(lon_r) * np.sin(b0)
    z = np.sin(lat_r) * np.sin(b0) + np.cos(lat_r) * np.cos(lon_r) * np.cos(b0)
    return ((c0 + r0 * x).astype(np.float32), (c0 - r0 * y).astype(np.float32), z > 0)


n = len(samples)
strips = np.full((n, len(LAT), len(LON)), np.nan, np.float16)
thumbs = np.full((n, 96, 96), np.nan, np.float16)
meta = []
half_min, half_key, cur_key, cur_min = {}, [], None, None
year_frames, year_medians = [], {}
cur_year = None

for k, row in enumerate(samples.itertuples()):
    t = pd.Timestamp(row.time).to_pydatetime()
    b0 = float(sun.B0(t).to_value("deg"))
    l0 = float(sun.L0(t).to_value("deg"))
    cr = float(sun.carrington_rotation_number(t))
    f = archive.frame(row.sample_id, WL, size=SIZE, unit="relative_log")
    img = np.where(f.valid, f.data, np.nan).astype(np.float32)
    mx, my, vis = strip_maps(b0)
    s = cv2.remap(np.nan_to_num(img, nan=-9), mx, my, cv2.INTER_LINEAR, borderValue=-9)
    s[(~vis) | (s < -8)] = np.nan
    strips[k] = s
    small = cv2.resize(np.nan_to_num(img, nan=0), (512, 512), interpolation=cv2.INTER_AREA)
    disk512 = cv2.resize(f.valid.astype(np.float32), (512, 512),
                         interpolation=cv2.INTER_AREA) > 0.99
    small[~disk512] = np.nan
    thumbs[k] = cv2.resize(np.nan_to_num(small, nan=0), (96, 96), interpolation=cv2.INTER_AREA)

    key = int(np.floor(cr * 2))  # Carrington half-rotation
    if key != cur_key:
        if cur_key is not None:
            half_min[cur_key] = cur_min.astype(np.float16)
        cur_key, cur_min = key, small.copy()
    else:
        cur_min = np.fmin(cur_min, small)
    if t.year != cur_year:
        if year_frames:
            year_medians[cur_year] = np.nanmedian(np.stack(year_frames), axis=0).astype(np.float16)
        cur_year, year_frames = t.year, []
    year_frames.append(small.astype(np.float16))
    meta.append({"sample_id": row.sample_id, "time": str(row.time), "b0": b0, "l0": l0, "cr": cr})
    if k % 500 == 0:
        print(f"{k}/{n} {row.time}", flush=True)

half_min[cur_key] = cur_min.astype(np.float16)
year_medians[cur_year] = np.nanmedian(np.stack(year_frames), axis=0).astype(np.float16)
m = pd.DataFrame(meta)
OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    OUT, strips=strips, thumbs=thumbs, lat=LAT, lon=LON,
    sample_id=m.sample_id.values, time=m.time.values, b0=m.b0.values, l0=m.l0.values,
    cr=m.cr.values,
    half_keys=np.array(sorted(half_min)),
    half_min=np.stack([half_min[k] for k in sorted(half_min)]),
    years=np.array(sorted(year_medians)),
    year_median=np.stack([year_medians[y] for y in sorted(year_medians)]),
)
print(f"saved {OUT}: {n} days, {len(half_min)} half-rotations, {len(year_medians)} years")
