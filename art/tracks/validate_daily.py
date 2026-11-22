"""Validate the model on 2010-2026 before rendering anything from it.

1. One day per year (the 15th of a fixed month): 193 A with the model's coronal-hole (blue)
   and active-region (orange) predictions outlined, disk only. A sheet to eyeball.
2. Yearly statistics from detections_daily.parquet: active regions per day, coronal holes
   per day, mean |latitude| of active regions, share of coronal holes above 50 deg.
3. Frame QC: excluded frames per year and channel (instrument degradation shows here).

Run (repo root): .venv/bin/python art/tracks/validate_daily.py [cache] [detections]
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solarsight.art import review, tone
from solarsight.art.sources import SolarArchive
from solarsight.preprocessing.geometry import disk_mask

cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/daily_v1")
det_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
    "outputs/art/tracks/detections_daily.parquet")
out = Path("outputs/art/tracks/validation")
out.mkdir(parents=True, exist_ok=True)

meta = json.loads((cache / "predictions_unet_7ch_scratch.json").read_text())
P = np.load(cache / "predictions_unet_7ch_scratch.npy", mmap_mode="r")
pos = {sid: k for k, sid in enumerate(meta["sample_ids"])}
archive = SolarArchive(cache)
size = int(meta["image_size"])
disk = disk_mask(size, 1.0)

# 1. one day per year
imgs, labels = [], []
for year in range(2010, 2027):
    ids = archive.sample_ids(wavelength=193, start=f"{year}-09-15", end=f"{year}-09-25")
    if not ids:
        ids = archive.sample_ids(wavelength=193, start=f"{year}-07-15", end=f"{year}-07-25")
    if not ids:
        continue
    sid = ids[0]
    f = archive.frame(sid, 193, size=size)
    base = tone.percentile_clip(f.data, limits=(-0.7, 1.1)).image
    rgb = np.repeat(base[..., None], 3, -1).astype(np.float32)
    rgb[~disk] *= 0.25
    for c, col in ((0, (0.35, 0.65, 1.0)), (1, (1.0, 0.62, 0.25))):
        feature = meta["features"][c]
        m = ((P[pos[sid], c] >= round(255 * meta["thresholds"][feature])) & disk).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contours, -1, col, 1, cv2.LINE_AA)
    imgs.append(rgb)
    labels.append(sid.removeprefix("daily_"))
review.contact_sheet(imgs, labels, columns=6).save(out / "one_day_per_year.png")

# 2. yearly statistics
det = pd.read_parquet(det_path)
det["year"] = det.time.dt.year
days = pd.Series(pd.to_datetime(archive.samples["time"], utc=True).dt.year.values).value_counts()
ar, ch = det[det.feature == "active_region"], det[det.feature == "coronal_hole"]
stats = pd.DataFrame({
    "days": days,
    "AR_per_day": ar.groupby("year").size() / days,
    "CH_per_day": ch.groupby("year").size() / days,
    "AR_mean_abs_lat": ar.assign(a=ar.lat.abs()).groupby("year").a.mean(),
    "CH_share_above_50": ch.assign(h=ch.lat.abs() > 50).groupby("year").h.mean(),
}).sort_index().round(2)
print(stats.to_string())
stats.to_csv(out / "yearly.csv")

# 3. frame QC by year and channel
frames = pd.read_parquet(cache / "frames.parquet")
frames["year"] = frames.date_obs.dt.year
qc = frames.assign(bad=frames.excluded != "").pivot_table(index="year", columns="wavelength",
                                                         values="bad", aggfunc="mean").round(3)
print("\nshare of frames excluded by QC:\n", qc.to_string())
qc.to_csv(out / "qc_by_year.csv")
