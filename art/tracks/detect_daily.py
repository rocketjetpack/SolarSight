"""Tracks over the whole mission, step 1: spherical centroids from stored daily predictions.

Reads <cache>/predictions_<run>.npy (from scripts/daily_inference.py) and the daily cache's
samples; same detection rule as detect.py (run's thresholds, disk only, SPoCA minimum
areas, 1/mu-weighted centroids on the sphere). Dates whose channels are not all available
are skipped (the model was trained with dropout, but we keep the record clean).

Run (repo root): .venv/bin/python art/tracks/detect_daily.py [cache] [out.parquet]
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solarsight.analysis.diagnostics import SPOCA_MIN_AREA_ARCSEC2, arcsec_per_pixel

sys.path.insert(0, str(Path(__file__).parent))
from detect import observer_vectors, sun_angles  # noqa: E402

cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/daily_v1")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/art/tracks/detections_daily.parquet")
meta = json.loads((cache / "predictions_unet_7ch_scratch.json").read_text())
P = np.load(cache / "predictions_unet_7ch_scratch.npy", mmap_mode="r")
samples = pd.read_parquet(cache / "samples.parquet").set_index("sample_id")
wls = json.loads((cache / "preprocess_config.json").read_text())["wavelengths"]
size = int(meta["image_size"])
px_area = arcsec_per_pixel(size) ** 2
rows, skipped = [], 0
for k, sid in enumerate(meta["sample_ids"]):
    row = samples.loc[sid]
    if not all(bool(row[f"available_{w}"]) for w in wls):
        skipped += 1
        continue
    t = pd.Timestamp(row["time"])
    b0, l0 = sun_angles(t)
    vec, mu, disk = observer_vectors(size, b0)
    for f, feature in enumerate(meta["features"]):
        mask = (P[k, f] >= round(255 * meta["thresholds"][feature])) & disk
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for c in range(1, n):
            area = stats[c, cv2.CC_STAT_AREA] * px_area
            if area < SPOCA_MIN_AREA_ARCSEC2[feature]:
                continue
            sel = labels == c
            w = 1.0 / np.clip(mu[sel], 0.1, None)
            v = (vec[sel] * w[:, None]).sum(0)
            v /= np.linalg.norm(v)
            lon_cm = float(np.degrees(np.arctan2(v[0], v[2])))
            rows.append({"sample_id": sid, "time": t, "feature": feature,
                         "lat": float(np.degrees(np.arcsin(np.clip(v[1], -1, 1)))),
                         "lon_cm": lon_cm, "lon_carr": (l0 + lon_cm) % 360, "b0": b0, "l0": l0,
                         "area_proj_arcsec2": float(area), "area_true_px": float(w.sum()),
                         "prob_mean": float(P[k, f][sel].mean() / 255)})
    if k % 500 == 0:
        print(k, len(meta["sample_ids"]), len(rows), flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows)
df.to_parquet(out, index=False)
print("saved", out, len(df), df.groupby("feature").size().to_dict(), "skipped dates", skipped)
