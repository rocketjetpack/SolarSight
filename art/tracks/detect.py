"""Tracks, step 1: the model's detections on every archive date, as spherical centroids.

For each of the 868 dates: run unet_7ch_scratch (float32, masked to the disk), threshold at
the run's chosen operating points, split into connected components, drop components
smaller than SPoCA's minimum areas, and compute each component's centroid on the sphere
(mean of pixel unit vectors weighted by 1/mu, so foreshortened pixels count at their true
area). Saves outputs/art/tracks/detections.parquet.

These are the model's predictions, not labels.

Run (repo root): .venv/bin/python art/tracks/detect.py
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from solarsight.analysis.diagnostics import SPOCA_MIN_AREA_ARCSEC2, arcsec_per_pixel, load_run
from solarsight.art.sources import SolarArchive, probability_maps
from solarsight.preprocessing.geometry import canonical_center, canonical_radius

SIZE = 512
OUT = Path("outputs/art/tracks/detections.parquet")


def sun_angles(t):
    from sunpy.coordinates.sun import B0, L0

    s = pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")
    return float(B0(s).deg), float(L0(s).deg)


def observer_vectors(size, b0_deg):
    """Per-pixel unit vectors in a heliographic frame aligned with the central meridian
    (X west, Y north, Z toward the observer's meridian), plus mu and the disk mask."""
    c0, R = canonical_center(size), canonical_radius(size)
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx - c0) / R
    yu = -(yy - c0) / R
    r2 = x * x + yu * yu
    disk = r2 < 1.0
    z = np.sqrt(np.clip(1 - r2, 0, None))
    b = np.radians(b0_deg)
    Y = yu * np.cos(b) + z * np.sin(b)
    Z = -yu * np.sin(b) + z * np.cos(b)
    return np.stack([x, Y, Z], -1), z, disk


if __name__ == "__main__":
    archive = SolarArchive()
    run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
    px_area = arcsec_per_pixel(SIZE) ** 2
    rows = []
    ids = archive.sample_ids()
    for k, sid in enumerate(ids):
        t = pd.Timestamp(archive.row(sid)["time"])
        b0, l0 = sun_angles(t)
        vec, mu, disk = observer_vectors(SIZE, b0)
        probs = probability_maps(run_m, sid)
        for feature, p in probs.items():
            mask = (p >= run_m.thresholds[feature]) & disk
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            for c in range(1, n):
                area_proj = stats[c, cv2.CC_STAT_AREA] * px_area
                if area_proj < SPOCA_MIN_AREA_ARCSEC2[feature]:
                    continue
                sel = labels == c
                w = 1.0 / np.clip(mu[sel], 0.1, None)
                v = (vec[sel] * w[:, None]).sum(0)
                v /= np.linalg.norm(v)
                lat = float(np.degrees(np.arcsin(np.clip(v[1], -1, 1))))
                lon_cm = float(np.degrees(np.arctan2(v[0], v[2])))
                rows.append({
                    "sample_id": sid, "time": t, "feature": feature, "lat": lat, "lon_cm": lon_cm,
                    "lon_carr": (l0 + lon_cm) % 360, "b0": b0, "l0": l0,
                    "area_proj_arcsec2": float(area_proj), "area_true_px": float(w.sum()),
                    "prob_mean": float(p[sel].mean()),
                })
        if k % 100 == 0:
            print(k, len(ids), len(rows), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print("saved", OUT, len(df), df.groupby("feature").size().to_dict())
