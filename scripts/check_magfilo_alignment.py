"""Check how GONG H-alpha JPEGs (MAGFiLO) align with SDO/AIA 304 A at the same minute.

For a sample of MAGFiLO images spread over the year (so the solar P-angle spans its range):
fetch the Helioviewer AIA 304 frame nearest the GONG observation, register it to the canonical
grid (disk centred, solar north up), map the GONG disk onto the same grid from its fitted limb,
and find the rotation (and flip) that best correlates the two after a high-pass filter
(filaments are dark and the chromospheric network is bright in both). If the GONG JPEGs are
already north-up, the best rotation is ~0 for every P-angle.

Run from the repository root: python scripts/check_magfilo_alignment.py [n_samples]
"""

import json
import sys
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from solarsight.data.daily_frames import fetch_one
from solarsight.data.frame_store import FrameStore
from solarsight.data.gong import fit_limb, load_gray, read_header
from solarsight.data.helioviewer import HelioviewerClient
from solarsight.preprocessing.frame import load_registered_frame
from solarsight.preprocessing.geometry import canonical_center, canonical_radius, radius_grid

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
SIZE = 512
STORE = FrameStore("data/raw/helioviewer")
OUT = Path("outputs/magfilo_alignment")
OUT.mkdir(parents=True, exist_ok=True)

recs = [json.loads(line) for line in Path("data/manifests/magfilo_gong.jsonl").read_text()
        .splitlines()]
recs = [r for r in recs if r["status"] == "stored"]
for r in recs:
    r["P"] = float(read_header(r["hdr"])["SOLAR-P"])
recs.sort(key=lambda r: r["P"])
picks = [recs[int(i)] for i in np.linspace(0, len(recs) - 1, min(N, len(recs)))]


def gong_to_canonical(gray, fit, angle_deg, flip):
    """Affine from GONG pixels to the canonical grid, rotating by angle about disk centre."""
    c0, R = canonical_center(SIZE), canonical_radius(SIZE)
    s = R / fit.radius
    th = np.radians(angle_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    if flip == "x":
        rot = rot @ np.diag([-1, 1])
    elif flip == "y":
        rot = rot @ np.diag([1, -1])
    m = s * rot
    t = np.array([c0, c0]) - m @ np.array([fit.cx, fit.cy])
    return cv2.warpAffine(gray, np.hstack([m, t[:, None]]), (SIZE, SIZE),
                          flags=cv2.INTER_AREA, borderValue=0)


def highpass(img, disk):
    """Band-pass (difference of Gaussians, 2.5 and 20 px at 512): plage and filaments,
    not the fine network textures that differ between H-alpha and 304 A."""
    hp = gaussian_filter(img, 2.5) - gaussian_filter(img, 20)
    hp = np.where(disk, hp, 0)
    return (hp - hp[disk].mean()) / (hp[disk].std() + 1e-9)


disk = radius_grid(SIZE) < 0.9
client = HelioviewerClient()
rows = []
for r in picks:
    t = pd.Timestamp(r["date_captured"], tz="UTC").to_pydatetime()
    rec, outcome, _ = fetch_one(t, 304, client, STORE, timedelta(minutes=10))
    if rec.status != "stored":
        rows.append({"file": r["file_name"], "P": r["P"], "error": rec.error_message[:80]})
        continue
    aia = load_registered_frame(STORE, rec.frame, SIZE).image.astype(np.float32) / 255
    gray = load_gray(r["jpg"])
    fit = fit_limb(gray)
    a = highpass(aia, disk)
    best = (-np.inf, None, None)
    for flip in ("none", "x", "y"):
        for ang in np.arange(-30, 30.25, 0.5):
            g = highpass(gong_to_canonical(gray, fit, ang, flip), disk)
            c = float((a * g)[disk].mean())
            if c > best[0]:
                best = (c, ang, flip)
    c0 = float((a * highpass(gong_to_canonical(gray, fit, 0, "none"), disk))[disk].mean())
    rows.append({"file": r["file_name"], "time": r["date_captured"], "P": round(r["P"], 2),
                 "aia_offset_s": rec.time_offset_seconds, "best_angle": best[1],
                 "best_flip": best[2], "corr_best": round(best[0], 3), "corr_at_0": round(c0, 3),
                 "limb_rms": round(fit.rms, 2)})
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / "alignment.csv", index=False)
print(df.to_string())
