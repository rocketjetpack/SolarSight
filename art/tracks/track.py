"""Tracks, step 2: link the daily centroids into tracks across the disk.

A feature's Carrington longitude drifts at omega(lat) - 14.1844 deg/day, with omega the
Snodgrass magnetic-feature rate 14.71 - 2.39 sin^2 - 1.78 sin^4 (deg/day, sidereal). Each
active track predicts where its feature should be on the next date; detections are matched
greedily by great-circle distance within a gate that widens with the gap. Unmatched
detections start tracks; tracks end after a 6-day miss or once rotated past the west limb.

Saves outputs/art/tracks/tracks.parquet (one row per detection, with track_id).

Run (repo root): .venv/bin/python art/tracks/track.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CARR = 14.1844
GATE = {"active_region": (4.0, 1.0), "coronal_hole": (7.0, 1.5)}  # deg, deg per day of gap
MAX_MISS_DAYS = 6.0
IN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/art/tracks/detections.parquet")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/art/tracks/tracks.parquet")


def drift(lat_deg):
    s2 = np.sin(np.radians(lat_deg)) ** 2
    return 14.71 - 2.39 * s2 - 1.78 * s2 * s2 - CARR


def gc_dist(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    d = np.radians(lon2 - lon1)
    c = np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(d)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


df = pd.read_parquet(IN).sort_values("time").reset_index(drop=True)
df["track_id"] = -1
next_id = 0
for feature, (g0, g1) in GATE.items():
    active = {}  # track_id -> dict(lat, lon, time)
    sub = df[df.feature == feature]
    for t, day in sub.groupby("time", sort=True):
        # predicted positions of live tracks
        preds = []
        for tid, tr in list(active.items()):
            dt = (t - tr["time"]).total_seconds() / 86400
            lon = (tr["lon"] + dt * drift(tr["lat"])) % 360
            l0 = day["l0"].iloc[0]
            lon_cm = ((lon - l0 + 180) % 360) - 180
            if dt > MAX_MISS_DAYS or lon_cm > 88:
                del active[tid]
                continue
            preds.append((tid, tr["lat"], lon, dt))
        pairs = []
        for idx, row in day.iterrows():
            for tid, plat, plon, dt in preds:
                d = gc_dist(plat, plon, row.lat, row.lon_carr)
                if d <= g0 + g1 * dt:
                    pairs.append((d, idx, tid))
        used_d, used_t = set(), set()
        for d, idx, tid in sorted(pairs):
            if idx in used_d or tid in used_t:
                continue
            used_d.add(idx); used_t.add(tid)
            df.at[idx, "track_id"] = tid
            active[tid] = {"lat": df.at[idx, "lat"], "lon": df.at[idx, "lon_carr"], "time": t}
        for idx, row in day.iterrows():
            if idx not in used_d:
                df.at[idx, "track_id"] = next_id
                active[next_id] = {"lat": row.lat, "lon": row.lon_carr, "time": t}
                next_id += 1

lengths = df.groupby("track_id").size()
df["track_len"] = df["track_id"].map(lengths)
df.to_parquet(OUT, index=False)
for feature in GATE:
    s = df[df.feature == feature]
    L = s.groupby("track_id").size()
    print(feature, "tracks:", len(L), "with >=3 points:", int((L >= 3).sum()),
          "median length:", float(L[L >= 3].median()))
# The latitude question: area-weighted mean |latitude| of active regions, by half-year.
ar = df[df.feature == "active_region"].copy()
ar["half"] = ar.time.dt.year.astype(str) + np.where(ar.time.dt.month <= 6, "a", "b")
w = ar.area_true_px
g = ar.assign(alat=ar.lat.abs() * w, n=ar.lat.gt(0)).groupby("half")
summary = pd.DataFrame({"mean_abs_lat": g.alat.sum() / g.area_true_px.sum(),
                        "north_frac": g.n.mean(), "detections": g.size()})
print(summary.round(2).to_string())
