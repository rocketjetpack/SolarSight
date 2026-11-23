"""Daily share of the visible disk each model marks, for the timeline band (look.timeline).

From the daily sweep's stored predictions (scripts/daily_inference.py): per sample, the
fraction of the disk (r <= 1.0 R_sun on the canonical grid) above the model's threshold, for
coronal holes and active regions (unet_7ch_scratch) and filaments (the 1024 px ensemble).
Projected area, not corrected for foreshortening. Model predictions, not labels.

    .venv/bin/python art/rotation/areas.py [start] [end]   # default 2023-12-25 .. 2026-01-07
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from solarsight.preprocessing.geometry import radius_grid

CACHE = "data/processed/daily_v1"
OUT = "data/processed/rotation/areas_daily.parquet"
MODELS = {"unet_7ch_scratch": ("coronal_hole", "active_region"),
          "filament_1024_ensemble": ("filament",)}

start = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2023-12-25", tz="UTC")
end = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2026-01-07", tz="UTC")
samples = pd.read_parquet(f"{CACHE}/samples.parquet")
times = pd.to_datetime(samples["time"], utc=True)
keep = np.flatnonzero(((times >= start) & (times < end)).to_numpy())
out = {"time": times.iloc[keep].to_numpy(), "sample_id": samples["sample_id"].iloc[keep].to_numpy()}
for name, features in MODELS.items():
    meta = json.loads(open(f"{CACHE}/predictions_{name}.json").read())
    probs = np.load(f"{CACHE}/predictions_{name}.npy", mmap_mode="r")
    pos = {sid: i for i, sid in enumerate(meta["sample_ids"])}
    disk = radius_grid(meta["image_size"]) <= 1.0
    for channel, feature in enumerate(features):
        threshold = meta["thresholds"][feature] * 255
        out[feature] = [float((probs[pos[sid], channel][disk] > threshold).mean())
                        if sid in pos else np.nan for sid in out["sample_id"]]
df = pd.DataFrame(out)
df.to_parquet(OUT)
print(OUT, len(df), "days")
