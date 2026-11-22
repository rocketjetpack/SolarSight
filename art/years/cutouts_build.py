"""Cut every labelled coronal hole from its own day's 193 A frame at a given size, with its
interior tone; save to outputs/art/years/cutouts_<size>.pkl for layout.

Run (repo root): .venv/bin/python art/years/cutouts_build.py 2048
"""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from solarsight.art import tone
from solarsight.art.sources import SolarArchive

size = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
LIM = (-1.3, -0.2)
archive = SolarArchive()
items = []
for k, sid in enumerate(archive.sample_ids(feature="coronal_hole", wavelength=193)):
    polys = archive.labels(sid).get("coronal_hole", [])
    if not polys:
        continue
    frame = archive.frame(sid, 193, size=size)
    v = tone.percentile_clip(frame.data, limits=LIM).image
    for j, p in enumerate(polys):
        px = frame.to_pixels(p)
        x0, y0 = np.maximum(np.floor(px.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(px.max(0)).astype(int) + 2, size - 1)
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillPoly(m, [np.round((px - [x0, y0]) * 16).astype(np.int32)], 1.0,
                     lineType=cv2.LINE_AA, shift=4)
        items.append({"sid": sid, "poly": j, "time": frame.time.isoformat(),
                      "area": float(m.sum()), "v": v[y0:y1, x0:x1].astype(np.float16),
                      "m": m.astype(np.float16), "censored": float(frame.censored_low[y0:y1, x0:x1].mean())})
    if k % 50 == 0:
        print(k, len(items), flush=True)
out = Path(f"outputs/art/years/cutouts_{size}.pkl")
out.write_bytes(pickle.dumps({"items": items, "lim": LIM, "size": size}))
print("saved", out, len(items))
