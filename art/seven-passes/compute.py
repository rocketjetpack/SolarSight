"""Darkest Pass, extended: the same half-rotation window as the pilot study (13 daily frames
from 2015-08-21 23:59:53 UT, 13.64 days), for all seven channels at native 4096 px.

Saves outputs/art/seven-passes/pass_4096.npz: per channel the running minimum, the frame index (into ids_<wl>) of
the minimum, the running maximum (for comparison), and the frame times.

Run (repo root): .venv/bin/python art/seven-passes/compute.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.art.sources import SolarArchive

START = pd.Timestamp("2015-08-21 23:59:53.84", tz="UTC")
DAYS = 27.2753 / 2
SIZE = 4096
WLS = [94, 131, 171, 193, 211, 304, 335]

archive = SolarArchive()
window = archive.sample_ids(start=START, end=START + pd.Timedelta(days=DAYS))
out = {"ids": np.array(window)}
for wl in WLS:
    ids = [i for i in window if archive.row(i)[f"available_{wl}"]]  # each channel's own frames
    out[f"ids_{wl}"] = np.array(ids)
    lo = hi = arg = None
    for k, sid in enumerate(ids):
        f = archive.frame(sid, wl, size=SIZE)
        d = f.data
        if lo is None:
            lo, hi, arg = d.copy(), d.copy(), np.zeros(d.shape, np.int16)
        else:
            darker = d < lo
            lo[darker] = d[darker]
            arg[darker] = k
            np.maximum(hi, d, out=hi)
    out[f"min_{wl}"], out[f"argmin_{wl}"], out[f"max_{wl}"] = lo, arg, hi
    print(wl, "done", flush=True)
out["times"] = np.array([str(pd.Timestamp(archive.row(i)["time"])) for i in window])
path = Path("outputs/art/seven-passes/pass_4096.npz")
path.parent.mkdir(parents=True, exist_ok=True)
np.savez(path, **out)
print("saved", path, {w: len(out[f"ids_{w}"]) for w in WLS})
