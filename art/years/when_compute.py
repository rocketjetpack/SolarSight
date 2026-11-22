"""Stream every native 4096 px frame of one channel: running max and the date of the max.

Saves outputs/art/years/when_<wl>_<size>.npz with max (float32), arg (int16 index into
times), times (ISO strings) and the sample ids. Registered in float (sources.frame).

Run (repo root): .venv/bin/python art/years/when_compute.py 94 [size]
"""

import sys
from pathlib import Path

import numpy as np

from solarsight.art.sources import SolarArchive

wl = int(sys.argv[1])
size = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
archive = SolarArchive()
ids = archive.sample_ids(wavelength=wl)
mx = np.full((size, size), -np.inf, np.float32)
arg = np.zeros((size, size), np.int16)
times = []
for k, sid in enumerate(ids):
    f = archive.frame(sid, wl, size=size)
    data = np.where(f.valid, f.data, -np.inf).astype(np.float32)
    better = data > mx
    mx[better] = data[better]
    arg[better] = k
    times.append(str(f.time.isoformat()))
    if k % 100 == 0:
        print(wl, k, len(ids), flush=True)
out = Path(f"outputs/art/years/when_{wl}_{size}.npz")
np.savez(out, max=mx, arg=arg, times=np.array(times), ids=np.array(ids))
print("saved", out, flush=True)
