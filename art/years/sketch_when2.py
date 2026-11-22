"""Sketch round 3 for When (cache, 1024): highlights, value curve, chroma, off-limb glow.

Run (repo root): PYTHONPATH=art/years .venv/bin/python art/years/sketch_when2.py
"""

import numpy as np

from solarsight.art import review
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio
from when import render, time_fraction

archive = SolarArchive()
with Studio("years").run("sketch-when2", seed=0) as run:
    imgs, labels = [], []
    for wl in (94, 335):
        ids = archive.sample_ids(wavelength=wl)
        mx = np.full((1024, 1024), -np.inf, np.float32)
        arg = np.zeros((1024, 1024), np.int64)
        times = []
        for k, sid in enumerate(ids):
            f = archive.frame(sid, wl)
            better = f.data > mx
            mx[better] = f.data[better]; arg[better] = k
            times.append(f.time)
        frac = time_fraction(arg, times)
        run.data(f"{wl} all", frames=len(ids))
        for label, kw in (
            ("baseline (round 2)", dict(l_hi=0.96, fade_power=0.7, offlimb=None)),
            ("l_hi .93 fade .35", dict()),
            ("+ gamma 1.25", dict(value_gamma=1.25)),
            ("+ gamma 0.8 chroma 1.3", dict(value_gamma=0.8, chroma_gain=1.3)),
            ("sepia/teal", dict(early="#7a4a2a", late="#1f6a6a")),
        ):
            early = kw.pop("early", "#b07a2a"); late = kw.pop("late", "#4a5f73")
            img, _ = render(mx, frac, early, late, **kw)
            imgs.append(img); labels.append(f"{wl} {label}")
    review.contact_sheet(imgs, labels, columns=5).save(run.path("round3.png"))
