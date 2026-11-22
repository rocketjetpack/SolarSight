"""Immerse in the archive across time and channels (cache, 1024 px, all 868 dates).

Per channel: four-year mean, median, max, min, std; a central-meridian slit-scan (one
column per date, gaps as gaps); windowed min/max stacks of a few lengths.

Run (repo root): .venv/bin/python art/years/immerse_time.py
"""

import numpy as np
import pandas as pd

from solarsight.art import color, review, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio

archive = SolarArchive()
WLS = [304, 171, 193, 211, 335, 94, 131]  # temperature order
LIMITS = {171: (-0.6, 1.1), 193: (-0.7, 1.1), 211: (-0.7, 1.25), 304: (-0.45, 1.0),
          94: (-0.45, 1.6), 131: (-0.5, 1.3), 335: (-0.35, 1.5)}
ink = color.ramp(["#07060a", (0.45, 0.03, 65), "#f4ecdd"], 1024)


def show(x, lim=None, q=(1, 99.5)):
    t = tone.percentile_clip(x, limits=lim) if lim else tone.percentile_clip(x, *q)
    return color.apply_ramp(t.image, ink)


with Studio("years").run("immerse-time", seed=0) as run:
    s = archive.samples.sort_values("time")
    times = pd.to_datetime(s["time"], utc=True)
    stats_imgs, stats_labels, slits, slit_labels = [], [], [], []
    for wl in WLS:
        ids = [i for i in s["sample_id"] if archive.row(i)[f"available_{wl}"]]
        acc = np.zeros((1024, 1024)); acc2 = np.zeros((1024, 1024))
        mx = np.full((1024, 1024), -np.inf); mn = np.full((1024, 1024), np.inf)
        stack_for_median = []
        # slit: one column per calendar day from first to last date (gaps blank)
        day0 = times.min().normalize()
        ndays = int((times.max().normalize() - day0).days) + 1
        slit = np.full((1024, ndays), np.nan, np.float32)
        for k, sid in enumerate(ids):
            f = archive.frame(sid, wl).data.astype(np.float64)
            acc += f; acc2 += f * f
            np.maximum(mx, f, out=mx); np.minimum(mn, f, out=mn)
            if k % 4 == 0:
                stack_for_median.append(f.astype(np.float32))
            d = int((pd.Timestamp(archive.row(sid)["time"]).normalize() - day0).days)
            slit[:, d] = f[:, 511]
        n = len(ids)
        mean = acc / n
        std = np.sqrt(np.maximum(acc2 / n - mean ** 2, 0))
        med = np.median(np.stack(stack_for_median), 0)
        for name, img, lim in (("mean", mean, LIMITS[wl]), ("median", med, LIMITS[wl]),
                               ("max", mx, None), ("min", mn, None), ("std", std, None)):
            stats_imgs.append(show(img, lim)); stats_labels.append(f"{wl} {name}")
        sl = show(np.nan_to_num(slit, nan=LIMITS[wl][0] - 1), LIMITS[wl])
        sl[:, np.isnan(slit[0])] = 0.0
        slits.append(sl); slit_labels.append(f"{wl} central-meridian slit, {ndays} days")
        np.save(run.path(f"slit_{wl}.npy"), slit)
        print(wl, n, "frames")
    review.contact_sheet(stats_imgs, stats_labels, columns=5).save(run.path("stats.png"))
    review.contact_sheet(slits, slit_labels, columns=1, max_width=1500).save(run.path("slits.png"))
