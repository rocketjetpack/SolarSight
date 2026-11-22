"""Sketch round 2 (cache, 1024 px):

When: four-year max stack; colour = date of the max, mixed between two inks in OKLab
      (early ink -> late ink), lightness = the max. Disk only. Three ink pairs.
Extremes: over one rotation, each pixel keeps whichever extreme (min or max) departs
      further from its own median: darkest darks and brightest brights in one disk.

Run (repo root): .venv/bin/python art/years/sketch_when_extremes.py
"""

import numpy as np
import pandas as pd

from solarsight.art import color, review, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio
from solarsight.preprocessing.geometry import disk_mask, radius_grid

archive = SolarArchive()
DISK = disk_mask(1024, 1.0)
R = radius_grid(1024)
NIGHT = np.array([0.03, 0.027, 0.04], np.float32)


def stack_of(wl, start=None, end=None):
    ids = archive.sample_ids(wavelength=wl, start=start, end=end)
    st = np.stack([archive.frame(i, wl).data.astype(np.float32) for i in ids])
    t = pd.to_datetime([archive.row(i)["time"] for i in ids], utc=True)
    return st, t


def two_ink(value01, frac, early, late, l_lo=0.05, l_hi=0.96):
    """Lightness from value; chroma and hue by mixing two ink colours in OKLab by time."""
    e, l8 = color.to_oklab(early), color.to_oklab(late)
    ab = (1 - frac)[..., None] * e[1:] + frac[..., None] * l8[1:]
    L = l_lo + (l_hi - l_lo) * value01
    # Chroma fades toward black and white so highlights stay clean.
    fade = np.sin(np.pi * np.clip(value01, 0, 1))[..., None] ** 0.7
    lab = np.concatenate([L[..., None], ab * fade], -1)
    return color.oklab_to_srgb(color.gamut_map(lab)).astype(np.float32)


INKS = {
    "madder/indigo": ("#9c3b2e", "#27466e"),
    "ochre/slate": ("#b07a2a", "#4a5f73"),
    "sepia/teal": ("#7a4a2a", "#1f6a6a"),
}

with Studio("years").run("sketch-when-extremes", seed=0) as run:
    imgs, labels = [], []
    for wl in (94, 335, 193):
        st, t = stack_of(wl)
        run.data(f"{wl} all", wavelength=wl, frames=len(t))
        mx = st.max(0)
        arg = st.argmax(0)
        frac = ((t[arg.ravel()] - t[0]) / (t[-1] - t[0])).to_numpy().reshape(arg.shape)
        val = tone.percentile_clip(mx, 1, 99.7, mask=DISK).image
        print(wl, "nan in val:", int(np.isnan(val).sum()), "val<0.02 on disk:",
              int(((val < 0.02) & DISK).sum()))
        for name, (e, l8) in INKS.items():
            rgb = two_ink(val, frac.astype(np.float32), e, l8)
            rgb[~DISK] = NIGHT
            imgs.append(rgb); labels.append(f"when {wl} {name}")
        del st
    for wl, (s0, s1) in ((193, ("2014-01-01", "2014-01-28")), (211, ("2014-01-01", "2014-01-28")),
                         (171, ("2015-08-21", "2015-09-04"))):
        st, t = stack_of(wl, s0, s1)
        med = np.median(st, 0)
        lo, hi = st.min(0), st.max(0)
        ext = np.where(hi - med > med - lo, hi, lo)
        rgb = color.apply_ramp(tone.percentile_clip(ext, 0.5, 99.7, mask=DISK).image,
                               color.ramp(["#07060a", (0.45, 0.03, 65), "#f4ecdd"], 1024))
        rgb[R > 1.15] = NIGHT
        imgs.append(rgb); labels.append(f"extremes {wl} {s0}..{s1} ({len(t)} frames)")
    review.contact_sheet(imgs, labels, columns=4).save(run.path("round2.png"))
