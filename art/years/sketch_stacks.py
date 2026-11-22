"""Sketch: long exposures of the archive. Window length x statistic x channel, and
'when was each place brightest' (hue = date of the maximum, lightness = the maximum).

Run (repo root): .venv/bin/python art/years/sketch_stacks.py
"""

import numpy as np
import pandas as pd

from solarsight.art import color, review, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio

archive = SolarArchive()
s = archive.samples.sort_values("time")
INK = color.ramp(["#07060a", (0.45, 0.03, 65), "#f4ecdd"], 1024)


def load_stack(wl, start=None, end=None, step=1):
    ids = archive.sample_ids(wavelength=wl, start=start, end=end)[::step]
    stack = np.stack([archive.frame(i, wl).data.astype(np.float16) for i in ids])
    t = pd.to_datetime([archive.row(i)["time"] for i in ids], utc=True)
    return stack, t


def lightness_hue(value01, hue01, chroma=0.11, l_lo=0.06, l_hi=0.97, h0=20.0, h1=250.0):
    """OKLCH: lightness from value, hue from a time fraction (warm early -> cool late)."""
    L = l_lo + (l_hi - l_lo) * value01
    C = chroma * np.sin(np.pi * np.clip(value01, 0, 1)) ** 0.8  # no chroma at black/white
    h = h0 + (h1 - h0) * hue01
    lab = color.oklch_to_oklab(np.stack([L, C, h], -1))
    return color.oklab_to_srgb(color.gamut_map(lab)).astype(np.float32)


with Studio("years").run("sketch-stacks", seed=0) as run:
    imgs, labels = [], []
    for wl in (94, 335, 171, 304, 193):
        stack, t = load_stack(wl)
        run.data(f"{wl} x {len(t)}", wavelength=wl, first=str(t[0]), last=str(t[-1]))
        for name, img in (("max", stack.max(0)), ("p98", np.percentile(stack, 98, axis=0)),
                          ("p90", np.percentile(stack, 90, axis=0))):
            img = img.astype(np.float32)
            imgs.append(color.apply_ramp(tone.percentile_clip(img, 1, 99.8).image, INK))
            labels.append(f"{wl} 4 yr {name}")
        # when was each place brightest?
        arg = stack.argmax(0)
        frac = ((t[arg.ravel()] - t[0]) / (t[-1] - t[0])).to_numpy().reshape(arg.shape)
        val = tone.percentile_clip(stack.max(0).astype(np.float32), 1, 99.8).image
        imgs.append(lightness_hue(val, frac))
        labels.append(f"{wl} 4 yr max, hue = when")
        if wl in (193,):
            mn = stack.min(0).astype(np.float32)
            imgs.append(color.apply_ramp(tone.percentile_clip(mn, 0.5, 99.5).image, INK))
            labels.append(f"{wl} 4 yr min")
            arg = stack.argmin(0)
            frac = ((t[arg.ravel()] - t[0]) / (t[-1] - t[0])).to_numpy().reshape(arg.shape)
            imgs.append(lightness_hue(1 - tone.percentile_clip(mn, 0.5, 99.5).image, frac))
            labels.append(f"{wl} 4 yr min, hue = when (inverted)")
        del stack
    # window length on 94 max
    for start, end, lab in (("2014-01-01", "2014-01-28", "1 rotation"),
                            ("2014-01-01", "2014-04-01", "3 rotations"),
                            ("2014-01-01", "2015-01-01", "1 year")):
        st, _ = load_stack(94, start, end)
        imgs.append(color.apply_ramp(tone.percentile_clip(st.max(0).astype(np.float32), 1, 99.8).image, INK))
        labels.append(f"94 max, {lab}")
    review.contact_sheet(imgs, labels, columns=5).save(run.path("stacks.png"))
