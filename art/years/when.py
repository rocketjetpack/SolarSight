"""When: four years of the Sun's brightest moments, coloured by when they happened.

Per pixel of the registered disk: the maximum over every observation 2012-2015 (a
four-year long exposure at fixed disk positions; rotation smears longitude, never
latitude) and the date of that maximum. Lightness carries the maximum; colour mixes two
inks by date (early -> late). The activity belts' outer edges are early and their inner
edges late: the cycle's drift toward the equator (Sporer's law) in one disk.

Shared renderer for the sketches and the final.
"""

from __future__ import annotations

import numpy as np

from solarsight.art import color, tone
from solarsight.preprocessing.geometry import radius_grid


def time_fraction(arg: np.ndarray, times) -> np.ndarray:
    import pandas as pd

    t = pd.to_datetime(list(times), utc=True)
    span = (t[-1] - t[0]).total_seconds()
    sec = np.array([(x - t[0]).total_seconds() for x in t]) / span
    return sec[arg].astype(np.float32)


def render(mx: np.ndarray, frac: np.ndarray, early: str, late: str, *, value_gamma: float = 1.0,
           hi_pct: float = 99.8, lo_pct: float = 0.1, l_lo: float = 0.04, l_hi: float = 0.93,
           fade_power: float = 0.35, chroma_gain: float = 1.0, offlimb: float | None = 1.12,
           glow: float = 1.0, night=(0.025, 0.022, 0.032)) -> tuple[np.ndarray, dict]:
    """RGB float image and the parameters used."""
    size = mx.shape[0]
    r = radius_grid(size)
    disk = r <= 1.0
    finite = np.isfinite(mx)
    t = tone.percentile_clip(np.where(finite, mx, np.nan), lo_pct, hi_pct, mask=disk & finite)
    v = np.nan_to_num(t.image) ** (1.0 / value_gamma)
    e, l8 = color.to_oklab(early), color.to_oklab(late)
    ab = (1 - frac)[..., None] * e[1:] + frac[..., None] * l8[1:]
    L = l_lo + (l_hi - l_lo) * v
    fade = np.clip(np.sin(np.pi * np.clip(v, 0, 1)), 0, None)[..., None] ** fade_power
    lab = np.concatenate([L[..., None], chroma_gain * ab * fade], -1)
    rgb = color.oklab_to_srgb(color.gamut_map(lab)).astype(np.float32)
    out = np.empty_like(rgb)
    out[:] = np.asarray(night, np.float32)
    out[disk] = rgb[disk]
    if offlimb:  # the same maximum off the limb, uncoloured, fading out by offlimb R_sun
        ring = (~disk) & (r <= offlimb) & finite
        fall = np.clip((offlimb - r) / (offlimb - 1.0), 0, 1) ** 1.5
        grey = (l_lo + (l_hi - l_lo) * v)[..., None] * np.array([1.0, 0.985, 0.955])
        g = np.clip(color.oklab_to_srgb(np.concatenate(
            [(l_lo + (l_hi - l_lo) * v)[..., None], np.zeros(v.shape + (2,))], -1)), 0, 1)
        del grey
        mix = (glow * fall * ring)[..., None]
        out = out * (1 - mix) + g * mix
    params = {"tone": t.params[0], "value_gamma": value_gamma, "inks": [early, late],
              "lightness": [l_lo, l_hi], "fade_power": fade_power, "chroma_gain": chroma_gain,
              "offlimb_r": offlimb, "glow": glow}
    return out.astype(np.float32), params
