"""Renderers for the Extremes variations: Darkest Pass and When, and their crossings.

- ``darkest``: Darkest Pass's look. Lightness from the per-pixel minimum through a two-ink
  OKLab ramp on paper. The ramp's dark end sits at the clip floor, so the darkest ink means
  "at or below the darkest the data can record", and clipped pixels print there.
- ``darkest_when``: the same lightness, with hue from the day the minimum happened (When's
  two inks, early -> late); clipped pixels, whose day is unknown, stay uncoloured.
- ``brightest``: When's look. Lightness from the per-pixel maximum on a night ground, hue
  from the date of the maximum; clipped (saturated) pixels at their bound ("at least this
  bright"), uncoloured. Forcing them to the top of the tone range overstates them: in
  intensity units a later unclipped value can exceed an earlier clipped bound.
"""

from __future__ import annotations

import numpy as np

from solarsight.art import color
from solarsight.preprocessing.geometry import radius_grid

PAPER = "#f5f0e6"
DP_INK = [(0.11, 0.03, 290), (0.40, 0.03, 300), (0.80, 0.02, 80), "#ece4d4"]  # Darkest Pass
EARLY, LATE = "#b07a2a", "#4a5f73"  # When
NIGHT = (0.025, 0.022, 0.032)


def disk_alpha(size: int, radius: float = 1.0) -> np.ndarray:
    """Anti-aliased disk coverage (1 px edge) at ``radius`` solar radii."""
    r = radius_grid(size).astype(np.float64)
    px = 1.0 / (0.390625 * size)
    return np.clip((radius - r) / px + 0.5, 0, 1).astype(np.float32)


def date_fraction(stack: dict) -> np.ndarray:
    """0..1 position of each pixel's extreme in the window (NaN where unknown)."""
    t = stack["times"]
    span = max((t[-1] - t[0]).total_seconds(), 1.0)
    sec = np.array([(x - t[0]).total_seconds() for x in t]) / span
    arg = stack["arg"]
    out = np.where(arg >= 0, sec[np.clip(arg, 0, None)], np.nan).astype(np.float32)
    out[stack["censored"]] = np.nan
    return out


def smooth_dates(frac: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised Gaussian smoothing of a date field: unknown (NaN) pixels carry no weight
    and stay unknown. For colour only; lightness keeps full detail."""
    if sigma <= 0:
        return frac
    import cv2

    known = np.isfinite(frac).astype(np.float32)
    num = cv2.GaussianBlur(np.nan_to_num(frac, nan=0.0), (0, 0), sigma)
    den = cv2.GaussianBlur(known, (0, 0), sigma)
    out = np.where(den > 1e-3, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    out[known == 0] = np.nan
    return out


def _tone(value: np.ndarray, lo: float, hi: float, gamma: float = 1.0) -> np.ndarray:
    x = np.clip((value - lo) / (hi - lo), 0, 1)
    return x ** gamma if gamma != 1.0 else x


def darkest(stack: dict, lo: float, hi: float, *, ink=DP_INK, paper: str = PAPER,
            gamma: float = 1.0) -> np.ndarray:
    v = np.where(stack["censored"], lo, stack["value"])
    x = _tone(np.nan_to_num(v, nan=hi, posinf=hi), lo, hi, gamma)
    rgb = color.apply_ramp(x, color.ramp(ink, 4096))
    a = disk_alpha(v.shape[0])[..., None]
    p = np.asarray(color.hex_to_rgb(paper), np.float32)
    return (rgb * a + p * (1 - a)).astype(np.float32)


def _date_lab(L: np.ndarray, frac: np.ndarray, early: str, late: str, chroma_gain: float,
              fade_power: float, v: np.ndarray) -> np.ndarray:
    e, l8 = color.to_oklab(early), color.to_oklab(late)
    f = np.nan_to_num(frac, nan=0.5)
    ab = (1 - f)[..., None] * e[1:] + f[..., None] * l8[1:]
    known = np.isfinite(frac)[..., None]
    fade = np.clip(np.sin(np.pi * np.clip(v, 0, 1)), 0, None)[..., None] ** fade_power
    return np.concatenate([L[..., None], chroma_gain * ab * fade * known], -1)


def darkest_when(stack: dict, lo: float, hi: float, *, early: str = EARLY, late: str = LATE,
                 paper: str = PAPER, l_lo: float = 0.13, l_hi: float = 0.93,
                 chroma_gain: float = 1.0, fade_power: float = 0.5,
                 gamma: float = 1.0) -> np.ndarray:
    v = np.where(stack["censored"], lo, stack["value"])
    x = _tone(np.nan_to_num(v, nan=hi, posinf=hi), lo, hi, gamma)
    L = l_lo + (l_hi - l_lo) * x
    lab = _date_lab(L, date_fraction(stack), early, late, chroma_gain, fade_power, x)
    rgb = color.oklab_to_srgb(color.gamut_map(lab)).astype(np.float32)
    a = disk_alpha(v.shape[0])[..., None]
    p = np.asarray(color.hex_to_rgb(paper), np.float32)
    return (rgb * a + p * (1 - a)).astype(np.float32)


def brightest(stack: dict, lo: float, hi: float, *, early: str = EARLY, late: str = LATE,
              night=NIGHT, l_lo: float = 0.04, l_hi: float = 0.93, chroma_gain: float = 0.75,
              fade_power: float = 0.35, gamma: float = 1 / 1.1, offlimb: float | None = 1.08,
              glow: float = 0.55, date_sigma: float = 0.0) -> np.ndarray:
    """When's renderer, censoring-aware. ``gamma`` < 1 lifts mid-tones (When's
    value_gamma 1.1 is gamma 1/1.1 here)."""
    size = stack["value"].shape[0]
    v = stack["value"]  # clipped pixels at their bound: "at least this bright"
    finite = np.isfinite(v)
    x = _tone(np.where(finite, v, lo), lo, hi, gamma)
    L = l_lo + (l_hi - l_lo) * x
    frac = smooth_dates(date_fraction(stack), date_sigma)
    lab = _date_lab(L, frac, early, late, chroma_gain, fade_power, x)
    rgb = np.clip(color.oklab_to_srgb(color.gamut_map(lab)), 0, 1).astype(np.float32)
    r = radius_grid(size)
    a = disk_alpha(size)[..., None]
    out = np.empty_like(rgb)
    out[:] = np.asarray(night, np.float32)
    out = rgb * a + out * (1 - a)
    if offlimb:  # the same maximum beyond the limb, uncoloured, fading out by offlimb R_sun
        ring = (r > 1.0) & (r <= offlimb) & finite
        fall = np.clip((offlimb - r) / (offlimb - 1.0), 0, 1) ** 1.5
        grey = np.clip(color.oklab_to_srgb(np.concatenate(
            [L[..., None], np.zeros(L.shape + (2,))], -1)), 0, 1)
        mix = (glow * fall * ring)[..., None]
        out = out * (1 - mix) + grey * mix
    return out.astype(np.float32)


def quiet_level(stack: dict, archive, wavelength: int) -> float:
    """The window's typical disk brightness in the stack's unit: median over frames of each
    frame's on-disk median (Darkest Pass's upper tone limit, relative_log 0, in this unit)."""
    unit = stack["config"]["unit"]
    vals = []
    for sid in stack["ids"]:
        row = archive.row(str(sid))
        b = float(row[f"median_byte_{wavelength}"])
        table = archive.table(str(sid), wavelength, unit)
        vals.append(float(np.interp(b, np.arange(256), table)))
    return float(np.median(vals))
