"""Colour for data art: OKLab/OKLCH ramps, lightness checks, duotones, composites.

OKLab (Björn Ottosson, 2020) is a perceptual colour space: equal steps in L look like
equal steps in lightness. Ramps built here interpolate in OKLab, are gamut-mapped into
sRGB by reducing chroma (hue and lightness kept), and can be checked for the flat spots
and reversals that make a colormap invent or hide structure (Kovesi 2015).

Colour arguments ("anchors") are either a hex string ("#1b1035") or an OKLCH tuple
(L in 0-1, C roughly 0-0.37, h in degrees).

The AIA colormaps (``aia_ramp``) are conventions from Schrijver's aia_lct.pro, not
perceptual designs. Use them as a reference or a deliberate quotation, not a default.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Color = str | tuple[float, float, float]

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M2_INV = np.array([[1.0, 0.3963377774, 0.2158037573],
                    [1.0, -0.1055613458, -0.0638541728],
                    [1.0, -0.0894841775, -1.2914855480]])
_M1_INV = np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                    [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010]])


# --- conversions --------------------------------------------------------------------


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.asarray(lin, dtype=np.float64)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.abs(c) ** (1 / 2.4) - 0.055)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lms = srgb_to_linear(rgb) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    lms = (np.asarray(lab, dtype=np.float64) @ _M2_INV.T) ** 3
    return lms @ _M1_INV.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """OKLab -> sRGB in [0, 1]. Out-of-gamut colours are clipped; use ``gamut_map`` first."""
    return np.clip(linear_to_srgb(oklab_to_linear(lab)), 0.0, 1.0)


def oklch_to_oklab(lch: np.ndarray) -> np.ndarray:
    lch = np.asarray(lch, dtype=np.float64)
    h = np.radians(lch[..., 2])
    return np.stack([lch[..., 0], lch[..., 1] * np.cos(h), lch[..., 1] * np.sin(h)], axis=-1)


def oklab_to_oklch(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    return np.stack([lab[..., 0], c, h], axis=-1)


def hex_to_rgb(color: str) -> np.ndarray:
    s = color.lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"not a hex colour: {color!r}")
    return np.array([int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def rgb_to_hex(rgb: Sequence[float]) -> str:
    r, g, b = (int(round(float(np.clip(v, 0, 1)) * 255)) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def to_oklab(color: Color) -> np.ndarray:
    """Hex string or OKLCH tuple -> OKLab (3,)."""
    if isinstance(color, str):
        return srgb_to_oklab(hex_to_rgb(color))
    lch = np.asarray(color, dtype=np.float64)
    if lch.shape != (3,):
        raise ValueError(f"expected a hex string or an (L, C, h) tuple, got {color!r}")
    return oklch_to_oklab(lch)


def in_gamut(lab: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    lin = oklab_to_linear(lab)
    return np.all((lin >= -tol) & (lin <= 1 + tol), axis=-1)


def gamut_map(lab: np.ndarray, iterations: int = 24) -> np.ndarray:
    """Bring OKLab colours into sRGB by reducing chroma (bisection); L and hue are kept."""
    lch = oklab_to_oklch(lab)
    lch[..., 0] = np.clip(lch[..., 0], 0.0, 1.0)
    ok = in_gamut(oklch_to_oklab(lch))
    if np.all(ok):
        return oklch_to_oklab(lch)
    lo = np.zeros(lch.shape[:-1])
    hi = lch[..., 1].copy()
    for _ in range(iterations):
        mid = (lo + hi) / 2
        trial = lch.copy()
        trial[..., 1] = mid
        good = in_gamut(oklch_to_oklab(trial))
        lo = np.where(good, mid, lo)
        hi = np.where(good, hi, mid)
    lch[..., 1] = np.where(ok, lch[..., 1], lo)
    return oklch_to_oklab(lch)


# --- ramps --------------------------------------------------------------------------


def ramp(anchors: Sequence[Color], n: int = 256,
         positions: Sequence[float] | None = None) -> np.ndarray:
    """(n, 3) sRGB ramp interpolated in OKLab through ``anchors`` (gamut-mapped)."""
    if len(anchors) < 2:
        raise ValueError("a ramp needs at least two anchors")
    labs = np.array([to_oklab(a) for a in anchors])
    pos = np.linspace(0, 1, len(anchors)) if positions is None else np.asarray(positions, float)
    if len(pos) != len(anchors) or np.any(np.diff(pos) <= 0) or pos[0] != 0 or pos[-1] != 1:
        raise ValueError("positions must increase strictly from 0 to 1, one per anchor")
    t = np.linspace(0, 1, n)
    lab = np.stack([np.interp(t, pos, labs[:, i]) for i in range(3)], axis=-1)
    return oklab_to_srgb(gamut_map(lab))


def lightness(rgb: np.ndarray) -> np.ndarray:
    """OKLab L (0 black - 1 white) of sRGB colours."""
    return srgb_to_oklab(rgb)[..., 0]


def lightness_report(colors: np.ndarray, steps: int = 32, tol: float = 1e-3) -> dict:
    """How well a ramp's lightness tracks the data (Kovesi's criteria).

    - ``monotonic``: lightness only rises (or only falls) along the ramp, allowing ``tol``
      for 8-bit rounding in tabulated colormaps.
    - ``max_reversal``: largest step against the main direction.
    - ``uniformity``: std / mean of the absolute lightness change over ``steps`` equal
      segments of the ramp (0 is perfectly even). Measured on segments, not entries, so
      8-bit tables aren't penalised for rounding. Above ~0.5, some part of the data range
      gets several times the contrast of another: structure there is exaggerated, and
      elsewhere it is hidden.
    - ``max_step_ratio``: the steepest segment's change over the mean change.
    - ``flat_fraction``: share of segments with less than a quarter of the mean change.
    """
    L = lightness(np.asarray(colors))
    direction = 1.0 if L[-1] >= L[0] else -1.0
    against = np.clip(-direction * np.diff(L), 0, None)
    coarse = np.interp(np.linspace(0, len(L) - 1, steps + 1), np.arange(len(L)), L)
    mag = np.abs(np.diff(coarse))
    mean = float(mag.mean()) if mag.size else 0.0
    return {
        "lightness_start": float(L[0]),
        "lightness_end": float(L[-1]),
        "monotonic": bool(np.all(against <= tol)),
        "max_reversal": float(against.max()) if against.size else 0.0,
        "uniformity": float(mag.std() / mean) if mean > 0 else float("inf"),
        "max_step_ratio": float(mag.max() / mean) if mean > 0 else float("inf"),
        "flat_fraction": float(np.mean(mag < 0.25 * mean)) if mean > 0 else 1.0,
    }


def apply_ramp(x01: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Map [0, 1] data through a ramp -> (..., 3) float32 sRGB, interpolating between entries.

    NaN maps to 0. The entries are evenly spaced, so the entry below each value is found by
    index arithmetic rather than a search (same result as ``np.interp`` to float32 rounding,
    about 4x faster on large images).
    """
    colors = np.asarray(colors, dtype=np.float64)[:, :3]
    n = len(colors)
    x = np.array(np.clip(np.nan_to_num(np.asarray(x01, dtype=np.float64), nan=0.0), 0, 1))
    if n == 1:
        return np.broadcast_to(colors[0], x.shape + (3,)).astype(np.float32)
    x *= n - 1
    i = x.astype(np.intp)
    np.minimum(i, n - 2, out=i)
    x -= i  # fraction of the way to the next entry
    out = (colors[1:] - colors[:-1])[i]
    out *= x[..., None]
    out += colors[i]
    return out.astype(np.float32)


def duotone(x01: np.ndarray, dark: Color, light: Color, n: int = 1024) -> np.ndarray:
    return apply_ramp(x01, ramp([dark, light], n))


def tritone(x01: np.ndarray, dark: Color, mid: Color, light: Color,
            mid_position: float = 0.5, n: int = 1024) -> np.ndarray:
    return apply_ramp(x01, ramp([dark, mid, light], n, positions=[0, mid_position, 1]))


def aia_ramp(wavelength: int, n: int = 256) -> np.ndarray:
    """The standard SDO/AIA colormap for a channel (via sunpy), as (n, 3) sRGB."""
    import matplotlib
    from sunpy.visualization import colormaps  # noqa: F401  (registers the sdoaia maps)

    cmap = matplotlib.colormaps[f"sdoaia{wavelength}"]
    return np.asarray(cmap(np.linspace(0, 1, n)))[:, :3]


# --- composites ---------------------------------------------------------------------


def chromatic_composite(channels: dict[int, np.ndarray]) -> np.ndarray:
    """Three wavelengths -> RGB in chromatic order: longest wavelength (lowest energy) red.

    Rector et al. (2007) convention; for AIA, {211: R, 193: G, 171: B}. Inputs are [0, 1]
    arrays (tone each channel first). Not "true colour": EUV has none.
    """
    if len(channels) != 3:
        raise ValueError("chromatic_composite takes exactly three channels")
    order = sorted(channels, reverse=True)
    return np.stack([np.clip(channels[w], 0, 1) for w in order], axis=-1).astype(np.float32)


def tint(x01: np.ndarray, color: Color) -> np.ndarray:
    """A [0, 1] layer coloured by one colour (black where x = 0)."""
    rgb = oklab_to_srgb(gamut_map(to_oklab(color)))
    return (np.clip(x01, 0, 1)[..., None] * rgb).astype(np.float32)


def screen(*layers: np.ndarray) -> np.ndarray:
    """Screen blend: 1 - prod(1 - layer). Combines tinted channels without clipping to white."""
    out = np.ones_like(np.asarray(layers[0], dtype=np.float32))
    for layer in layers:
        out *= 1.0 - np.clip(layer, 0, 1)
    return (1.0 - out).astype(np.float32)


# --- palettes for marks -------------------------------------------------------------


def weighted_choice(colors: Sequence[Color], weights: Sequence[float], n: int,
                    rng: np.random.Generator) -> np.ndarray:
    """``n`` sRGB colours drawn from a weighted palette (e.g. 70/20/10, after Tyler Hobbs)."""
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != len(colors) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("need one non-negative weight per colour")
    rgbs = np.array([oklab_to_srgb(gamut_map(to_oklab(c))) for c in colors])
    return rgbs[rng.choice(len(colors), size=n, p=w / w.sum())]


def jitter_hue(rgb: np.ndarray, degrees: float, rng: np.random.Generator) -> np.ndarray:
    """Shift hue by up to ±``degrees`` per colour, keeping lightness and chroma."""
    lch = oklab_to_oklch(srgb_to_oklab(np.asarray(rgb, dtype=np.float64)))
    lch[..., 2] = (lch[..., 2] + rng.uniform(-degrees, degrees, lch.shape[:-1])) % 360
    return oklab_to_srgb(gamut_map(oklch_to_oklab(lch)))
