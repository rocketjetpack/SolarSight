"""How a film frame looks: tone, outlines, captions, date stamp, the unrolled band.

Colour: AIA's false colour per channel (sunpy sdoaia<wl>; a convention, EUV has none), one
tone curve per channel for a whole film. Outlines: a WIDTH px anti-aliased stroke over a darker
HALO, from the signed distance to the model's outline (outlines.py); cyan coronal holes, violet
active regions (pink was lost in 171's orange); faded out near the limb, where a feature's
outline would otherwise close along the limb (LIMB_FADE).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import outlines as ol
import pandas as pd
from derotate import Disk, view

from solarsight.art import color

FEATURES = ("coronal_hole", "active_region")
VERSIONS = {  # name: (wavelength, outlines drawn)
    "all-171": (171, FEATURES),
    "ch-193": (193, ("coronal_hole",)),  # SCSS-Net coronal-hole labels were drawn on 193 A
    "ar-171": (171, ("active_region",)),  # SCSS-Net active-region labels were drawn on 171 A
}
# the film's panels, left to right (a triptych with filaments on 304 A until 2026-12-06, when
# the filament model was removed: git history at 640dbc0)
PANELS = ("ar-171", "ch-193")
PALETTES = {  # "pale" (near-white) was tried in the pilot: holes and active regions blurred
    "cool": {"coronal_hole": "#6fd0f2", "active_region": "#a77bff"},
}
NAMES = {"coronal_hole": "coronal holes", "active_region": "active regions"}
PALETTE, WIDTH, HALO, HALO_DARK = "cool", 1.6, 4.0, 0.7
# outlines fade out between these disk radii: was 0.985-0.998, which left a thick hook where an
# active region's outline closed along the limb
LIMB_FADE = (0.96, 0.99)
KEY_TEXT, KEY_DIM = "#e6e0d2", "#9c968a"
SEAM = 48  # the 3:1 pilot triptych's seams faded over this many px (still in film.py's params)
GLOW = (0.15, 0.9)  # probability -> glow opacity (smoothstep): faint below, full above


def rgb(hexcolor: str) -> np.ndarray:
    return np.asarray(color.hex_to_rgb(hexcolor), np.float32)


@lru_cache(maxsize=8)
def ramp(wl: int) -> np.ndarray:
    return color.aia_ramp(wl, 4096)


SHOULDER_KNEE = 0.8  # above it, highlights roll off instead of clipping (flare cores kept)
DETAIL_SIGMAS = (2.5, 5.0, 10.0, 20.0, 40.0)  # px at 1024; the finest MGN scale (1.25) dropped:
# it mostly lifted noise into grain in the faint corona
DETAIL_K, DETAIL_LIMB = 0.7, (1.05, 1.2)  # arctan gain; fade the detail out off the limb


def shoulder(x: np.ndarray, knee: float = SHOULDER_KNEE) -> np.ndarray:
    """Linear below ``knee``; above it an exponential roll-off towards 1 (continuous slope), so
    values past the tone's top keep gradation instead of clipping flat."""
    over = knee + (1 - knee) * (1 - np.exp(-(x - knee) / (1 - knee)))
    return np.clip(np.where(x <= knee, x, over), 0, 1)


def detail(log_intensity: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Zero-mean multi-scale local contrast in [-1, 1]: the mean over scales of the arctan of
    each pixel's local z-score (the local term of MGN, Morgan & Druckmueller 2014, Sol. Phys.
    289, 2945; ``tone.mgn_local``). ``scale``: panel px per 1024 px."""
    from solarsight.art.tone import mgn_local

    intensity = np.power(np.float32(10), np.asarray(log_intensity, np.float32))
    local = mgn_local(intensity, tuple(s * scale for s in DETAIL_SIGMAS), DETAIL_K)
    return local / np.float32(np.pi / 2)


def tone(log_intensity: np.ndarray, wl: int, params: tuple[float, float, float],
         amount: float = 0.0, disk: Disk | None = None, scale: float = 1.0) -> np.ndarray:
    """log10 intensity -> sRGB through (lo, hi, gamma) with a highlight shoulder and the
    channel's AIA ramp. ``amount`` > 0 adds local detail, weighted so it vanishes in the dark,
    at white and off the limb (needs ``disk``): the background stays black, coronal holes
    stay dark."""
    lo, hi, g = params
    x = shoulder((log_intensity - lo) / (hi - lo)) ** g
    if amount > 0:
        w = np.sqrt(x) * (1 - x)
        if disk is not None:
            w = w * (1 - ol.smoothstep(*DETAIL_LIMB, np.hypot(*disk.coords())))
        x = np.clip(x + amount * detail(log_intensity, scale) * w, 0, 1)
    return color.apply_ramp(x, ramp(wl))


def draw_strokes(out: np.ndarray, strokes, width: float = WIDTH,
                 halo: float = HALO) -> np.ndarray:
    """strokes: (signed distance px, alpha 0..1, rgb). All halos first, so a line is never
    darkened by another's halo."""
    for d, a, _ in strokes:
        out = out * (1 - (HALO_DARK * ol.stroke(d, halo) * a)[..., None])
    for d, a, c in strokes:
        alpha = (ol.stroke(d, width) * a)[..., None]
        out = out * (1 - alpha) + c * alpha
    return out


def overlay(img: np.ndarray, t: pd.Timestamp, disk: Disk, features, predictions,
            scale: float = 1.0) -> np.ndarray:
    """Outlines on a panel; ``scale`` multiplies line width and halo (panel px / 1024). The
    panel's heliographic coordinates are computed once for all features."""
    v = view(disk.coords(), t)
    limb = (1 - ol.smoothstep(*LIMB_FADE, v.r)).astype(np.float32)
    strokes = []
    for feature in features:
        d, fade = ol.distance(predictions, feature, t, disk, v)
        strokes.append((d, fade * limb, rgb(PALETTES[PALETTE][feature])))
    return draw_strokes(np.asarray(img, np.float32), strokes, WIDTH * scale, HALO * scale)


def glow_alpha(prob: np.ndarray) -> np.ndarray:
    """A model's probability as the opacity of a glow, (..., 1): smoothstep over GLOW."""
    return ol.smoothstep(*GLOW, prob)[..., None]


def glow(prob: np.ndarray, feature: str) -> np.ndarray:
    """The glow in the feature's outline colour, (..., 3) float32."""
    return (glow_alpha(prob) * rgb(PALETTES[PALETTE][feature])).astype(np.float32)


def contour(prob: np.ndarray, threshold: float, width: float) -> np.ndarray:
    """A width px line where ``prob`` crosses ``threshold`` (alpha, float32), from the
    gradient-normalised distance to the threshold (approximate, fine for smooth maps)."""
    gy, gx = np.gradient(prob)
    d = (prob - threshold) / np.maximum(np.hypot(gx, gy), 1e-4)
    return ol.stroke(d, width).astype(np.float32)


def font_path(weight: str = "regular") -> str:
    """Fira Sans if installed (has the Angstrom sign), else matplotlib's bundled DejaVu Sans."""
    import matplotlib.font_manager as fm

    for family in ("Fira Sans", "DejaVu Sans"):
        try:
            return str(fm.findfont(fm.FontProperties(family=family, weight=weight),
                                   fallback_to_default=False))
        except ValueError:
            continue
    raise RuntimeError("no font with the Angstrom sign found")


@lru_cache(maxsize=4)
def _stamp_font(size: int):
    from PIL import ImageFont

    font = ImageFont.truetype(font_path("medium"), size)
    return font, max(font.getlength(d) for d in "0123456789")


def stamp(frame: np.ndarray, t: pd.Timestamp, size: int, top: int,
          inplace: bool = False) -> np.ndarray:
    """The film time, centred at the top: the date bright, the time (UT, to the minute) in the
    key's dimmer grey, since at film speed its digits change every frame. Digits sit in cells
    of equal width, so the centred text does not shift as they change; a soft dark shadow
    keeps it legible over the corona. ``size``: px (Fira Sans Medium); ``top``: px.
    ``inplace``: draw on ``frame`` itself (only the top rows change) instead of a copy."""
    from PIL import Image, ImageDraw, ImageFilter

    font, digit = _stamp_font(size)
    parts = [(f"{t:%Y-%m-%d}", 0), ("   ", 0), (f"{t:%H:%M} UT", 1)]
    chars = [(c, k) for text, k in parts for c in text]
    cells = [digit if c.isdigit() else font.getlength(c) for c, _ in chars]
    height, width = top + 2 * size, frame.shape[1]
    layers = [Image.new("L", (width, height), 0) for _ in range(2)]  # bright, dim
    draws = [ImageDraw.Draw(layer) for layer in layers]
    x = (width - sum(cells)) / 2
    for (c, k), cell in zip(chars, cells):
        draws[k].text((round(x + (cell - font.getlength(c)) / 2), top), c, font=font,
                      fill=255)
        x += cell
    alphas = [(np.asarray(layer, np.float32) / 255)[..., None] for layer in layers]
    both = Image.fromarray(np.rint(255 * np.maximum(*alphas)[..., 0]).astype(np.uint8))
    blur = max(5, size // 7)
    shadow = np.asarray(both.filter(ImageFilter.GaussianBlur(blur)), np.float32)[..., None] / 255
    out = frame if inplace else frame.copy()
    top = out[:height] * (1 - 0.75 * np.clip(2.5 * shadow, 0, 1))
    for a, c in zip(alphas, (KEY_TEXT, KEY_DIM)):
        top = top * (1 - a) + rgb(c) * a
    out[:height] = top
    return out


# --- 16:9 layout for the long film (the 3:1 strip was awkward to display) -------------------
# 3840 x 2160: the panels side by side at 1280 px (the 1024 px data upsampled 1.25x, outlines
# and text drawn at the final size), centred; the date in the band above, the captions below.
# The panel size is set by the height (the band above and the captions below need ~440 px
# each), so two panels leave 640 px of black either side.
CANVAS_H, CANVAS_W, PANEL = 2160, 3840, 1280
PANEL_TOP = (CANVAS_H - PANEL) // 2


def panel_left(i: int, n: int = len(PANELS)) -> int:
    """Left edge (px) of panel ``i`` of ``n`` side by side, the row centred on the canvas."""
    return (CANVAS_W - n * PANEL) // 2 + i * PANEL

EDGE = 60  # px: each panel fades to black at its edges (193 A's corona reaches them)
DATE_SIZE = 64
NAME_SIZE, WL_SIZE, FOOT_SIZE = 46, 34, 30


@lru_cache(maxsize=2)
def edge_fade(size: int = PANEL, px: int = EDGE) -> np.ndarray:
    """(size, size) multiplier: cosine fade to black over ``px`` at all four edges."""
    x = np.arange(size) + 0.5
    d = np.minimum(x, size - x)
    f = np.where(d < px, 0.5 - 0.5 * np.cos(np.pi * d / px), 1.0)
    return np.outer(f, f).astype(np.float32)


def captions(panels, footer: str = "outlines: model predictions"):
    """Bottom band of the 16:9 canvas: under each panel a line sample and the feature name,
    then the channel; one footer line. Returns (mult, add) for the band rows below the panels
    (frame_band * mult + add)."""
    from PIL import Image, ImageDraw, ImageFont

    regular = font_path()
    name_font, wl_font = ImageFont.truetype(regular, NAME_SIZE), ImageFont.truetype(regular,
                                                                                  WL_SIZE)
    foot_font = ImageFont.truetype(regular, FOOT_SIZE)
    top = PANEL_TOP + PANEL
    height = CANVAS_H - top
    layer = Image.new("RGBA", (CANVAS_W, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    rows, cols = np.mgrid[0:height, 0:CANVAS_W].astype(np.float32)
    strokes = []
    swatch, gap = 48, 18
    for i, (wl, features) in enumerate(panels):
        cx = panel_left(i, len(panels)) + PANEL / 2
        name = ", ".join(NAMES[f] for f in features)
        w = swatch + gap + name_font.getlength(name)
        x0, y = cx - w / 2, 70
        draw.text((x0 + swatch + gap, y), name, font=name_font, fill=KEY_TEXT)
        yc = y + NAME_SIZE * 0.62
        dx = np.maximum(np.maximum(x0 - cols, cols - (x0 + swatch)), 0)
        strokes.append((np.hypot(dx, rows - yc), np.ones_like(rows),
                        rgb(PALETTES[PALETTE][features[0]])))
        label = f"SDO/AIA {wl} \u00c5"
        draw.text((cx - wl_font.getlength(label) / 2, y + 66), label, font=wl_font, fill=KEY_DIM)
    foot = footer
    draw.text((CANVAS_W / 2 - foot_font.getlength(foot) / 2, height - 110), foot,
              font=foot_font, fill=KEY_DIM)
    text = np.asarray(layer, np.float32) / 255
    zero, one = np.zeros((height, CANVAS_W, 3), np.float32), np.ones((height, CANVAS_W, 3),
                                                                    np.float32)
    add = draw_strokes(zero, strokes, 3.0, 7.0)
    mult = draw_strokes(one, strokes, 3.0, 7.0) - add
    a = text[..., 3:4]
    return mult * (1 - a), add * (1 - a) + text[..., :3] * a


# --- the top band ------------------------------------------------------------------------
# Its horizontal extent and the features' order (both from the two-year timeline it replaced),
# and the date's top (px) above it.
TL_X0, TL_X1 = 200, CANVAS_W - 200
TL_ORDER = ("active_region", "coronal_hole")
TIMELINE_DATE_TOP = 34


# --- the unrolled Sun (top band of the long film) -------------------------------------------
# The surface as it crossed the centre of the disk, in 193 A (neutral grey: coronal holes dark,
# active regions bright; AIA's colour in the band was jarring next to the panels: feedback),
# with the models' outlines; sine-latitude (equal area) at true proportions, newest at the left
# as in Carrington synoptic maps, scrolling right with the disks' rotation. Built once as a
# "tape" (film.py) and read through a window each frame; it starts empty and fills.
UNROLL_WL, UNROLL_LAT = 193, 75.0
UNROLL_TOP, UNROLL_H, UNROLL_TITLE_Y = 166, 222, 108
UNROLL_GREY, UNROLL_GREY_LEVEL = "#d9d5cc", 0.62
UNROLL_RADIUS = UNROLL_H / (2 * np.sin(np.deg2rad(UNROLL_LAT)))  # px
UNROLL_PX_DAY = 2 * np.pi * UNROLL_RADIUS / 27.2753  # one synodic rotation = 360 deg
UNROLL_W = TL_X1 - TL_X0
UNROLL_DAYS = UNROLL_W / UNROLL_PX_DAY


def unroll_lat() -> np.ndarray:
    """Latitude (deg) of each strip row, north up, sine-latitude spacing."""
    s = (1 - 2 * (np.arange(UNROLL_H) + 0.5) / UNROLL_H) * np.sin(np.deg2rad(UNROLL_LAT))
    return np.rad2deg(np.arcsin(s))


def unroll_title() -> np.ndarray:
    """The band's static text layer (rows 0..PANEL_TOP), opaque on black."""
    from PIL import Image, ImageDraw, ImageFont

    layer = Image.new("RGB", (CANVAS_W, PANEL_TOP), (0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = ImageFont.truetype(font_path(), 30)
    text = (f"the Sun unrolled: the surface as it crossed the centre of the disk, up to the last "
            f"{UNROLL_DAYS:.0f} days (newest at left), {UNROLL_WL} Å with the models' outlines")
    draw.text((TL_X0, UNROLL_TITLE_Y), text, font=font,
              fill=tuple(int(255 * c) for c in rgb(KEY_DIM)))
    return np.asarray(layer, np.float32) / 255


def unroll_labels(t_end: pd.Timestamp, columns: int, t_first: pd.Timestamp,
                  height: int = 40) -> np.ndarray:
    """A label tape in the same orientation as the image tape (column q is t_end - q/px_day):
    a tick and the month's name at each month's start from t_first (the year in January)."""
    from PIL import Image, ImageDraw, ImageFont

    layer = Image.new("L", (columns, height), 0)
    draw = ImageDraw.Draw(layer)
    font = ImageFont.truetype(font_path(), 26)
    for m in pd.date_range(t_first.normalize(), t_end, freq="MS"):
        q = (t_end - m).total_seconds() / 86400 * UNROLL_PX_DAY
        draw.line([(q, 2), (q, 10)], fill=255, width=2)
        draw.text((q + 6, 6), f"{m:%b %Y}" if m.month == 1 else f"{m:%b}", font=font, fill=255)
    return np.asarray(layer, np.float32) / 255


def draw_unrolled(canvas: np.ndarray, t: pd.Timestamp, tape: np.ndarray, labels: np.ndarray,
                  t_end: pd.Timestamp, title: np.ndarray, inplace: bool = False) -> np.ndarray:
    """The band at time t: the tape window whose left edge is t (sub-pixel), the labels under
    it, the title above. ``inplace``: draw on ``canvas`` itself instead of a copy."""
    q0 = (t_end - t).total_seconds() / 86400 * UNROLL_PX_DAY
    i, f = int(np.floor(q0)), np.float32(q0 - np.floor(q0))

    def window(a):
        w = a[:, i:i + UNROLL_W + 1].astype(np.float32)
        if w.shape[1] < UNROLL_W + 1:
            w = np.pad(w, [(0, 0), (0, UNROLL_W + 1 - w.shape[1])] + [(0, 0)] * (a.ndim - 2))
        return (1 - f) * w[:, :-1] + f * w[:, 1:]

    out = canvas if inplace else canvas.copy()
    out[:PANEL_TOP] = np.maximum(out[:PANEL_TOP], title)
    out[UNROLL_TOP:UNROLL_TOP + UNROLL_H, TL_X0:TL_X1] = window(tape)
    lab = window(labels)[..., None] * rgb(KEY_DIM)
    y = UNROLL_TOP + UNROLL_H
    out[y:y + lab.shape[0], TL_X0:TL_X1] = np.maximum(out[y:y + lab.shape[0], TL_X0:TL_X1], lab)
    return out
