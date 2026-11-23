"""How a film frame looks: tone, outlines, key, date stamp, triptych seams.

Colour: AIA's false colour per channel (sunpy sdoaia<wl>; a convention, EUV has none), one
tone curve per channel for a whole film. Outlines: a WIDTH px anti-aliased stroke over a darker
HALO, from the signed distance to the model's outline (outlines.py); cyan coronal holes, violet
active regions (pink was lost in 171's orange), mint filaments; faded out near the limb, where
a feature's outline would otherwise close along the limb (LIMB_FADE).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import outlines as ol
import pandas as pd
from derotate import Disk

from solarsight.art import color

FEATURES = ("coronal_hole", "active_region", "filament")
VERSIONS = {  # name: (wavelength, outlines drawn)
    "all-171": (171, FEATURES),
    "ch-193": (193, ("coronal_hole",)),  # SCSS-Net coronal-hole labels were drawn on 193 A
    "ar-171": (171, ("active_region",)),  # SCSS-Net active-region labels were drawn on 171 A
    # MAGFiLO labels were drawn on GONG H-alpha; 304 A is the AIA channel where those
    # filaments show as dark channels (broader and softer than in H-alpha)
    "fil-304": (304, ("filament",)),
}
TRIPTYCH = ("ar-171", "ch-193", "fil-304")
PALETTES = {
    "cool": {"coronal_hole": "#6fd0f2", "active_region": "#a77bff", "filament": "#9cf29c"},
    "pale": {"coronal_hole": "#bfe6ff", "active_region": "#fff1dc", "filament": "#8fe0bd"},
}
NAMES = {"coronal_hole": "coronal holes", "active_region": "active regions",
         "filament": "filaments"}
PALETTE, WIDTH, HALO, HALO_DARK = "cool", 1.6, 4.0, 0.7
# outlines fade out between these disk radii: was 0.985-0.998, which left a thick hook where an
# active region's outline closed along the limb
LIMB_FADE = (0.96, 0.99)
KEY_TEXT, KEY_DIM = "#e6e0d2", "#9c968a"
STAMP_SIZE, STAMP_TOP = 34, 18  # date/time at the top centre: px size (Fira Sans Medium), px
SEAM = 48  # triptych seams fade to black over this many px either side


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
    289, 2945). ``scale``: panel px per 1024 px."""
    from scipy.ndimage import gaussian_filter

    intensity = 10.0 ** log_intensity.astype(np.float64)
    acc = np.zeros_like(intensity)
    for sigma in DETAIL_SIGMAS:
        mu = gaussian_filter(intensity, sigma * scale)
        sd = np.sqrt(np.maximum(gaussian_filter((intensity - mu) ** 2, sigma * scale), 1e-12))
        acc += np.arctan(DETAIL_K * (intensity - mu) / sd)
    return (acc / len(DETAIL_SIGMAS) / (np.pi / 2)).astype(np.float32)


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
            palette: str = PALETTE, scale: float = 1.0) -> np.ndarray:
    """Outlines on a panel; ``scale`` multiplies line width and halo (panel px / 1024)."""
    grid = disk.coords()
    limb = 1 - ol.smoothstep(*LIMB_FADE, np.hypot(*grid))
    strokes = []
    for feature in features:
        d, fade = ol.distance(predictions, feature, t, disk, grid)
        strokes.append((d, fade * limb, rgb(PALETTES[palette][feature])))
    return draw_strokes(img.astype(np.float32), strokes, WIDTH * scale, HALO * scale)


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


def key(wl: int, features, size: int = 1024, palette: str = PALETTE):
    """The key, bottom left: channel, one line sample per feature (drawn exactly as on the
    disk), and what the outlines are. Returns a function applying it to a frame (precomputed:
    one multiply and one add per frame)."""
    from PIL import Image, ImageDraw, ImageFont

    path = font_path()
    big, small = ImageFont.truetype(path, 17), ImageFont.truetype(path, 14)
    row, x0, margin = 25, 30, 30
    y = size - margin - (30 + row * len(features) + 24)
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.text((x0, y), f"SDO/AIA {wl} Å", font=big, fill=KEY_TEXT)
    centres = []
    for i, feature in enumerate(features):
        yy = y + 32 + i * row
        draw.text((x0 + 38, yy), NAMES[feature], font=big, fill=KEY_TEXT)
        centres.append((feature, yy + 10))
    draw.text((x0, y + 32 + row * len(features) + 6), "outlines: model predictions",
              font=small, fill=KEY_DIM)
    text = np.asarray(layer, np.float32) / 255
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float32)
    strokes = []
    for feature, yc in centres:  # a 26 px horizontal segment, as a signed distance
        dx = np.maximum(np.maximum(x0 - cols, cols - (x0 + 26)), 0)
        strokes.append((np.hypot(dx, rows - yc), np.ones((size, size), np.float32),
                        rgb(PALETTES[palette][feature])))
    # the key is linear in the frame: out = frame * mult + add
    zero, one = np.zeros((size, size, 3), np.float32), np.ones((size, size, 3), np.float32)
    add = draw_strokes(zero, strokes)
    mult = draw_strokes(one, strokes) - add
    a = text[..., 3:4]
    mult, add = mult * (1 - a), add * (1 - a) + text[..., :3] * a

    def apply(frame: np.ndarray) -> np.ndarray:
        return frame * mult + add

    return apply


@lru_cache(maxsize=4)
def _stamp_font(size: int = STAMP_SIZE):
    from PIL import ImageFont

    font = ImageFont.truetype(font_path("medium"), size)
    return font, max(font.getlength(d) for d in "0123456789")


def stamp(frame: np.ndarray, t: pd.Timestamp, size: int = STAMP_SIZE,
          top: int = STAMP_TOP) -> np.ndarray:
    """The film time, centred at the top: the date bright, the time (UT, to the minute) in the
    key's dimmer grey, since at film speed its digits change every frame. Digits sit in cells
    of equal width, so the centred text does not shift as they change; a soft dark shadow
    keeps it legible over the corona."""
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
    out = frame.copy()
    top = out[:height] * (1 - 0.75 * np.clip(2.5 * shadow, 0, 1))
    for a, c in zip(alphas, (KEY_TEXT, KEY_DIM)):
        top = top * (1 - a) + rgb(c) * a
    out[:height] = top
    return out


@lru_cache(maxsize=2)
def seams(size: int = 1024, panels: int = 3) -> np.ndarray:
    """Per-column multiplier fading the triptych seams to black (cosine over SEAM px)."""
    x = np.arange(panels * size) + 0.5
    dist = np.min([np.abs(x - s) for s in range(size, panels * size, size)], axis=0)
    return np.where(dist < SEAM, 0.5 - 0.5 * np.cos(np.pi * dist / SEAM), 1.0).astype(np.float32)


# --- 16:9 layout for the long film (the 3:1 strip was awkward to display) -------------------
# 3840 x 2160: three 1280 px panels (the 1024 px data upsampled 1.25x, outlines and text drawn
# at the final size), centred vertically; the date in the band above, the captions below.
CANVAS_H, CANVAS_W, PANEL = 2160, 3840, 1280
PANEL_TOP = (CANVAS_H - PANEL) // 2
EDGE = 60  # px: each panel fades to black at its edges (193 A's corona reaches them)
DATE_SIZE, DATE_TOP = 64, 250
NAME_SIZE, WL_SIZE, FOOT_SIZE = 46, 34, 30


@lru_cache(maxsize=2)
def edge_fade(size: int = PANEL, px: int = EDGE) -> np.ndarray:
    """(size, size) multiplier: cosine fade to black over ``px`` at all four edges."""
    x = np.arange(size) + 0.5
    d = np.minimum(x, size - x)
    f = np.where(d < px, 0.5 - 0.5 * np.cos(np.pi * d / px), 1.0)
    return np.outer(f, f).astype(np.float32)


def captions(panels, palette: str = PALETTE, footer: str = "outlines: model predictions"):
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
        cx = (i + 0.5) * PANEL
        name = ", ".join(NAMES[f] for f in features)
        w = swatch + gap + name_font.getlength(name)
        x0, y = cx - w / 2, 70
        draw.text((x0 + swatch + gap, y), name, font=name_font, fill=KEY_TEXT)
        yc = y + NAME_SIZE * 0.62
        dx = np.maximum(np.maximum(x0 - cols, cols - (x0 + swatch)), 0)
        strokes.append((np.hypot(dx, rows - yc), np.ones_like(rows),
                        rgb(PALETTES[palette][features[0]])))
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


# --- the two-year timeline (top band) ------------------------------------------------------
# One chart, one scale (% of the visible disk), the panels' outline colours: each day's share
# of the visible disk the model marks (faint line) and its one-rotation running mean (bold
# line). Was three strips each on its own scale: filaments (1-3% of the disk) looked as large
# as active regions and coronal holes (feedback). Past bright, future dim; a playhead and a
# dot on each mean line. Light gridlines at 5, 10, 15%; years marked.
TL_X0, TL_X1, TL_TOP, TL_H = 200, CANVAS_W - 200, 168, 218
TL_MAX = 18.0  # % of the disk at the top (99.5% of 2024-25 days are below 16.5%)
TL_GRID = (5, 10, 15)
TL_ORDER = ("active_region", "coronal_hole", "filament")
TL_DIM = 0.32
TIMELINE_DATE_TOP = 34
TL_TITLE = "share of the visible disk each model marks: daily (faint) and 27-day mean"
TL_TITLE_SIZE = 30


def timeline(areas: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, palette: str = PALETTE):
    """Precompute the timeline over canvas rows 0..PANEL_TOP: (bright RGB, dim RGB, x_of(t),
    mean curves). ``areas``: time + one column per feature (fraction of the visible disk)."""
    from PIL import Image, ImageDraw, ImageFont

    ss = 2  # supersample for anti-aliasing; drawn opaque on black (the band is black)
    band = PANEL_TOP
    days = pd.date_range(t0.normalize(), t1.normalize(), freq="D")
    a = areas.assign(day=pd.to_datetime(areas["time"], utc=True).dt.normalize()) \
        .groupby("day")[list(TL_ORDER)].mean().reindex(days).interpolate(limit_direction="both")
    a = 100 * a
    mean = a.rolling(27, center=True, min_periods=7).mean()

    def x_of(t):
        return TL_X0 + (t - t0) / (t1 - t0) * (TL_X1 - TL_X0)

    def y_of(v):
        return TL_TOP + TL_H - np.clip(np.asarray(v, float), 0, TL_MAX) / TL_MAX * TL_H

    xs = TL_X0 + ((days - t0) / (t1 - t0)).to_numpy() * (TL_X1 - TL_X0)
    layer = Image.new("RGB", (CANVAS_W * ss, band * ss), (0, 0, 0))
    draw = ImageDraw.Draw(layer)
    dim = tuple(int(255 * c) for c in rgb(KEY_DIM))
    grid = tuple(int(0.28 * v) for v in dim)
    small = ImageFont.truetype(font_path(), 26 * ss)
    bottom = TL_TOP + TL_H
    for g in (0, *TL_GRID):
        y = float(y_of(g))
        draw.line([(TL_X0 * ss, y * ss), (TL_X1 * ss, y * ss)],
                  fill=grid if g else tuple(int(0.5 * v) for v in dim), width=ss)
        label = f"{g}%"
        draw.text(((TL_X0 - 14) * ss - small.getlength(label), (y - 15) * ss), label,
                  font=small, fill=dim)
    curves = {}
    for feature in TL_ORDER:  # faint daily lines under all the bold means
        c = rgb(PALETTES[palette][feature])
        draw.line([(x * ss, y * ss) for x, y in zip(xs, y_of(a[feature]))],
                  fill=tuple(int(255 * 0.38 * v) for v in c), width=2 * ss, joint="curve")
    for feature in TL_ORDER:
        c = rgb(PALETTES[palette][feature])
        ym = y_of(mean[feature])
        curves[feature] = (xs, ym)
        draw.line([(x * ss, y * ss) for x, y in zip(xs, ym)],
                  fill=tuple(int(255 * v) for v in c), width=4 * ss, joint="curve")
    font = ImageFont.truetype(font_path(), 32 * ss)
    for year in range(t0.year, t1.year + 1):
        ty = pd.Timestamp(f"{year}-01-01", tz="UTC")
        if not t0 <= ty <= t1:
            continue
        x = x_of(ty)
        draw.line([(x * ss, (TL_TOP - 8) * ss), (x * ss, (bottom + 6) * ss)], fill=grid,
                  width=ss)
        label = str(year)
        w = font.getlength(label)
        draw.text((x * ss - (w / 2 if TL_X0 < x < TL_X1 else (0 if x <= TL_X0 else w)),
                   (bottom + 10) * ss), label, font=font, fill=dim)
    title = ImageFont.truetype(font_path(), TL_TITLE_SIZE * ss)
    draw.text((TL_X0 * ss, (TL_TOP - TL_TITLE_SIZE - 18) * ss), TL_TITLE, font=title, fill=dim)
    bright = np.asarray(layer.resize((CANVAS_W, band), Image.LANCZOS), np.float32) / 255
    return bright, bright * TL_DIM, x_of, curves


def draw_timeline(canvas: np.ndarray, t: pd.Timestamp, tl) -> np.ndarray:
    bright, faint, x_of, curves = tl
    band = bright.shape[0]
    xp = float(x_of(t))
    cols = np.arange(CANVAS_W, dtype=np.float32)[None, :, None]
    rows = np.arange(band, dtype=np.float32)[:, None]
    bottom = TL_TOP + TL_H
    # the label above, the % labels left and the year labels below stay bright; only the
    # plot dims ahead of the playhead
    inside = (rows[..., None] >= TL_TOP - 10) & (rows[..., None] <= bottom + 6) & \
             (cols >= TL_X0 - 2)
    out = canvas.copy()
    out[:band] = np.maximum(out[:band], np.where(inside & (cols >= xp), faint, bright))
    head = np.clip(1.6 - np.abs(cols[..., 0] - xp), 0, 1) * ((rows > TL_TOP - 14) &
                                                              (rows < bottom + 6))
    out[:band] = out[:band] * (1 - head[..., None]) + rgb(KEY_TEXT) * head[..., None]
    for feature, (xs, ym) in curves.items():  # the current mean, a dot on each line
        y = float(np.interp(xp, xs, np.nan_to_num(ym, nan=np.nanmean(ym))))
        dot = np.clip(7.5 - np.hypot(cols[..., 0] - xp, rows - y), 0, 1)
        c = rgb(PALETTES[PALETTE][feature])
        out[:band] = out[:band] * (1 - dot[..., None]) + c * dot[..., None]
    return out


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
                  t_end: pd.Timestamp, title: np.ndarray) -> np.ndarray:
    """The band at time t: the tape window whose left edge is t (sub-pixel), the labels under
    it, the title above."""
    q0 = (t_end - t).total_seconds() / 86400 * UNROLL_PX_DAY
    i, f = int(np.floor(q0)), np.float32(q0 - np.floor(q0))

    def window(a):
        w = a[:, i:i + UNROLL_W + 1].astype(np.float32)
        if w.shape[1] < UNROLL_W + 1:
            w = np.pad(w, [(0, 0), (0, UNROLL_W + 1 - w.shape[1])] + [(0, 0)] * (a.ndim - 2))
        return (1 - f) * w[:, :-1] + f * w[:, 1:]

    out = canvas.copy()
    out[:PANEL_TOP] = np.maximum(out[:PANEL_TOP], title)
    out[UNROLL_TOP:UNROLL_TOP + UNROLL_H, TL_X0:TL_X1] = window(tape)
    lab = window(labels)[..., None] * rgb(KEY_DIM)
    y = UNROLL_TOP + UNROLL_H
    out[y:y + lab.shape[0], TL_X0:TL_X1] = np.maximum(out[y:y + lab.shape[0], TL_X0:TL_X1], lab)
    return out
