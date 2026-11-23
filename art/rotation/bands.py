"""Alternatives for the long film's top band (mock-ups; see mock_frame.py --band=...).

butterfly: where the models mark features, by latitude and day, over the whole mission
  (2010-2026), the film's span bracketed and a playhead: Maunder's butterfly diagram drawn by
  the models. From art/cycles/profiles.py (per day and 0.5 deg latitude bin, the share of the
  bin's visible area within 70 deg of the central meridian, area-weighted, each model on its own
  grid). Days missing for a bin (pole hidden by the tilt) are filled along time, then a 27-day
  running mean; one shared linear brightness scale for all three (full at SATURATE).
unrolled: the surface as it crossed the centre of the disk, the last ~120 days at true
  proportions (sine-latitude, equal area), newest at the left as in Carrington synoptic maps.
  Mock: from the daily sweep (171 A, intensity) and the models' daily predictions at those
  exact times; each column samples the frame nearest its time, shifted by differential
  rotation for the difference.
"""

from __future__ import annotations

import json

import cv2
import look
import numpy as np
import pandas as pd
from derotate import b0_deg, rotation_deg, to_disk
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, map_coordinates

from solarsight.preprocessing.geometry import canonical_center, canonical_radius

X0, X1 = look.TL_X0, look.TL_X1
TITLE_Y, CHART_TOP, CHART_H = 108, 166, 222
SATURATE = 0.35  # butterfly: share of a latitude's visible area at full brightness


def _text_layer(height: int = look.PANEL_TOP):
    layer = Image.new("RGB", (look.CANVAS_W, height), (0, 0, 0))
    return layer, ImageDraw.Draw(layer), ImageFont.truetype(look.font_path(), 30), \
        ImageFont.truetype(look.font_path(), 26)


def _dim() -> tuple[int, int, int]:
    return tuple(int(255 * c) for c in look.rgb(look.KEY_DIM))


def _paste(canvas: np.ndarray, layer: Image.Image) -> np.ndarray:
    out = canvas.copy()
    band = np.asarray(layer, np.float32) / 255
    out[:band.shape[0]] = np.maximum(out[:band.shape[0]], band)
    return out


def butterfly(canvas, t, span, tones, profiles="outputs/art/cycles/"
              "profiles_filament_1024_ensemble_0.5deg.npz", lat_max=85.0):
    z = np.load(profiles, allow_pickle=True)
    times = pd.to_datetime(z["times"], utc=True).normalize()
    edges = z["edges"]
    lat = 0.5 * (edges[:-1] + edges[1:])
    keep = np.abs(lat) <= lat_max
    t0, t1 = times.min(), times.max()
    days = pd.date_range(t0, t1, freq="D")
    rgb = np.zeros((CHART_H, X1 - X0, 3), np.float32)
    for feature in look.TL_ORDER:
        df = pd.DataFrame(z[feature][:, keep], index=times)
        df = df[~df.index.duplicated()].reindex(days)
        df = df.interpolate(limit=60, limit_direction="both")  # hidden poles, missing days
        share = df.rolling(27, center=True, min_periods=5).mean().fillna(0).to_numpy()
        img = cv2.resize(share.T[::-1].astype(np.float32), (X1 - X0, CHART_H),
                         interpolation=cv2.INTER_AREA)  # north up
        # linear, one shared scale, full brightness at SATURATE of a latitude's area (the
        # square root first tried lifted the models' scattered small marks into a haze)
        rgb += np.clip(img / SATURATE, 0, 1)[..., None] * look.rgb(look.PALETTES[look.PALETTE]
                                                                   [feature])
    rgb = np.clip(rgb, 0, 1)

    def x_of(ts):
        return X0 + (ts - t0) / (t1 - t0) * (X1 - X0)

    xs = np.arange(X0, X1)
    inside = (xs >= x_of(span[0])) & (xs < x_of(span[1]))
    rgb *= np.where(inside, 1.0, 0.5)[None, :, None]  # outside the film's span: dimmer
    layer, draw, title, small = _text_layer()
    dim = _dim()
    draw.text((X0, TITLE_Y), "where the models mark features, by latitude (north up), "
              "2010–2026: brightness = share of each latitude's visible area (full at 35%), "
              "27-day mean", font=title, fill=dim)
    a, b = x_of(span[0]), x_of(span[1])  # the film's span, bracketed
    y = CHART_TOP - 10
    draw.line([(a, y), (b, y)], fill=dim, width=2)
    draw.line([(a, y), (a, y + 7)], fill=dim, width=2)
    draw.line([(b, y), (b, y + 7)], fill=dim, width=2)
    for year in range(2012, 2027, 2):
        x = x_of(pd.Timestamp(f"{year}-01-01", tz="UTC"))
        label = str(year)
        draw.text((x - small.getlength(label) / 2, CHART_TOP + CHART_H + 8), label,
                  font=small, fill=dim)
    for la, label in ((60, "60°N"), (0, "0°"), (-60, "60°S")):
        yy = CHART_TOP + (lat_max - la) / (2 * lat_max) * CHART_H
        draw.text((X0 - 14 - small.getlength(label), yy - 14), label, font=small, fill=dim)
    out = _paste(canvas, layer)
    out[CHART_TOP:CHART_TOP + CHART_H, X0:X1] = np.maximum(
        out[CHART_TOP:CHART_TOP + CHART_H, X0:X1], rgb)
    xp = x_of(t)  # playhead
    cols = np.arange(look.CANVAS_W, dtype=np.float32)
    head = np.clip(1.6 - np.abs(cols - xp), 0, 1)[None, :, None]
    rows = slice(CHART_TOP - 16, CHART_TOP + CHART_H + 4)
    out[rows] = out[rows] * (1 - head) + look.rgb(look.KEY_TEXT) * head
    return out


def _sources(cache="data/processed/daily_v1"):
    stores = {}
    for name in ("unet_7ch_scratch", "filament_1024_ensemble"):
        meta = json.loads(open(f"{cache}/predictions_{name}.json").read())
        stores[name] = (meta, np.load(f"{cache}/predictions_{name}.npy", mmap_mode="r"),
                        {sid: i for i, sid in enumerate(meta["sample_ids"])})
    return stores


MASKS = {"coronal_hole": ("unet_7ch_scratch", 0), "active_region": ("unet_7ch_scratch", 1),
         "filament": ("filament_1024_ensemble", 0)}


GREY = "#d9d5cc"  # neutral, faintly warm: the unrolled strip's image in the grey styles
GREY_LEVEL = 0.62  # its brightest value, so the outlines carry the colour


def unrolled(canvas, t, span, tones, style="aia171", lat_max=75.0,
             cache="data/processed/daily_v1"):
    """style: aia171 (AIA's 171 colour), grey171, grey193 (the channel in neutral grey), or
    marks (no image: the models' regions filled faintly on black, outlined)."""
    from solarsight.art.sources import SolarArchive

    wl = 193 if style == "grey193" else 171
    height, width = CHART_H, X1 - X0
    radius = height / (2 * np.sin(np.deg2rad(lat_max)))  # px: sine-latitude, equal area
    px_day = 2 * np.pi * radius / 27.2753  # one synodic rotation = 360 deg of longitude
    archive = SolarArchive(cache)
    samples = archive.samples
    samples = samples[samples[f"available_{wl}"].astype(bool)].reset_index(drop=True)
    stimes = pd.to_datetime(samples["time"], utc=True)
    ages = (np.arange(width) + 0.5) / px_day  # days before t; newest at the left
    col_times = t - pd.to_timedelta(ages, unit="D")
    nearest = np.abs(stimes.to_numpy()[None, :] - col_times.to_numpy()[:, None]).argmin(axis=1)
    s = (1 - 2 * (np.arange(height) + 0.5) / height) * np.sin(np.deg2rad(lat_max))
    lat = np.rad2deg(np.arcsin(s))  # north up
    image = np.zeros((height, width), np.float32)
    masks = {f: np.zeros((height, width), bool) for f in MASKS}
    stores = _sources(cache)
    for i in np.unique(nearest):
        cols = np.flatnonzero(nearest == i)
        sid, ts = samples["sample_id"].iloc[i], stimes.iloc[i]
        delta = ((col_times[cols] - ts).total_seconds() / 86400).to_numpy()
        la = np.repeat(lat[:, None], len(cols), axis=1)
        lo = -rotation_deg(la, 1.0) * delta[None, :]  # east of the meridian before it crossed
        x, y, _ = to_disk(la, lo, b0_deg(ts))
        frame = archive.frame(sid, wl, size=1024, unit="intensity").data
        c0, r0 = canonical_center(1024), canonical_radius(1024)
        image[:, cols] = map_coordinates(frame, [c0 - y * r0, c0 + x * r0], order=1)
        for feature, (name, ch) in MASKS.items():
            meta, probs, pos = stores[name]
            if sid not in pos:
                continue
            size = meta["image_size"]
            c, r = canonical_center(size), canonical_radius(size)
            p = map_coordinates(np.asarray(probs[pos[sid], ch], np.float32) / 255,
                                [c - y * r, c + x * r], order=1)
            masks[feature][:, cols] = p >= meta["thresholds"][feature]
    if style.startswith("aia"):
        strip = look.tone(image, wl, tones[wl])
    elif style.startswith("grey"):
        lo, hi, g = tones[wl]
        x = np.clip((image - lo) / (hi - lo), 0, 1) ** g
        strip = (GREY_LEVEL * x)[..., None] * look.rgb(GREY)
    else:  # marks: each model's regions filled faintly
        strip = np.zeros((height, width, 3), np.float32)
        for feature in look.TL_ORDER:
            strip += 0.28 * masks[feature][..., None] * look.rgb(
                look.PALETTES[look.PALETTE][feature])
    strokes = []
    for feature in look.TL_ORDER:
        m = masks[feature]
        d = distance_transform_edt(~m) - distance_transform_edt(m)
        strokes.append((d.astype(np.float32), np.ones_like(d, np.float32),
                        look.rgb(look.PALETTES[look.PALETTE][feature])))
    strip = look.draw_strokes(strip, strokes, 2.4, 6.0)
    layer, draw, title, small = _text_layer()
    dim = _dim()
    what = "the models' regions" if style == "marks" else f"{wl} \u00c5 with the models' outlines"
    draw.text((X0, TITLE_Y), f"the Sun unrolled: the surface as it crossed the centre of the "
              f"disk, the last {width / px_day:.0f} days (newest at left), {what}", font=title,
              fill=dim)
    for month in pd.date_range((t - pd.Timedelta(days=width / px_day)).normalize(), t,
                               freq="MS"):
        x = X0 + (t - month).total_seconds() / 86400 * px_day
        draw.line([(x, CHART_TOP + height + 2), (x, CHART_TOP + height + 10)], fill=dim,
                  width=2)
        draw.text((x + 6, CHART_TOP + height + 8), f"{month:%b}", font=small, fill=dim)
    out = _paste(canvas, layer)
    out[CHART_TOP:CHART_TOP + height, X0:X1] = strip
    return out
