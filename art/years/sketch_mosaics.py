"""Sketch two mosaics (cache, 1024 px):

1. Specimens: every labelled feature cut from its own day's image, at true relative scale,
   shelf-packed largest first (coronal holes from 193, active regions from 171).
2. Rotation calendar: one small disk per day; one row per Carrington rotation, columns by
   central-meridian Carrington longitude, so the same solar face recurs down a column.

Run (repo root): .venv/bin/python art/years/sketch_mosaics.py
"""

import cv2
import numpy as np
import pandas as pd

from solarsight.art import color, review, tone
from solarsight.art.sources import SolarArchive, disk_to_canonical, apply_affine
from solarsight.art.studio import Studio

archive = SolarArchive()
INK = color.ramp(["#07060a", (0.45, 0.03, 65), "#f4ecdd"], 1024)
PAPER = np.array([0.95, 0.925, 0.88], np.float32)
LIM = {193: (-0.7, 1.1), 171: (-0.6, 1.1)}


def specimens(feature, wl, max_n=None):
    items = []
    for sid in archive.sample_ids(feature=feature, wavelength=wl):
        polys = archive.labels(sid).get(feature, [])
        if not polys:
            continue
        frame = archive.frame(sid, wl)
        rgb = color.apply_ramp(tone.percentile_clip(frame.data, limits=LIM[wl]).image, INK)
        for p in polys:
            px = frame.to_pixels(p)
            x0, y0 = np.floor(px.min(0)).astype(int) - 2
            x1, y1 = np.ceil(px.max(0)).astype(int) + 2
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, 1023), min(y1, 1023)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(mask, [np.round((px - [x0, y0]) * 16).astype(np.int32)], 1,
                         lineType=cv2.LINE_AA, shift=4)
            items.append((float(mask.sum()), rgb[y0:y1, x0:x1], mask.astype(bool)))
    items.sort(key=lambda it: -it[0])
    return items[:max_n] if max_n else items


def shelf_pack(items, width, gap=6, bg=PAPER):
    rows, row, x, row_h = [], [], gap, 0
    for _, img, m in items:
        h, w = m.shape
        if x + w > width - gap and row:
            rows.append((row, row_h)); row, x, row_h = [], gap, 0
        row.append((x, img, m)); x += w + gap; row_h = max(row_h, h)
    if row:
        rows.append((row, row_h))
    H = sum(h + gap for _, h in rows) + gap
    canvas = np.empty((H, width, 3), np.float32); canvas[:] = bg
    y = gap
    for row, h in rows:
        for x, img, m in row:
            hh, ww = m.shape
            region = canvas[y + h - hh:y + h, x:x + ww]  # bottom-aligned on the shelf
            region[m] = img[m]
        y += h + gap
    return canvas


def calendar(wl=193, tile=48):
    from sunpy.coordinates.sun import L0, carrington_rotation_number

    ids = archive.sample_ids(wavelength=wl)
    rows = {}
    for sid in ids:
        t = pd.Timestamp(archive.row(sid)["time"]).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")
        cr = int(carrington_rotation_number(t))
        col = int((360 - float(L0(t).deg)) // (360 / 27)) % 27
        rows.setdefault(cr, {})[col] = sid
    crs = sorted(rows)
    canvas = np.zeros((len(crs) * tile, 27 * tile, 3), np.float32)
    canvas[:] = np.array([0.03, 0.027, 0.04])
    for r, cr in enumerate(crs):
        for col, sid in rows[cr].items():
            f = archive.frame(sid, wl, size=1024)
            small = cv2.resize(tone.percentile_clip(f.data, limits=LIM[wl]).image, (tile, tile),
                               interpolation=cv2.INTER_AREA)
            canvas[r * tile:(r + 1) * tile, col * tile:(col + 1) * tile] = color.apply_ramp(small, INK)
    return canvas, len(crs)


with Studio("years").run("sketch-mosaics", seed=0) as run:
    ch = specimens("coronal_hole", 193)
    ar = specimens("active_region", 171)
    run.data("all labelled polygons", coronal_holes=len(ch), active_regions=len(ar))
    sheet_ch = shelf_pack(ch, 3000)
    sheet_ar = shelf_pack(ar, 3000, bg=np.array([0.03, 0.027, 0.04], np.float32))
    run.save_png("specimens_ch.png", sheet_ch, dpi=150)
    run.save_png("specimens_ar.png", sheet_ar, dpi=150)
    cal, n = calendar()
    run.save_png("calendar_193.png", cal, dpi=150)
    previews = [cv2.resize(x, (1000, int(1000 * x.shape[0] / x.shape[1])), interpolation=cv2.INTER_AREA)
                for x in (sheet_ch, sheet_ar, cal)]
    review.contact_sheet(previews, [f"CH specimens ({len(ch)})", f"AR specimens ({len(ar)})",
                                    f"193 calendar ({n} rotations)"], columns=3).save(run.path("overview.png"))
    print(len(ch), len(ar), sheet_ch.shape, sheet_ar.shape, cal.shape)
