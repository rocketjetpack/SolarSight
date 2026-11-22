"""Sketch round 2 for Cut-outs (cache, 1024): interior tone, ink, ordering.

Run (repo root): .venv/bin/python art/years/sketch_cutouts.py
"""
import cv2
import numpy as np

from solarsight.art import color, review, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio

archive = SolarArchive()
PAPER = np.array([0.955, 0.935, 0.895], np.float32)


def cutouts(lim):
    items = []
    for sid in archive.sample_ids(feature="coronal_hole", wavelength=193):
        polys = archive.labels(sid).get("coronal_hole", [])
        frame = archive.frame(sid, 193)
        v = tone.percentile_clip(frame.data, limits=lim).image
        for p in polys:
            px = frame.to_pixels(p)
            x0, y0 = np.maximum(np.floor(px.min(0)).astype(int) - 1, 0)
            x1, y1 = np.minimum(np.ceil(px.max(0)).astype(int) + 1, 1023)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            m = np.zeros((y1 - y0, x1 - x0), np.float32)
            cv2.fillPoly(m, [np.round((px - [x0, y0]) * 16).astype(np.int32)], 1.0,
                         lineType=cv2.LINE_AA, shift=4)
            items.append({"area": float(m.sum()), "v": v[y0:y1, x0:x1], "m": m, "sid": sid})
    return items


def shelf(items, width, ink, gap=8):
    rows, row, x, rh = [], [], gap, 0
    for it in items:
        h, w = it["m"].shape
        if x + w > width - gap and row:
            rows.append((row, rh)); row, x, rh = [], gap, 0
        row.append((x, it)); x += w + gap; rh = max(rh, h)
    rows.append((row, rh))
    H = sum(h + gap for _, h in rows) + gap
    canvas = np.empty((H, width, 3), np.float32); canvas[:] = PAPER
    y = gap
    inkc = color.hex_to_rgb(ink).astype(np.float32)
    for row, h in rows:
        for x, it in row:
            m, v = it["m"], it["v"]
            hh, ww = m.shape
            reg = canvas[y + (h - hh) // 2:y + (h - hh) // 2 + hh, x:x + ww]
            # ink density: dark where the hole is darkest; v=1 (rim) leaves a light wash
            dens = (1 - v) * 0.92 + 0.08
            a = (m * dens)[..., None]
            reg[:] = reg * (1 - a) + inkc * a
        y += h + gap
    return canvas


with Studio("years").run("sketch-cutouts", seed=0) as run:
    imgs, labels = [], []
    for lim in ((-1.3, -0.2), (-1.5, 0.0)):
        items = cutouts(lim)
        for order in ("size", "date"):
            its = sorted(items, key=lambda it: -it["area"]) if order == "size" else \
                sorted(items, key=lambda it: it["sid"])
            for ink in ("#1a1410", "#14223a"):
                sheet = shelf(its, 2400, ink)
                imgs.append(sheet); labels.append(f"lim {lim} | {order} | ink {ink}")
    run.data("coronal-hole polygons", n=len(items))
    previews = [cv2.resize(x, (700, int(700 * x.shape[0] / x.shape[1])), interpolation=cv2.INTER_AREA) for x in imgs]
    # top part only, to compare at a glance
    previews = [p[:1000] for p in previews]
    review.contact_sheet(previews, labels, columns=4).save(run.path("cutouts.png"))
    run.save_png("full_size_date_brown.png", shelf(sorted(cutouts((-1.3, -0.2)), key=lambda it: -it["area"]), 2400, "#1a1410"))
