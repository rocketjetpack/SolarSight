"""Sketch: Maunder's butterfly diagram drawn with the features themselves.

Every labelled feature, cut from its own day's image with its interior texture, is placed at
its date (x) and its heliographic latitude (y), at true relative scale. Persistent features
repeat day after day and overlap into streaks. Coronal holes are ink on paper (multiply);
active regions are light (screen).

Run (repo root): .venv/bin/python art/years/sketch_butterfly.py
"""

import cv2
import numpy as np
import pandas as pd

from solarsight.art import color, review, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio

archive = SolarArchive()
# Interior tone ranges chosen from solarsight.md's table so structure inside features shows.
TONE = {"coronal_hole": (193, (-1.25, 0.1)), "active_region": (171, (-0.2, 1.4))}
T0 = pd.Timestamp("2012-01-01", tz="UTC")


def b0_deg(t):
    from sunpy.coordinates.sun import B0
    return float(B0(pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")).deg)


def latitude(xy, b0):
    x, y = xy
    r = np.hypot(x, y)
    if r >= 0.999:
        x, y = x / r * 0.999, y / r * 0.999
    z = np.sqrt(1 - x * x - y * y)
    yu = -y
    b = np.radians(b0)
    return float(np.degrees(np.arcsin(np.clip(yu * np.cos(b) + z * np.sin(b), -1, 1))))


def collect(feature):
    wl, lim = TONE[feature]
    out = []
    for sid in archive.sample_ids(feature=feature, wavelength=wl):
        polys = archive.labels(sid).get(feature, [])
        if not polys:
            continue
        t = pd.Timestamp(archive.row(sid)["time"])
        b0 = b0_deg(t)
        frame = archive.frame(sid, wl)
        val = tone.percentile_clip(frame.data, limits=lim).image
        for p in polys:
            px = frame.to_pixels(p)
            x0, y0 = np.maximum(np.floor(px.min(0)).astype(int) - 1, 0)
            x1, y1 = np.minimum(np.ceil(px.max(0)).astype(int) + 1, 1023)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            mask = np.zeros((y1 - y0, x1 - x0), np.float32)
            cv2.fillPoly(mask, [np.round((px - [x0, y0]) * 16).astype(np.int32)], 1.0,
                         lineType=cv2.LINE_AA, shift=4)
            out.append({"day": (t - T0).total_seconds() / 86400, "lat": latitude(p.mean(0), b0),
                        "img": val[y0:y1, x0:x1], "mask": mask, "sid": sid})
    return out


def render(items, px_per_day, scale, lat_px, ground, mode, alpha):
    days = 1460
    W = int(days * px_per_day) + 400
    H = int(180 * lat_px) + 400
    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = ground
    order = sorted(items, key=lambda it: -it["mask"].sum())  # big first, small on top
    for it in order:
        m = cv2.resize(it["mask"], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        v = cv2.resize(it["img"], (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
        cx = 200 + it["day"] * px_per_day
        cy = 200 + (90 - it["lat"]) * lat_px
        x0, y0 = int(round(cx - m.shape[1] / 2)), int(round(cy - m.shape[0] / 2))
        if x0 < 0 or y0 < 0 or x0 + m.shape[1] > W or y0 + m.shape[0] > H:
            continue
        reg = canvas[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        a = (alpha * m)[..., None]
        if mode == "multiply":   # ink: darken by the feature's own tone
            reg *= 1 - a * (1 - v[..., None])
        else:                    # light: screen
            reg[:] = 1 - (1 - reg) * (1 - a * v[..., None])
    return canvas


with Studio("years").run("sketch-butterfly", seed=0) as run:
    ch, ar = collect("coronal_hole"), collect("active_region")
    run.data("all labelled features", coronal_holes=len(ch), active_regions=len(ar))
    paper = np.array([0.95, 0.925, 0.88], np.float32)
    night = np.array([0.03, 0.027, 0.04], np.float32)
    imgs, labels = [], []
    for ppd, sc in ((4, 0.25), (6, 0.35)):
        c = render(ch, ppd, sc, 16, paper, "multiply", 0.55)
        a = render(ar, ppd, sc, 16, night, "screen", 0.6)
        for name, img in (("CH ink on paper", c), ("AR light on night", a)):
            run.save_png(f"butterfly_{name.split()[0]}_{ppd}ppd.png", img, dpi=150)
            imgs.append(cv2.resize(img, (1460, int(1460 * img.shape[0] / img.shape[1])),
                                   interpolation=cv2.INTER_AREA))
            labels.append(f"{name}, {ppd} px/day, scale {sc}, {img.shape[1]}x{img.shape[0]}")
    review.contact_sheet(imgs, labels, columns=1, max_width=1480).save(run.path("overview.png"))
    print(len(ch), len(ar))
