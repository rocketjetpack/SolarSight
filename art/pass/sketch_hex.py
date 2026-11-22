"""Sketch round 2: seven-channel hexagon tone (limits incl. limb x gamma), temperature order.

Run (repo root): PYTHONPATH=art/pass .venv/bin/python art/pass/sketch_hex.py
"""
import cv2
import numpy as np

from solarsight.art import color, review, tone
from solarsight.art.studio import Studio
from solarsight.preprocessing.geometry import disk_mask, radius_grid

D = np.load("outputs/art/pass/pass_4096.npz")
RING = [304, 131, 171, 211, 335, 94]  # clockwise from the top, by temperature; 193 at centre
N = 900


def tile(wl, n, hi_pct, gamma, edge=1.15):
    lo = cv2.resize(D[f"min_{wl}"], (n, n), interpolation=cv2.INTER_AREA)
    r = radius_grid(n)
    lim = tuple(float(v) for v in np.percentile(lo[r <= 1.0], [0.5, hi_pct]))
    v = tone.percentile_clip(lo, limits=lim).then(tone.gamma, g=gamma).image
    rgb = color.apply_ramp(v, color.aia_ramp(wl, 256))
    fade = np.clip((edge - r) / (edge - 1.0), 0, 1)[..., None]
    return (rgb * np.where(r[..., None] <= 1.0, 1.0, fade)).astype(np.float32)


def hexagon(tiles, n, gap):
    R = n * 1.0 + gap
    W = int(2 * R + n + 2 * gap)
    canvas = np.zeros((W, W, 3), np.float32)
    c = W // 2
    def put(img, x, y):
        x0, y0 = int(round(x - n / 2)), int(round(y - n / 2))
        canvas[y0:y0 + n, x0:x0 + n] = np.maximum(canvas[y0:y0 + n, x0:x0 + n], img)
    put(tiles[193], c, c)
    for k, wl in enumerate(RING):
        a = np.radians(-90 + 60 * k)
        put(tiles[wl], c + R * np.cos(a), c + R * np.sin(a))
    return canvas


with Studio("pass").run("sketch-hex", seed=0) as run:
    imgs, labels = [], []
    for hi, g in ((99.5, 1.0), (99.9, 1.3), (99.9, 1.6), (99.97, 1.6)):
        tiles = {wl: tile(wl, N, hi, g) for wl in [193] + RING}
        imgs.append(hexagon(tiles, N, int(0.06 * N)))
        labels.append(f"limits p0.5..p{hi} on disk, gamma {g}")
    review.contact_sheet(imgs, labels, columns=2).save(run.path("hex_tone.png"))
