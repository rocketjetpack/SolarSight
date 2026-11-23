"""Sketch: Darkest Pass, plus something.

A. Date-coloured: the 193 A darkest pass on paper; lightness as in the original, ink colour
   by the day each pixel reached its minimum, concentrated in the darkest stamps.
B. Seven channels: each channel's darkest pass in its own SDO/AIA colormap, arranged as a
   hexagon (193 centre, the rest by temperature) or a row.

Run (repo root): .venv/bin/python art/seven-passes/sketch.py
"""

import cv2
import numpy as np

from solarsight.art import color, review, tone
from solarsight.art.studio import Studio
from solarsight.preprocessing.geometry import disk_mask, radius_grid

D = np.load("outputs/art/seven-passes/pass_4096.npz")
N = 1024  # sketch size
PAPER = np.array(color.hex_to_rgb("#f5f0e6"), np.float32)
INK_RAMP = [(0.11, 0.03, 290), (0.40, 0.03, 300), (0.80, 0.02, 80), "#ece4d4"]  # pilot's final


def small(a, interp=cv2.INTER_AREA):
    return cv2.resize(a.astype(np.float32), (N, N), interpolation=interp)


def limits_of(x, disk):
    return tuple(float(v) for v in np.percentile(x[disk], [0.5, 99.5]))


def date_coloured(lo, arg, n_frames, inks, chroma=0.11, power=1.2):
    disk = disk_mask(N, 1.0)
    v = tone.percentile_clip(lo, limits=limits_of(lo, disk_mask(N, 0.98))).image
    L = color.srgb_to_oklab(color.apply_ramp(v, color.ramp(INK_RAMP, 1024)))[..., 0]
    frac = arg / max(n_frames - 1, 1)
    labs = np.array([color.to_oklab(c) for c in inks])
    pos = np.linspace(0, 1, len(inks))
    a = np.interp(frac, pos, labs[:, 1]); b = np.interp(frac, pos, labs[:, 2])
    ab = np.stack([a, b], -1)
    ab = ab / (np.linalg.norm(ab, axis=-1, keepdims=True) + 1e-9) * chroma
    w = np.clip(1 - v, 0, 1)[..., None] ** power
    rgb = color.oklab_to_srgb(color.gamut_map(np.concatenate([L[..., None], ab * w], -1)))
    rgb[~disk] = PAPER
    return rgb.astype(np.float32)


def aia(wl, lo):
    disk = disk_mask(N, 0.98)
    v = tone.percentile_clip(lo, limits=limits_of(lo, disk)).image
    rgb = color.apply_ramp(v, color.aia_ramp(wl, 256))
    rgb[radius_grid(N) > 1.2] = 0.0
    return rgb.astype(np.float32)


def hexagon(tiles, centre, ring, tile=600, gap=40, bg=0.0):
    """centre tile plus six around it (pointy ring at 60 deg steps, first at the top)."""
    R = tile + gap
    W = H = int(3 * tile + 2 * gap + 40)
    canvas = np.full((H, W, 3), bg, np.float32)
    cx = cy = W // 2
    def put(img, x, y):
        t = cv2.resize(img, (tile, tile), interpolation=cv2.INTER_AREA)
        x0, y0 = int(x - tile / 2), int(y - tile / 2)
        disk = disk_mask(tile, 1.18)
        reg = canvas[y0:y0 + tile, x0:x0 + tile]
        reg[disk] = t[disk]
    put(tiles[centre], cx, cy)
    for k, wl in enumerate(ring):
        ang = np.radians(-90 + 60 * k)
        put(tiles[wl], cx + R * np.cos(ang), cy + R * np.sin(ang))
    return canvas


with Studio("seven-passes").run("sketch", seed=0) as run:
    imgs, labels = [], []
    lo193, arg193 = small(D["min_193"]), small(D["argmin_193"], cv2.INTER_NEAREST)
    n193 = len(D["ids_193"])
    # A0: the original look, for comparison
    orig = color.apply_ramp(tone.percentile_clip(lo193, limits=limits_of(lo193, disk_mask(N, .98))).image,
                            color.ramp(INK_RAMP, 1024))
    orig[~disk_mask(N, 1.0)] = PAPER
    imgs.append(orig); labels.append("original (pilot's ramp)")
    for name, inks in (("sienna -> indigo", ["#a0522d", "#2b3a6b"]),
                       ("sienna -> olive -> indigo", ["#a0522d", "#6b6b2a", "#2b3a6b"]),
                       ("madder -> ochre -> teal -> indigo", ["#9c2f2f", "#b07a2a", "#1f6a6a", "#2b3a6b"])):
        imgs.append(date_coloured(lo193, arg193, n193, inks)); labels.append(f"date-coloured: {name}")
    tiles = {wl: aia(wl, small(D[f"min_{wl}"])) for wl in (94, 131, 171, 193, 211, 304, 335)}
    ring = [304, 171, 211, 335, 94, 131]  # around 193, roughly by temperature
    imgs.append(hexagon(tiles, 193, ring)); labels.append("seven channels, AIA colours, hexagon")
    row = np.concatenate([np.pad(tiles[w], ((40, 40), (20, 20), (0, 0))) for w in (304, 131, 171, 193, 211, 335, 94)], 1)
    imgs.append(row); labels.append("seven channels, AIA colours, row (temperature order)")
    for wl in (171, 211):
        imgs.append(tiles[wl]); labels.append(f"{wl} darkest pass, AIA colour")
    review.contact_sheet(imgs, labels, columns=4).save(run.path("sheet.png"))
    run.data("pass window", frames={w: len(D[f'ids_{w}']) for w in (94, 131, 171, 193, 211, 304, 335)})
