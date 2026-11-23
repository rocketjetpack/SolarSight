"""F, Darkness catalogue: Darkest Pass for every Carrington half-rotation, 2010-2026.

Rule: for each half of every Carrington rotation in the sweep, keep at each point of the disk
the darkest 193 Å value any day of that half recorded (no derotation, as Darkest Pass). Lay
the disks in rows, one row per calendar year, in time order. Same tone and inks as Darkest
Pass.

Run (repo root, after extract.py):
    .venv/bin/python art/cycles/sketch_darkness.py [disk_px] [name] [print]
"print" (with disk_px 512, the extract's native size, so no resampling) places the grid on a
54 x 36 in sheet at 300 dpi with 1.5 in margins and writes a 16-bit TIFF too.
"""

import sys

import cv2
import numpy as np
import pandas as pd

from solarsight.art import color, review
from solarsight.art.studio import Studio

DISK = int(sys.argv[1]) if len(sys.argv) > 1 else 160
NAME = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else f"darkness-{DISK}"
PRINT = len(sys.argv) > 3 and sys.argv[3] == "print"
INK = ["#141019", (0.42, 0.025, 300), (0.80, 0.02, 80), "#ece4d4"]
PAPER = np.array(color.hex_to_rgb("#f5f0e6"), dtype=np.float32)
RAMP = color.ramp(INK, 1024)
LIMITS = (-0.9, 0.0)  # as Darkest Pass
_yy, _xx = np.mgrid[0:512, 0:512]
ON_DISK = np.hypot(_xx - 255.5, _yy - 255.5) <= 0.390625 * 512  # r <= 1 R_sun at 512 px
# fraction of each 512 px pixel inside the limb (8x8 supersampling), to anti-alias the edge
_sub = (np.arange(8) + 0.5) / 8 - 0.5
COVER = np.mean([np.hypot(_xx + dx - 255.5, _yy + dy - 255.5) <= 0.390625 * 512
                 for dx in _sub for dy in _sub], axis=0).astype(np.float32)

D = np.load("outputs/art/cycles/extract_193.npz", allow_pickle=True)
keys, mins = D["half_keys"], D["half_min"]
cr, times = D["cr"], pd.to_datetime(D["time"])
start = {k: times[np.argmax(np.floor(cr * 2) == k)] for k in keys}
years = np.array([start[k].year for k in keys])
counts = {k: int((np.floor(cr * 2) == k).sum()) for k in keys}

with Studio("cycles").run(NAME, params={"disk": DISK, "limits": LIMITS, "ink": str(INK)},
                          seed=0) as run:
    yrs = list(range(years.min(), years.max() + 1))
    per_year = max(int((years == y).sum()) for y in yrs)
    gap = DISK // 10
    W, H = per_year * (DISK + gap) + gap, len(yrs) * (DISK + gap) + gap
    canvas = np.tile(PAPER, (H, W, 1)).astype(np.float32)
    for r, y in enumerate(yrs):
        for c, k in enumerate(keys[years == y]):
            full = mins[keys == k][0].astype(np.float32)
            cover = COVER * np.isfinite(full)  # the solar disk only, as Darkest Pass
            full[cover <= 0] = np.nan
            if DISK != 512:
                cover = cv2.resize(cover, (DISK, DISK), interpolation=cv2.INTER_AREA)
            m = np.nan_to_num(full, nan=LIMITS[1])
            if DISK != 512:
                m = cv2.resize(m, (DISK, DISK), interpolation=cv2.INTER_AREA)
            x = np.clip((m - LIMITS[0]) / (LIMITS[1] - LIMITS[0]), 0, 1)
            tile = color.apply_ramp(x, RAMP)
            tile = cover[..., None] * tile + (1 - cover[..., None]) * PAPER
            oy, ox = gap + r * (DISK + gap), gap + c * (DISK + gap)
            canvas[oy:oy + DISK, ox:ox + DISK] = tile
    run.ledger.record("windows", kind="selection", half_rotations=int(len(keys)),
                      days_per_window=[min(counts.values()), max(counts.values())],
                      note="Carrington half-rotations; every usable 193 A day in each")
    run.ledger.record("minimum", note="per-pixel minimum at 512 px, no derotation; "
                      "disk only (r <= 1 R_sun), off-disk is paper")
    run.ledger.record("limb", kind="transform", supersampling=8,
                      note="limb pixels blend ink and paper by the fraction inside r = 1")
    run.ledger.record("tone", limits=list(LIMITS), note="linear clip as Darkest Pass")
    run.ledger.record("layout", rows="calendar years", columns="half-rotations in order")
    if PRINT:
        from solarsight.art.export import PrintSpec

        spec = PrintSpec(54, 36, unit="in", dpi=300, margin=1.5)
        pw, ph = spec.pixels
        edge = int(round(spec.margin * spec.dpi))
        if W > pw - 2 * edge or H > ph - 2 * edge:
            raise ValueError(f"grid {W} x {H} px does not fit the margins at 1:1")
        page = np.tile(PAPER, (ph, pw, 1)).astype(np.float32)
        oy, ox = int(round((ph - H) * 0.45)), (pw - W) // 2  # optical centre, 1:1
        page[oy:oy + H, ox:ox + W] = canvas
        run.ledger.record("print", kind="transform", sheet_in=[54, 36], dpi=300, margin_in=1.5,
                          grid_px=[W, H], note="pasted 1:1 at the optical centre (no "
                          "resampling)")
        colophon = run.colophon(title="Darkness Catalogue (draft)", mode="documentary")
        run.save_tiff16("darkness.tif", page, dpi=300, colophon=colophon)
        run.save_png("darkness.png", page, dpi=300, colophon=colophon)
        review.review_set(page, run.path("review"))
    else:
        run.save_png("darkness.png", canvas)
        review.review_set(canvas, run.path("review"))
    print(run.dir)
