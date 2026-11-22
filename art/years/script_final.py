"""Script: every labelled coronal hole of 2012-2015, in date order, written as lines of ink.

Each glyph is one SCSS-Net polygon filled with that day's 193 A (relative_log -1.3 .. -0.2),
at true relative scale (2048 px disk). Ink density follows the hole's own darkness. Lines
read left to right, top to bottom, in time order. Page width is chosen for a portrait
sheet.

Run (repo root): .venv/bin/python art/years/script_final.py
"""

import pickle

import numpy as np

from solarsight.art import color, review
from solarsight.art.studio import Studio

PAPER = np.array([0.955, 0.935, 0.895], np.float32)
INK = "#1a1410"
GAP, LINE_GAP = 18, 30
MARGIN = 0.07  # of page width
ASPECT = 1.30  # height / width


def layout(items, width):
    rows, row, x, rh = [], [], 0, 0
    for it in items:
        h, w = it["m"].shape
        if x + w > width and row:
            rows.append((row, rh, x - GAP)); row, x, rh = [], 0, 0
        row.append((x, it)); x += w + GAP; rh = max(rh, h)
    rows.append((row, rh, x - GAP))
    height = sum(h + LINE_GAP for _, h, _ in rows) - LINE_GAP
    return rows, height


def pick_width(items, aspect):
    lo, hi = 1500, 20000
    for _ in range(30):
        mid = (lo + hi) // 2
        _, h = layout(items, mid)
        if h / mid > aspect:
            lo = mid
        else:
            hi = mid
    return hi


data = pickle.loads(open("outputs/art/years/cutouts_2048.pkl", "rb").read())
items = sorted(data["items"], key=lambda it: it["time"])
text_w = pick_width(items, ASPECT * (1 - 2 * MARGIN) / (1 - 2 * MARGIN))
rows, text_h = layout(items, text_w)
margin = int(MARGIN * text_w / (1 - 2 * MARGIN))
W, H = text_w + 2 * margin, text_h + 2 * margin
page = np.empty((H, W, 3), np.float32); page[:] = PAPER
ink = color.hex_to_rgb(INK).astype(np.float32)
y = margin
for row, rh, row_w in rows:
    x_off = margin  # ragged right, like handwriting
    for x, it in row:
        m = it["m"].astype(np.float32); v = it["v"].astype(np.float32)
        hh, ww = m.shape
        top = y + (rh - hh) // 2
        reg = page[top:top + hh, x_off + x:x_off + x + ww]
        a = (m * (0.10 + 0.90 * np.clip(1 - v, 0, 1) ** 0.7))[..., None]
        reg[:] = reg * (1 - a) + ink * a
    y += rh + LINE_GAP

with Studio("years").run("script", params={"ink": INK, "gap": GAP, "line_gap": LINE_GAP,
                                           "margin": MARGIN, "aspect": ASPECT}, seed=0) as run:
    run.data("SCSS-Net coronal-hole polygons 2012-2015", glyphs=len(items), disk_px=2048,
             first=items[0]["time"], last=items[-1]["time"])
    run.ledger.record("glyphs", kind="transform", count=len(items), tone=list(data["lim"]),
                      note="each polygon filled with its own day's 193 A, true relative scale")
    run.ledger.record("order", kind="selection", rule="date, left to right, top to bottom",
                      note="no curation; every labelled coronal hole that passed ingest")
    run.ledger.record("ink", kind="transform", ink=INK, density="0.10 + 0.90*(1 - value)^0.7")
    statement = open("art/years/statement_script.md").read().split("\n\n")[2].replace("\n", " ")
    col = run.colophon(title="Script", mode="documentary", statement=statement)
    run.save_png("script_master.png", page, dpi=300, colophon=col)
    import cv2
    pw = 7200  # 24 in at 300 dpi
    small = cv2.resize(page, (pw, round(pw * H / W)), interpolation=cv2.INTER_AREA)
    run.ledger.record("print version", kind="transform", width_px=pw, note="area downsample")
    run.save_png("script_24x30in_300dpi.png", small, dpi=300, colophon=run.colophon(
        title="Script", mode="documentary", statement=statement))
    review.review_set(small, run.path("review"))
    (run.path("colophon.txt")).write_text(col.to_text())
    print(W, H, len(rows), "lines")
