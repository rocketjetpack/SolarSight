"""Stage-5 sketch: soften the read-out curve so the network's faint leanings show; add
hairline meridians at the band edges.

value = 0.5 + 0.5 * (sig(g * z_ar + b) - sig(g * z_ch + b)); g < 1 and b > 0 move quiet-Sun
logits (around -4) onto the sloped part of the curve.

Run (repo root): PYTHONPATH=art/passage:art/turning .venv/bin/python art/turning/sketch_gain.py
"""
import cv2
import numpy as np
import torch

import probes
from gores import b0_degrees, band_index, longitude_grid
from passage import stages_from_trace
from solarsight.analysis.diagnostics import load_run
from solarsight.art import color, review
from solarsight.art.sources import SolarArchive, activations, sigmoid
from solarsight.art.studio import Studio

ANCHORS = ["#0b0a0f", (0.42, 0.02, 70), "#f4ecdc"]
BG = np.array([0.03, 0.027, 0.04])


def value_map(reads, idx, disk, size, g, b):
    value = np.full((size, size), 0.5, np.float32)
    for k, z in enumerate(reads):
        zc = cv2.resize(z[0], (size, size), interpolation=cv2.INTER_NEAREST)
        za = cv2.resize(z[1], (size, size), interpolation=cv2.INTER_NEAREST)
        v = 0.5 + 0.5 * (sigmoid(g * za + b) - sigmoid(g * zc + b))
        sel = (idx == k) & disk
        value[sel] = v[sel]
    return value


def meridians(idx, disk, width=1):
    edge = np.zeros_like(disk)
    edge[:, 1:] |= idx[:, 1:] != idx[:, :-1]
    edge[1:, :] |= idx[1:, :] != idx[:-1, :]
    if width > 1:
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((width, width), np.uint8)) > 0
    return edge & disk


archive = SolarArchive()
weights = probes.load()
run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
size = 1024
with Studio("turning").run("sketch-gain", seed=0) as run:
    imgs, labels = [], []
    for sid in ("2015_05_28__23_59_54_84", "2015_06_08__23_59_47_34"):
        if sid not in set(archive.sample_ids()):
            sid = [i for i in archive.sample_ids(start=sid[:10].replace("_", "-")) ][0]
        run.data(sid)
        reads = probes.apply(stages_from_trace(activations(run_m, sid)), weights)
        lon, disk = longitude_grid(size, b0_degrees(archive.row(sid)["time"]))
        idx = band_index(lon, "longitude")
        edge = meridians(idx, disk)
        for g, b, lines in ((1.0, 0.0, False), (0.5, 1.5, False), (0.35, 1.5, True), (0.25, 1.0, True)):
            v = value_map(reads, idx, disk, size, g, b)
            rgb = color.apply_ramp(v, color.ramp(ANCHORS, 1024))
            rgb[~disk] = BG
            if lines:
                rgb[edge] = rgb[edge] * 0.6 + 0.4 * np.array([0.95, 0.92, 0.85])
            imgs.append(rgb)
            labels.append(f"{sid[:10]} g={g} b={b}{' lines' if lines else ''}")
    review.contact_sheet(imgs, labels, columns=4).save(run.path("gain.png"))
