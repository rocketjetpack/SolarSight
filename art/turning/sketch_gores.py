"""Stage-5 sketch: twelve network stages as twelve bands of solar longitude (globe gores).

East limb = input, central meridian = bottleneck, west limb = the decision. Heliographic
longitude per pixel from the registered disk (north up), with B0 from sunpy for the date.

Variants: band spacing (15 deg of longitude vs equal width on screen) x stage map (pc1 vs
energy) x tone (per-stage percentile vs rank-equalised) on the dark-lane day.

Run (repo root): PYTHONPATH=art/passage:art/turning .venv/bin/python art/turning/sketch_gores.py
"""

import numpy as np
import torch

from gores import b0_degrees, band_index, longitude_grid, stage_maps, tone_map
from passage import stages_from_trace
from solarsight.analysis.diagnostics import load_run
from solarsight.art import color, review
from solarsight.art.sources import SolarArchive, activations, sigmoid
from solarsight.art.studio import Studio

SID = "2015_05_28__23_59_54_84"
SIZE = 1024

archive = SolarArchive()
b0 = b0_degrees(archive.row(SID)["time"])
run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
trace = activations(run_m, SID)
stages = stages_from_trace(trace)
prob_ch = sigmoid(trace.logits[0, 0].float().cpu().numpy())
lon, disk = longitude_grid(SIZE, b0)
ink = ["#08070a", (0.45, 0.03, 60), "#f3ead8"]
ground = np.array([0.03, 0.027, 0.04])

with Studio("turning").run("sketch-gores", params={"b0_deg": b0}, seed=0) as run:
    run.data(SID, run="unet_7ch_scratch")
    imgs, labels = [], []
    for spacing in ("longitude", "screen"):
        idx = band_index(lon, spacing)
        for kind in ("pc1", "energy"):
            maps = stage_maps(stages, kind, prob_ch)
            for method in ("percentile", "rank"):
                out = np.zeros((SIZE, SIZE), np.float32)
                for k, m in enumerate(maps):
                    tm = tone_map(m, SIZE, disk, method)
                    sel = (idx == k) & disk
                    out[sel] = tm[sel]
                rgb = color.apply_ramp(out, color.ramp(ink, 1024))
                rgb[~disk] = ground
                imgs.append(rgb)
                labels.append(f"{spacing} | {kind} | {method}")
    review.contact_sheet(imgs, labels, columns=4).save(run.path("sheet.png"))
    print("B0", b0)
