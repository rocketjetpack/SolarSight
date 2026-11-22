"""Stage 5 sketch: order by whole map vs by disk only; gutter 0 vs 0.08 at 1:1.

Run (repo root): PYTHONPATH=art/passage .venv/bin/python art/passage/sketch_order_gutter.py
"""
import numpy as np
import torch

from passage import disk_order, mosaic, spectral_order, stages_from_trace, tone_stage
from solarsight.analysis.diagnostics import load_run
from solarsight.art import color, review
from solarsight.art.sources import activations
from solarsight.art.studio import Studio

SID = "2015_05_28__23_59_54_84"
RAMP = color.ramp(["#0a090b", (0.42, 0.025, 70), "#f1eadb"], 1024)
run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
stages = {s.name: s for s in stages_from_trace(activations(run_m, SID))}

with Studio("passage").run("sketch-order-gutter", seed=0) as run:
    run.data(SID, run="unet_7ch_scratch")
    for name in ("layer4", "layer2", "layer1"):
        st = stages[name]
        toned, _ = tone_stage(st)
        sheet_imgs, labels = [], []
        for oname, order in (("whole map", spectral_order(st.act)), ("disk only", disk_order(st.act))):
            m = mosaic(toned, order, gap=1, gutter=0.08)
            sheet_imgs.append(color.apply_ramp(m.image, RAMP)); labels.append(oname)
        review.contact_sheet(sheet_imgs, labels, columns=2).save(run.path(f"order_{name}.png"))
    # 1:1 crops for the gutter decision (layer4 whole, layer1 corner)
    for name, box in (("layer4", (0, 0, 390, 390)), ("layer1", (0, 0, 520, 520))):
        st = stages[name]; toned, _ = tone_stage(st)
        crops, labels = [], []
        for g in (0.0, 0.08, 0.16):
            m = mosaic(toned, disk_order(st.act), gap=1, gutter=g)
            y0, x0, y1, x1 = box
            crops.append(color.apply_ramp(m.image[y0:y1, x0:x1], RAMP)); labels.append(f"gutter {g}")
        review.contact_sheet(crops, labels, columns=3, max_width=3 * box[3] + 32).save(
            run.path(f"gutter_{name}_1to1.png"))
