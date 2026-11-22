"""Stage 5 sketch: channel order x tone normalisation x gutter, on layer1, layer4, decoder5.

Run: .venv/bin/python art/passage/sketch_tiles.py
"""

import numpy as np
import torch

from passage import mosaic, spectral_order, stages_from_trace, tone_stage
from solarsight.analysis.diagnostics import load_run
from solarsight.art import color, review
from solarsight.art.sources import activations
from solarsight.art.studio import Studio

SID = "2015_05_28__23_59_54_84"
RAMP = color.ramp(["#0a090b", (0.42, 0.025, 70), "#f1eadb"], 1024)

run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
stages = {s.name: s for s in stages_from_trace(activations(run_m, SID))}

with Studio("passage").run("sketch-tiles", seed=0) as run:
    run.data(SID, run="unet_7ch_scratch", note="contested dark lane")
    for name in ("layer1", "layer4", "decoder5"):
        st = stages[name]
        imgs, labels = [], []
        for order_name in ("index", "spectral"):
            order = None if order_name == "index" else spectral_order(st.act)
            for per_channel in (False, True):
                toned, _ = tone_stage(st, per_channel=per_channel)
                for gutter in (0.0, 0.08):
                    m = mosaic(toned, order, gap=1, gutter=gutter)
                    imgs.append(color.apply_ramp(m.image, RAMP))
                    labels.append(f"{order_name} | {'per-ch' if per_channel else 'per-stage'}"
                                  f" | gutter {gutter}")
        sheet = review.contact_sheet(imgs, labels, columns=4)
        sheet.save(run.path(f"sheet_{name}.png"))
        print(name, st.act.shape, "->", m.image.shape)
