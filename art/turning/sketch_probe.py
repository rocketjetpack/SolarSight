"""Stage-5 sketch: longitude bands rendered from the linear read-outs.

Each band shows what a linear read-out of that layer says about every place on the disk,
in the Sun's own grammar: coronal hole -> dark, active region -> light, neither -> mid.
All bands share one scale (probabilities), so seams come only from resolution and
certainty.

Run (repo root): PYTHONPATH=art/passage:art/turning .venv/bin/python art/turning/sketch_probe.py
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

INKS = {
    "dark": (["#0b0a0f", (0.42, 0.02, 70), "#f4ecdc"], np.array([0.03, 0.027, 0.04])),
    "paper": (["#121016", (0.62, 0.02, 75), "#fbf6ea"], np.array([0.95, 0.925, 0.88])),
}


def render(run_m, archive, weights, sid, size, ground="dark", gain=1.0):
    trace = activations(run_m, sid)
    stages = stages_from_trace(trace)
    reads = probes.apply(stages, weights)
    lon, disk = longitude_grid(size, b0_degrees(archive.row(sid)["time"]))
    idx = band_index(lon, "longitude")
    value = np.full((size, size), 0.5, np.float32)
    for k, z in enumerate(reads):
        p_ch = cv2.resize(sigmoid(gain * z[0]), (size, size), interpolation=cv2.INTER_NEAREST)
        p_ar = cv2.resize(sigmoid(gain * z[1]), (size, size), interpolation=cv2.INTER_NEAREST)
        v = 0.5 + 0.5 * (p_ar - p_ch)
        sel = (idx == k) & disk
        value[sel] = v[sel]
    anchors, bg = INKS[ground]
    rgb = color.apply_ramp(value, color.ramp(anchors, 1024))
    rgb[~disk] = bg
    return rgb


if __name__ == "__main__":
    archive = SolarArchive()
    weights = probes.load()
    run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
    with Studio("turning").run("sketch-probe", seed=0) as run:
        sid = "2015_05_28__23_59_54_84"
        imgs = [render(run_m, archive, weights, sid, 1024, g) for g in ("dark", "paper")]
        review.contact_sheet(imgs, ["dark", "paper"], columns=2).save(run.path("day.png"))
        ids = archive.sample_ids(start="2015-05-24", end="2015-06-14")
        ids = [i for i in ids if all(archive.row(i)[f"available_{w}"] for w in archive.wavelengths)]
        seq = [render(run_m, archive, weights, i, 640) for i in ids]
        review.contact_sheet(seq, [i[:10] for i in ids], columns=6).save(run.path("sequence.png"))
