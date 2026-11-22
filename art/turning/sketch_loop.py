"""Stage-5 sketch of the loop: every observation 2015-05-24 .. 2015-06-13 through the network,
rendered as twelve longitude bands (east limb = input ... central meridian = bottleneck ...
west limb = the decision). Does a feature step band by band as the Sun turns?

Run (repo root): PYTHONPATH=art/passage:art/turning .venv/bin/python art/turning/sketch_loop.py
"""

import numpy as np
import torch

from gores import b0_degrees, band_index, longitude_grid, stage_maps, tone_map
from passage import stages_from_trace
from solarsight.analysis.diagnostics import load_run
from solarsight.art import color, review
from solarsight.art.sources import SolarArchive, activations
from solarsight.art.studio import Studio

SIZE = 720
INK = ["#08070a", (0.45, 0.03, 60), "#f3ead8"]
GROUND = np.array([0.03, 0.027, 0.04])


def render_day(run_m, archive, sid, size=SIZE):
    trace = activations(run_m, sid)
    maps = stage_maps(stages_from_trace(trace), "energy", None)
    lon, disk = longitude_grid(size, b0_degrees(archive.row(sid)["time"]))
    idx = band_index(lon, "longitude")
    out = np.zeros((size, size), np.float32)
    for k, m in enumerate(maps):
        tm = tone_map(m, size, disk, "rank")
        sel = (idx == k) & disk
        out[sel] = tm[sel]
    rgb = color.apply_ramp(out, color.ramp(INK, 1024))
    rgb[~disk] = GROUND
    return rgb


if __name__ == "__main__":
    archive = SolarArchive()
    ids = archive.sample_ids(start="2015-05-24", end="2015-06-14")
    ids = [i for i in ids if all(archive.row(i)[f"available_{w}"] for w in archive.wavelengths)]
    run_m = load_run("runs/unet_7ch_scratch",
                     device="cuda" if torch.cuda.is_available() else "cpu")
    with Studio("turning").run("sketch-loop", seed=0) as run:
        imgs, labels = [], []
        for sid in ids:
            run.data(sid, run="unet_7ch_scratch")
            imgs.append(render_day(run_m, archive, sid))
            labels.append(sid[:10].replace("_", "-") + " " + sid[12:14] + "h")
        review.contact_sheet(imgs, labels, columns=6).save(run.path("sequence.png"))
        print(len(ids), "frames")
