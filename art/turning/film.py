"""The Turning: the Sun's rotation carries every feature past every layer of the network.

Twelve bands of solar longitude, 15 degrees each: east limb = input, central meridian =
bottleneck, west limb = the network's decision. Each band shows a linear read-out of that
layer (probes.py), in the Sun's own grammar: coronal hole dark, active region light. The Sun
turns about 13 degrees a day, so from one daily frame to the next a feature advances about
one band: one layer. Frames are paced by real time; gaps in the archive are longer holds.

Run (repo root):
  PYTHONPATH=art/passage:art/turning .venv/bin/python art/turning/film.py
"""

from __future__ import annotations

import subprocess

import cv2
import numpy as np
import torch

import probes
from gores import b0_degrees, band_index, longitude_grid
from passage import stages_from_trace
from solarsight.analysis.diagnostics import load_run
from solarsight.art import color, review
from solarsight.art.animate import ffmpeg_exe, render_beat, timeline
from solarsight.art.sources import SolarArchive, activations, sigmoid
from solarsight.art.studio import Studio

SIZE = 2160
FPS = 24
SECONDS_PER_DAY = 1.0
START, END = "2015-05-24", "2015-06-14"
GAIN, BIAS = 0.35, 1.5
ANCHORS = ["#08070b", (0.40, 0.02, 70), "#f6efe0"]
BG = np.array([0.025, 0.022, 0.033])
LINE = np.array([0.95, 0.92, 0.85])
LINE_MIX = 0.35
RUN = "runs/unet_7ch_scratch"


def render(run_m, archive, weights, sid, size=SIZE):
    reads = probes.apply(stages_from_trace(activations(run_m, sid)), weights)
    lon, disk = longitude_grid(size, b0_degrees(archive.row(sid)["time"]))
    idx = band_index(lon, "longitude")
    value = np.full((size, size), 0.5, np.float32)
    for k, z in enumerate(reads):
        zc = cv2.resize(z[0], (size, size), interpolation=cv2.INTER_NEAREST)
        za = cv2.resize(z[1], (size, size), interpolation=cv2.INTER_NEAREST)
        v = 0.5 + 0.5 * (sigmoid(GAIN * za + BIAS) - sigmoid(GAIN * zc + BIAS))
        sel = (idx == k) & disk
        value[sel] = v[sel]
    rgb = color.apply_ramp(value, color.ramp(ANCHORS, 1024))
    rgb[~disk] = BG
    edge = np.zeros_like(disk)
    edge[:, 1:] |= idx[:, 1:] != idx[:, :-1]
    edge[1:, :] |= idx[1:, :] != idx[:-1, :]
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    edge &= disk
    rgb[edge] = rgb[edge] * (1 - LINE_MIX) + LINE_MIX * LINE
    return rgb.astype(np.float32), disk


def encode(frames_iter, out_dir, size=SIZE):
    master, full, small = (out_dir / "turning_2160_master.mov", out_dir / "turning_2160.mp4",
                           out_dir / "turning_1080.mp4")
    tags = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    vf = "scale=out_color_matrix=bt709:out_range=tv"
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le",
           "-s", f"{size}x{size}", "-r", str(FPS), "-i", "-",
           "-map", "0", "-vf", vf, "-c:v", "prores_ks", "-profile:v", "3",
           "-pix_fmt", "yuv422p10le", *tags, str(master),
           "-map", "0", "-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", "14",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", *tags, str(full),
           "-map", "0", "-vf", f"scale=1080:1080:flags=area:out_color_matrix=bt709:out_range=tv",
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", *tags, str(small)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames_iter:
        proc.stdin.write(np.rint(np.clip(f, 0, 1) * 65535).astype("<u2").tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return [master, full, small]


def main():
    archive = SolarArchive()
    weights = probes.load()
    fit_samples = [str(s) for s in np.load(probes.CACHE)["fit_samples"]]
    ids = archive.sample_ids(start=START, end=END)
    ids = [i for i in ids if all(archive.row(i)[f"available_{w}"] for w in archive.wavelengths)]
    times = [archive.row(i)["time"] for i in ids]
    run_m = load_run(RUN, device="cuda" if torch.cuda.is_available() else "cpu")
    params = {"size": SIZE, "fps": FPS, "seconds_per_day": SECONDS_PER_DAY, "start": START,
              "end": END, "gain": GAIN, "bias": BIAS, "anchors": [str(a) for a in ANCHORS]}
    with Studio("turning").run("film", params=params, seed=0) as run:
        for sid in ids:
            run.data(sid, run=RUN, epoch=run_m.epoch)
        run.ledger.record("window", kind="selection", start=START, end=END, frames=len(ids),
                          note="densest three weeks with all 7 channels; begins with the "
                               "contested dark-lane days")
        run.ledger.record("linear read-outs", kind="transform", stages=12, fit_days=len(fit_samples),
                          target="network's own final logits, area-averaged to each grid",
                          method="ridge regression per stage on on-disk positions",
                          note="an analysis lens fitted to the network, not part of it")
        run.ledger.record("bands", kind="transform", width_deg=15, b0="per frame (sunpy)",
                          note="stage k fills heliographic longitude -90+15k .. -75+15k")
        run.ledger.record("value", kind="transform", gain=GAIN, bias=BIAS,
                          formula="0.5 + 0.5*(sig(g*z_AR+b) - sig(g*z_CH+b))",
                          upsampling="nearest: each layer's own grid")
        run.ledger.record("meridians", kind="addition", width_px=2, mix=LINE_MIX,
                          note="hairlines at band edges; layout, not data")
        run.ledger.record("pacing", kind="selection", seconds_per_day=SECONDS_PER_DAY,
                          note="real time; hard cuts; gaps held, not filled")
        frames, disks = [], []
        for sid in ids:
            f, d = render(run_m, archive, weights, sid)
            frames.append(f)
            disks.append(d)
        for k in (0, 5, len(ids) // 2 + 2):  # stills of a few days, with colophon
            run.save_png(f"stills/{ids[k][:10]}.png", frames[k], dpi=144)
        review.contact_sheet([cv2.resize(f, (480, 480), interpolation=cv2.INTER_AREA)
                              for f in frames], [i[:10] for i in ids], columns=5).save(
            run.path("sequence.png"))
        beats = timeline(times, fps=FPS, seconds_per_day=SECONDS_PER_DAY, gap="hold")
        blank = np.zeros_like(frames[0])
        outs = encode((render_beat(b, frames, blank) for b in beats), run.dir)
        print("frames", len(beats), "seconds", len(beats) / FPS, [o.name for o in outs])


if __name__ == "__main__":
    main()
