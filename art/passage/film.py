"""The Narrows: frame generation and encoding.

Holds are exact: every pixel of a stage is one activation (1:1 on a 3840 x 2160 frame).
Between stages the outgoing mosaic eases to the next stage's footprint (resampled: area
when shrinking, nearest when growing) and then cuts to the new stage at 1:1.

Run (repo root):
  PYTHONPATH=art/passage .venv/bin/python art/passage/film.py --sketch   # timeline sheet
  PYTHONPATH=art/passage .venv/bin/python art/passage/film.py            # full render
"""

from __future__ import annotations

import argparse
import subprocess

import cv2
import numpy as np
import torch

from passage import Stage, centre_on, disk_order, mosaic, stages_from_trace, tone_stage
from solarsight.analysis.diagnostics import load_run
from solarsight.art import color, review
from solarsight.art.animate import ease, ffmpeg_exe
from solarsight.art.sources import activations
from solarsight.art.studio import Studio

SID = "2015_05_28__23_59_54_84"
RUN = "runs/unet_7ch_scratch"
FRAME = (2160, 3840)  # H, W
FPS = 24
HOLD = 60  # frames per stage hold (2.5 s)
TRANS = 18  # frames per transition (0.75 s)
GAP, GUTTER = 1, 0.08
ANCHORS = ["#0a090b", (0.42, 0.025, 70), "#f1eadb"]
NATIVE_ORDER = {"input", "logits"}  # the network's own channel layout is meaningful here


def build_mosaics(stages: list[Stage]) -> tuple[list[np.ndarray], list[dict]]:
    """RGB mosaic per stage (1:1) and what was done to make it."""
    ramp = color.ramp(ANCHORS, 1024)
    out, notes = [], []
    for st in stages:
        toned, params = tone_stage(st)
        order = None if st.name in NATIVE_ORDER else disk_order(st.act)
        m = mosaic(toned, order, gap=GAP, gutter=GUTTER)
        out.append(color.apply_ramp(m.image, ramp))
        notes.append({"stage": st.name, "shape": list(st.act.shape), "grid": [m.rows, m.cols],
                      "order": "native" if order is None else "spectral (on-disk correlation)",
                      "tone": params, "footprint_px": list(m.image.shape)})
    return out, notes


def resize_to(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    shrinking = h * w < img.shape[0] * img.shape[1]
    flags = cv2.INTER_AREA if shrinking else cv2.INTER_NEAREST
    return cv2.resize(img, (max(1, w), max(1, h)), interpolation=flags)


def frames(mosaics: list[np.ndarray], background: np.ndarray):
    """Yield (index, frame) for the whole loop: hold, transition, hold, ... (logits -> input)."""
    bg = background.astype(np.float32)
    canvas = np.empty(FRAME + (3,), np.float32)
    k = 0
    n = len(mosaics)
    for i in range(n):
        a, b = mosaics[i], mosaics[(i + 1) % n]
        held = centre_on(FRAME, a, 0.0)
        held[np.all(held == 0.0, axis=-1)] = bg  # outside the mosaic: background
        for _ in range(HOLD):
            yield k, held
            k += 1
        for t in range(TRANS):
            s = float(ease((t + 1) / (TRANS + 1), "in_out_sine"))
            hw = (round(a.shape[0] + s * (b.shape[0] - a.shape[0])),
                  round(a.shape[1] + s * (b.shape[1] - a.shape[1])))
            canvas[:] = bg
            img = resize_to(a, hw)
            y0, x0 = (FRAME[0] - img.shape[0]) // 2, (FRAME[1] - img.shape[1]) // 2
            canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
            yield k, canvas
            k += 1


def total_frames(n_stages: int) -> int:
    return n_stages * (HOLD + TRANS)


def encode(gen, out_dir, n_frames: int) -> list:
    """Pipe 16-bit RGB frames into one ffmpeg: ProRes 4K master, H.264 4K, H.264 1080p."""
    H, W = FRAME
    master, uhd, hd = out_dir / "narrows_4k_master.mov", out_dir / "narrows_4k.mp4", \
        out_dir / "narrows_1080p.mp4"
    tags = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-map", "0", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
           "-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", *tags, str(master),
           "-map", "0", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
           "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", *tags, str(uhd),
           "-map", "0", "-vf", "scale=1920:1080:flags=area:out_color_matrix=bt709:out_range=tv",
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", *tags, str(hd)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k, f in gen:
        proc.stdin.write(np.rint(np.clip(f, 0, 1) * 65535).astype("<u2").tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return [master, uhd, hd]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketch", action="store_true", help="timeline contact sheet only")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_m = load_run(RUN, device=device)
    stages = stages_from_trace(activations(run_m, SID))
    mosaics, notes = build_mosaics(stages)
    background = color.ramp(ANCHORS, 1024)[0]
    params = {"hold": HOLD, "trans": TRANS, "fps": FPS, "gap": GAP, "gutter": GUTTER,
              "anchors": [str(a) for a in ANCHORS], "frame": list(FRAME)}
    studio = Studio("passage")
    with studio.run("film-sketch" if args.sketch else "film", params=params, seed=0) as run:
        run.data(SID, run=RUN, epoch=run_m.epoch, forward="float32")
        run.ledger.record("day", kind="selection", sample_id=SID,
                          note="contested dark lane; unlabelled detection (TrainingStatus 4.3)")
        for nt in notes:
            run.ledger.record(f"stage {nt['stage']}", kind="transform", **nt)
        run.ledger.record("gutters", kind="transform", gap_px=GAP, value=GUTTER,
                          note="1 px gutters between maps; layout, not data")
        run.ledger.record("transitions", kind="transform", frames=TRANS,
                          note="outgoing mosaic resampled (area shrinking, nearest growing) "
                               "to the next footprint, then a cut to the next stage at 1:1")
        n = total_frames(len(mosaics))
        if args.sketch:
            picks, labels = [], []
            for k, f in frames(mosaics, background):
                if k % 13 == 0:
                    picks.append(cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA))
                    labels.append(f"{k / FPS:.1f}s")
            review.contact_sheet(picks, labels, columns=8).save(run.path("timeline.png"))
            print("frames", n, "seconds", n / FPS)
            return
        for i, (m, nt) in enumerate(zip(mosaics, notes)):  # 1:1 stills of every hold
            still = centre_on(FRAME, m, 0.0)
            still[np.all(still == 0.0, axis=-1)] = background
            run.save_png(f"holds/{i:02d}_{nt['stage']}.png", still, dpi=72)
        outs = encode(frames(mosaics, background), run.dir, n)
        print("wrote", [o.name for o in outs], "frames", n, "seconds", n / FPS)


if __name__ == "__main__":
    main()
