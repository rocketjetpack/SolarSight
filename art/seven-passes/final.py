"""Seven Passes: the Darkest Pass in all seven AIA channels, in SDO's own colours.

Same half-rotation as the pilot (13 daily frames from 2015-08-21 23:59 UT; 94 A has 12).
Each disk is the per-pixel minimum over the window at that temperature, in its sdoaia
colormap. 193 A sits at the centre (the channel the coronal-hole labels were drawn on); the
ring runs clockwise from the top by temperature: 304, 131, 171, 211, 335, 94.

Outputs: a ~26 in still at 300 dpi, and the build-up: all seven passes accumulating day by
day (hard cuts, real order), 2160 x 2160, looping.

Run (repo root): .venv/bin/python art/seven-passes/final.py
"""

import subprocess

import cv2
import numpy as np
import pandas as pd

from solarsight.art import color, review, tone
from solarsight.art.animate import ffmpeg_exe
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio
from solarsight.preprocessing.geometry import radius_grid

D = np.load("outputs/art/seven-passes/pass_4096.npz")
CENTRE, RING = 193, [304, 131, 171, 211, 335, 94]
WLS = [CENTRE] + RING
HI_PCT, GAMMA, EDGE = 99.9, 1.3, 1.15
GAP_FRAC = 0.06


def limits(wl, n=1024):
    lo = cv2.resize(D[f"min_{wl}"], (n, n), interpolation=cv2.INTER_AREA)
    return tuple(float(v) for v in np.percentile(lo[radius_grid(n) <= 1.0], [0.5, HI_PCT]))


LIM = {wl: limits(wl) for wl in WLS}  # fixed per channel: the build-up uses the final limits


def tile(wl, data, n):
    lo = cv2.resize(data.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    r = radius_grid(n)
    v = tone.percentile_clip(lo, limits=LIM[wl]).then(tone.gamma, g=GAMMA).image
    rgb = color.apply_ramp(v, color.aia_ramp(wl, 256))
    fade = np.clip((EDGE - r) / (EDGE - 1.0), 0, 1)[..., None]
    return (rgb * np.where(r[..., None] <= 1.0, 1.0, fade)).astype(np.float32)


def hexagon(tiles, n):
    gap = int(GAP_FRAC * n)
    R = n + gap
    W = int(2 * R + n + 2 * gap)
    canvas = np.zeros((W, W, 3), np.float32)
    c = W // 2
    def put(img, x, y):
        x0, y0 = int(round(x - n / 2)), int(round(y - n / 2))
        canvas[y0:y0 + n, x0:x0 + n] = np.maximum(canvas[y0:y0 + n, x0:x0 + n], img)
    put(tiles[CENTRE], c, c)
    for k, wl in enumerate(RING):
        a = np.radians(-90 + 60 * k)
        put(tiles[wl], c + R * np.cos(a), c + R * np.sin(a))
    return canvas


def encode(frames, path, fps=24):
    h, w = frames[0][0].shape[:2]
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vf",
           "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow",
           "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for img, repeat in frames:
        b = np.rint(np.clip(img, 0, 1) * 65535).astype("<u2").tobytes()
        for _ in range(repeat):
            proc.stdin.write(b)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


statement = open("art/seven-passes/statement.md").read().split("\n\n")[2].replace("\n", " ")
params = {"hi_pct": HI_PCT, "gamma": GAMMA, "edge": EDGE, "gap": GAP_FRAC, "ring": RING,
          "centre": CENTRE, "limits": {str(k): v for k, v in LIM.items()}}
with Studio("seven-passes").run("seven-passes", params=params, seed=0) as run:
    for wl in WLS:
        run.data(f"{wl} A darkest pass", wavelength=wl, frames=len(D[f"ids_{wl}"]),
                 first=str(D[f"ids_{wl}"][0]), last=str(D[f"ids_{wl}"][-1]), size=4096)
    run.ledger.record("minimum over window", kind="transform",
                      window="13.64 days from 2015-08-21 23:59:53 UT (half a rotation)",
                      note="per-pixel minimum at fixed disk positions; no derotation")
    run.ledger.record("colour", kind="transform", colormaps="sunpy sdoaia<wl>",
                      tone=f"p0.5..p{HI_PCT} on disk per channel, gamma {GAMMA}",
                      note="SDO's own false colours, quoted on purpose; EUV has no colour")
    run.ledger.record("off-limb fade", kind="transform", to_r=EDGE)
    run.ledger.record("layout", kind="selection", centre=CENTRE, ring=RING,
                      note="ring clockwise from the top by temperature")
    col = run.colophon(title="Seven Passes", mode="documentary", statement=statement)
    still = hexagon({wl: tile(wl, D[f"min_{wl}"], 2400) for wl in WLS}, 2400)
    run.save_png("seven_passes.png", still, dpi=300, colophon=col)
    run.path("colophon.txt").write_text(col.to_text())
    review.review_set(still, run.path("review"))

    # The build-up: running minimum after each day, all channels together.
    archive = SolarArchive()
    n = 660  # hexagon of 660 px tiles fits a 2160 frame
    days = list(D["ids"])
    running = {wl: None for wl in WLS}
    frames = []
    for k, sid in enumerate(days):
        for wl in WLS:
            if not archive.row(sid)[f"available_{wl}"]:
                continue  # a missing channel simply adds nothing that day
            f = archive.frame(sid, wl, size=2048).data
            running[wl] = f.copy() if running[wl] is None else np.minimum(running[wl], f)
        tiles = {wl: tile(wl, running[wl], n) for wl in WLS if running[wl] is not None}
        frame = hexagon(tiles, n)
        frames.append((frame, 30 if k < len(days) - 1 else 96))  # 1.25 s a day; hold the end
    pad = (2160 - frames[0][0].shape[0]) // 2
    frames = [(np.pad(f, ((pad, 2160 - f.shape[0] - pad), (pad, 2160 - f.shape[1] - pad), (0, 0))), r)
              for f, r in frames]
    encode(frames, run.path("seven_passes_buildup.mp4"))
    run.ledger.record("build-up", kind="transform", frames_per_day=30, fps=24, end_hold_s=4,
                      note="running minimum after each observation; 2048 px source; hard cuts")
    review.contact_sheet([f for f, _ in frames], [d[:10] for d in days], columns=7).save(
        run.path("buildup_sheet.png"))
    print(still.shape, len(frames), "build-up steps")
