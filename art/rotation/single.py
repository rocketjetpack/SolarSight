"""The single Sun at 4K from Helioviewer's 4096 px frames: one channel at full height, its
feature outlined (presentation style 2). Same clock as the triptych film.

Frames come from the shard store written by ``scripts/fetch_helioviewer_jp2.py --store``: one
level-1.5 JP2 per film frame (the file nearest the film time). Each is decoded at JPEG2000
level 1 (2048 px, a wavelet low-pass), its bytes turned back into DN/s (Helioviewer's scaling
inverted), area-resampled to the panel, log10, the film's degradation and tones applied
(``--tones-from`` a triptych run, so the two films match). A frame with an excluded QUALITY
bit (as in the training cache's QC) or no file is filled as the stacks are: the nearest good
frames within 12 h either side, carried by differential rotation to the film time and blended
linearly in time. A frame with nothing within 12 h holds the last one.

    .venv/bin/python art/rotation/single.py --start 2024-05-01 --end 2024-05-15 \\
        --version ar-171 --name may-2024-171 --tones-from <triptych run>/run.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd

sys.path.insert(0, "art/rotation")
import look  # noqa: E402
import outlines as ol  # noqa: E402
from hires import Hires  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from solarsight.art import review  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--start", required=True)
parser.add_argument("--end", required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--version", default="ar-171", choices=sorted(look.VERSIONS))
parser.add_argument("--tones-from", type=Path, required=True, help="triptych run.json")
parser.add_argument("--store", type=Path,
                    default=Path("/mnt/ceph/users/kmclennan/solarsight/raw/helioviewer_4096"))
parser.add_argument("--clock", type=Path, default=Path("data/processed/rotation/30fps-30s"))
parser.add_argument("--size", type=int, default=2000, help="the Sun's panel, px")
parser.add_argument("--workers", type=int, default=24)
parser.add_argument("--crf", type=int, default=16)
args = parser.parse_args()

CLOCK = json.loads((args.clock / "clock.json").read_text())
EPOCH = pd.Timestamp(CLOCK["epoch"])
DT = pd.Timedelta(minutes=CLOCK["dt_minutes"])
FPS = CLOCK["fps"]
START, END = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
WL, FEATURES = look.VERSIONS[args.version]
H, W, SIZE = look.CANVAS_H, look.CANVAS_W, args.size
TOP, LEFT = (H - SIZE) // 2, (W - SIZE) // 2
TONE = tuple(json.loads(args.tones_from.read_text())["params"]["tones"][str(WL)])
SRC = None  # hires.Hires, set in main (before the workers fork)
PREDICTIONS: list = []
TEXT: np.ndarray = np.zeros(0)  # RGBA caption layer, drawn once


def captions() -> np.ndarray:
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    name = look.NAMES[FEATURES[0]] if len(FEATURES) == 1 else "the models' outlines"
    for x, y, s, size, hexc in [(160, H - 330, name, 54, look.KEY_TEXT),
                                (160, H - 260, f"SDO/AIA {WL} Å", 38, look.KEY_DIM),
                                (W - 620, H - 120, "outlines: model predictions", 30,
                                 look.KEY_DIM)]:
        draw.text((x, y), s, font=ImageFont.truetype(look.font_path("regular"), size),
                  fill=hexc)
    for i, feature in enumerate(FEATURES):  # the outline colours beside the name
        c = tuple(int(round(v * 255)) for v in look.rgb(look.PALETTES[look.PALETTE][feature]))
        draw.rectangle([100, H - 300 + 10 * i, 145, H - 297 + 10 * i], fill=c + (255,))
    return np.asarray(layer, np.float32) / 255


def compose(k: int) -> np.ndarray:
    t = EPOCH + k * DT
    lv, disk, ft, _ = SRC.frame(k, SIZE)
    img = look.tone(lv, WL, TONE, 0.0, disk, SIZE / 1024)
    img = look.overlay(img, ft, disk, FEATURES, PREDICTIONS, scale=SIZE / 1024)
    canvas = np.zeros((H, W, 3), np.float32)
    canvas[TOP:TOP + SIZE, LEFT:LEFT + SIZE] = img * look.edge_fade(SIZE, 80)[..., None]
    canvas = look.stamp(canvas, t, 64, 60)
    return canvas * (1 - TEXT[..., 3:4]) + TEXT[..., :3] * TEXT[..., 3:4]


def render(k: int) -> bytes:
    rng = np.random.default_rng(k)  # dither, moving like grain
    q = np.floor(np.clip(compose(k), 0, 1) * 255 + rng.random((H, W, 3), dtype=np.float32))
    return np.clip(q, 0, 255).astype(np.uint8).tobytes()


def encode(ks: list[int], out: Path) -> None:
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
           "-preset", "slow", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with ProcessPoolExecutor(args.workers) as pool:  # forked after the globals are set
        for raw in pool.map(render, ks, chunksize=2):
            proc.stdin.write(raw)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    started = time.time()
    SRC = Hires(str(args.store), WL, EPOCH, DT, START, END)
    PREDICTIONS.extend(ol.load(START, END, field_cache="data/processed/rotation/fields",
                               workers=args.workers))
    TEXT = captions()
    k0, k1 = int(np.ceil((START - EPOCH) / DT)), int(np.ceil((END - EPOCH) / DT))
    ks = list(range(k0, k1))
    how = pd.Series([("observed" if SRC.good(k) else "gap")
                     for k in ks]).value_counts().to_dict()
    excluded = SRC.index[~SRC.index["good"]]
    print(f"{len(ks)} frames: {how}; excluded by QUALITY in the window: "
          f"{int(((excluded.index >= k0) & (excluded.index < k1)).sum())}; "
          f"setup {time.time() - started:.0f} s", flush=True)
    params = {"start": str(START), "end": str(END), "version": args.version, "wl": WL,
              "features": list(FEATURES), "tone": TONE, "tones_from": str(args.tones_from),
              "store": str(args.store), "size": SIZE, "decode_reduce": 1, "crf": args.crf,
              "clock": CLOCK, "frames": len(ks), "counts": how,
              "excluded_quality": {str(k): int(q) for k, q in excluded["quality"].items()}}
    with Studio("rotation").run(f"single-{args.name}", params=params, seed=0) as run:
        run.ledger.record("source", kind="selection",
                          note="Helioviewer static JP2 archive, AIA level 1.5, 4096 px, the "
                               "file nearest each film time (shard store); QUALITY bits "
                               "excluded as in the training cache QC (bit 30, set on every "
                               "Helioviewer frame, is not excluded)")
        run.ledger.record("decode", kind="transform",
                          note="JPEG2000 level 1 (2048 px); Helioviewer byte scaling inverted "
                               "to DN/s; INTER_AREA to the panel; log10; degradation as the "
                               "triptych")
        run.ledger.record("tone", kind="transform", tone=TONE,
                          note=f"the triptych's tones for {WL} A, from {args.tones_from}")
        run.ledger.record("gaps", kind="repair",
                          note="excluded or missing frames: nearest good frames within 12 h "
                               "carried by Howard rotation and blended linearly")
        run.ledger.record("outlines", kind="addition",
                          note="daily model predictions carried by differential rotation, "
                               "as the triptych")
        out = run.path(f"{args.name}.mp4")
        t0 = time.time()
        encode(ks, out)
        print(f"encoded {len(ks)} frames in {time.time() - t0:.0f} s", flush=True)
        hd = run.path(f"{args.name}-1080p.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i",
                        str(out), "-vf", "scale=1920:1080:flags=lanczos", "-c:v", "libx264",
                        "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(hd)], check=True)
        mid = ks[len(ks) // 2]
        still = np.frombuffer(render(mid), np.uint8).reshape(H, W, 3)
        Image.fromarray(still).save(run.path("mid-frame.png"))
        review.review_set(still.astype(np.float32) / 255, run.path("review"))
        print(out, hd, f"{len(ks) / FPS:.1f} s", flush=True)
