"""Stage 6: review the film as stills.

- 1:1 review sets of key holds (crops confined to the mosaic's footprint)
- frames pulled from the encoded 4K and 1080p films at the same moments, side by side with
  the lossless hold, to check compression (banding, blocking, chroma)

Run (repo root): PYTHONPATH=art/passage .venv/bin/python art/passage/review_film.py <run_dir>
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from film import FPS, HOLD, TRANS
from solarsight.art import review
from solarsight.art.animate import ffmpeg_exe

run_dir = Path(sys.argv[1])
holds = sorted((run_dir / "holds").glob("*.png"))
KEY = ["00_input", "02_layer1", "05_layer4", "08_decoder3", "10_decoder5", "11_logits"]


def footprint(img: np.ndarray) -> np.ndarray:
    bg = img[0, 0]
    return np.any(np.abs(img.astype(int) - bg.astype(int)) > 2, axis=-1)


out = run_dir / "review"
for h in holds:
    if h.stem not in KEY:
        continue
    img = np.asarray(Image.open(h).convert("RGB"))
    review.review_set(img, out / h.stem, mask=footprint(img))

# Compare encoded frames with the lossless hold at the middle of each key hold.
pairs, labels = [], []
for h in holds:
    if h.stem not in ("05_layer4", "10_decoder5"):
        continue
    i = int(h.stem[:2])
    t = (i * (HOLD + TRANS) + HOLD // 2) / FPS
    hold = np.asarray(Image.open(h).convert("RGB"))
    m = footprint(hold)
    ys, xs = np.nonzero(m)
    cy, cx = int(ys.mean()), int(xs.mean())
    box = (cy - 150, cx - 150, cy + 150, cx + 150)
    for name in ("narrows_4k.mp4", "narrows_1080p.mp4"):
        png = out / f"frame_{h.stem}_{name}.png"
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i",
                        str(run_dir / name), "-frames:v", "1", str(png)], check=True)
        f = np.asarray(Image.open(png).convert("RGB"))
        if f.shape[0] != hold.shape[0]:  # 1080p: compare at its own scale
            f = np.asarray(Image.fromarray(f).resize(hold.shape[1::-1], Image.NEAREST))
        pairs.append(f[box[0]:box[2], box[1]:box[3]])
        labels.append(f"{h.stem} {name}")
    pairs.append(hold[box[0]:box[2], box[1]:box[3]])
    labels.append(f"{h.stem} lossless hold")
review.contact_sheet(pairs, labels, columns=3, max_width=3 * 300 + 32).save(
    out / "encode_vs_hold_1to1.png")
print("review written to", out)
