"""Review Drift as stills: frames pulled from the encoded film at even intervals, plus a 1:1
crop of one frame; then stamp the colophon beside the film.

Run (repo root): PYTHONPATH=art/tracks .venv/bin/python art/tracks/review_film.py <run_dir>
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from solarsight.art import review
from solarsight.art.animate import ffmpeg_exe
from solarsight.art.studio import Colophon

run_dir = Path(sys.argv[1])
film = run_dir / "tracks.mp4"
out = run_dir / "review"
out.mkdir(exist_ok=True)
import imageio_ffmpeg  # noqa: E402

n_frames, secs = imageio_ffmpeg.count_frames_and_secs(str(film))
picks = np.linspace(2, secs - 1, 16)
frames, labels = [], []
for k, t in enumerate(picks):
    p = out / f"frame_{k:02d}.png"
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(film),
                    "-frames:v", "1", str(p)], check=True)
    frames.append(np.asarray(Image.open(p).convert("RGB")))
    labels.append(f"{t:.0f} s")
review.contact_sheet(frames, labels, columns=4).save(out / "film_sheet.png")
mid = frames[len(frames) // 2]
h, w = mid.shape[:2]
Image.fromarray(mid[h // 2 - 400:h // 2 + 300, w // 2 - 350:w // 2 + 350]).save(out / "crop_1to1.png")

rec = json.loads((run_dir / "run.json").read_text())
info = {k: rec[k] for k in ("id", "piece", "name", "started", "seed", "params", "git_revision",
                            "git_dirty", "sketch")}
statement = Path("art/tracks/statement_drift.md").read_text().split("\n\n")[2].replace("\n", " ")
col = Colophon(title="Drift", mode="documentary", statement=statement, data=rec["inputs"],
               ledger=rec["ledger"], run=info)
(run_dir / "colophon.txt").write_text(col.to_text())
print(f"{n_frames} frames, {secs:.0f} s; review in {out}")
