"""Copy a daily cache with each frame's Helioviewer byte scaling read from its file.

Helioviewer's first AIA files (June 2010 - 31 January 2011) are byte-scaled differently from
later ones (solarsight.preprocessing.intensity, "Early files"). Caches built before that was
handled decoded them with the later scaling, which compressed their contrast (193 Å to 56%).
This writes a new cache with per-frame scalings and the frame QC redone, sharing the images
(hard links); nothing is re-registered. Stored model predictions are not copied.

Run from the repository root:

    python scripts/rescale_daily_cache.py          # data/processed/daily_v1 -> daily_v2
"""

import argparse
from pathlib import Path

from solarsight.config import PreprocessConfig, load_config
from solarsight.preprocessing.daily_cache import rescale_daily_cache

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--source", type=Path, default=Path("data/processed/daily_v1"))
parser.add_argument("--out", type=Path, default=Path("data/processed/daily_v2"))
parser.add_argument("--config", type=Path, default=Path("configs/preprocess.yaml"))
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()

out = rescale_daily_cache(args.source, args.out, load_config(args.config, PreprocessConfig),
                          workers=args.workers, overwrite=args.overwrite)
print("wrote", out)
print((out / "report.json").read_text())
