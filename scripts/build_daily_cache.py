"""Build the daily-sweep preprocessing cache (training format, training normalisation).

Run from the repository root after scripts/fetch_daily_frames.py:

    python scripts/build_daily_cache.py                 # data/processed/daily_v1
    (caches built before 2026-11-30: scripts/rescale_daily_cache.py adds per-frame byte
    scalings, see intensity.frame_scaling)
    python scripts/build_daily_cache.py --limit 30      # a trial
"""

import argparse
from pathlib import Path

from solarsight.config import PreprocessConfig, load_config
from solarsight.preprocessing.daily_cache import build_daily_cache

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--manifest", type=Path, default=Path("data/manifests/daily_helioviewer.jsonl"))
parser.add_argument("--train-cache", type=Path, default=Path("data/processed/scss_net_v2"))
parser.add_argument("--out", type=Path, default=Path("data/processed/daily_v1"))
parser.add_argument("--config", type=Path, default=Path("configs/preprocess.yaml"))
parser.add_argument("--workers", type=int, default=16)
parser.add_argument("--limit", type=int)
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()

out = build_daily_cache(args.manifest, args.train_cache, args.out,
                        load_config(args.config, PreprocessConfig), workers=args.workers,
                        limit=args.limit, progress=True, overwrite=args.overwrite)
print("wrote", out)
print((out / "report.json").read_text())
