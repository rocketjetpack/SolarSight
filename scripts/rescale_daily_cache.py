"""Copy a daily or filament cache with each frame's Helioviewer byte scaling read from its file.

Helioviewer's first AIA files (June 2010 - 31 January 2011) are byte-scaled differently from
later ones (solarsight.preprocessing.intensity, "Early files"). Caches built before that was
handled decoded them with the later scaling, which compressed their contrast (193 Å to 56%).
This writes a new cache with per-frame scalings and the frame QC redone, sharing the images
(hard links); nothing is re-registered. Stored model predictions are not copied.

A filament cache keeps its samples, splits, labels and annotator votes; its split lists are
written to data/splits/<out name>.json as the cache build does.

Run from the repository root:

    python scripts/rescale_daily_cache.py          # data/processed/daily_v1 -> daily_v2
    python scripts/rescale_daily_cache.py --source data/processed/magfilo_v1 \
        --out data/processed/magfilo_v2
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from solarsight.config import PreprocessConfig, load_config
from solarsight.preprocessing.daily_cache import rescale_daily_cache

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--source", type=Path, default=Path("data/processed/daily_v1"))
parser.add_argument("--out", type=Path, default=Path("data/processed/daily_v2"))
parser.add_argument("--config", type=Path, default=Path("configs/preprocess.yaml"))
parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()

out = rescale_daily_cache(args.source, args.out, load_config(args.config, PreprocessConfig),
                          workers=args.workers, overwrite=args.overwrite)
print("wrote", out)
print((out / "report.json").read_text())
if json.loads((out / "preprocess_config.json").read_text())["kind"] == "filament":
    samples = pd.read_parquet(out / "samples.parquet")
    lists = {n: samples.loc[samples.split == n, "sample_id"].tolist()
             for n in ("train", "validation", "test")}
    (args.splits_dir / f"{out.name}.json").write_text(json.dumps(lists, indent=2))
    print("wrote", args.splits_dir / f"{out.name}.json")
