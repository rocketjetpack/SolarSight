"""Build the NSSC coronal-hole training cache (NSSC masks on the daily-sweep frames).

Run from the repository root after scripts/build_daily_cache.py, with the NSSC CH masks
unpacked from the Science Data Bank archive (doi:10.57760/sciencedb.space.03541):

    python scripts/build_nssc_cache.py                # data/processed/nssc_v1
    python scripts/build_nssc_cache.py --limit 50     # a trial (no split lists written)
"""

import argparse
from pathlib import Path

from solarsight.config import NsscCacheConfig, load_config
from solarsight.preprocessing.nssc_cache import build_nssc_cache

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", type=Path, default=Path("configs/nssc_cache.yaml"))
parser.add_argument("--limit", type=int, help="first N masks only")
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()

out = build_nssc_cache(load_config(args.config, NsscCacheConfig), limit=args.limit,
                       overwrite=args.overwrite)
print("wrote", out)
print((out / "report.json").read_text())
