"""Build the MAGFiLO filament training cache (labels on AIA frames, training layout).

Run from the repository root, after scripts/fetch_magfilo_aia.py and convert_magfilo.py:

    python scripts/build_filament_cache.py --limit 20     # a trial (doesn't write splits)
    python scripts/build_filament_cache.py --overwrite    # the full cache

Writes data/processed/<name>/ and data/splits/<name>.json (configs/filament_cache.yaml).
"""

import argparse
import json
from pathlib import Path

from solarsight.config import FilamentCacheConfig, load_config
from solarsight.preprocessing.filament_cache import build_filament_cache

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", type=Path, default=Path("configs/filament_cache.yaml"))
parser.add_argument("--workers", type=int, default=16)
parser.add_argument("--limit", type=int)
parser.add_argument("--name", help="override the cache name (e.g. for a trial)")
parser.add_argument("--overwrite", action="store_true")
args = parser.parse_args()

config = load_config(args.config, FilamentCacheConfig)
if args.name:
    config = config.model_copy(update={"name": args.name})
out = build_filament_cache(config, workers=args.workers, limit=args.limit, progress=True,
                           overwrite=args.overwrite)
print(out)
print(json.dumps(json.loads((out / "report.json").read_text()), indent=2))
