"""Track coronal holes through the stored daily predictions of the archive sweep.

    python scripts/track_holes.py                       # whole archive
    python scripts/track_holes.py --start 2024-01-01 --end 2024-12-31 --out outputs/tracks/2024
    python scripts/track_holes.py --update              # add days after the catalogue's last

Reads <daily>/predictions_<run>.npy (scripts/daily_inference.py) and writes a catalogue to
<out> (solarsight.tracking.store): observations, tracks, events and links as parquet, plus
the state to continue it. Tracks of model predictions, not observations.
"""

import argparse
import time
from pathlib import Path

from tqdm import tqdm

from solarsight.config import TrackingConfig
from solarsight.tracking import Tracker
from solarsight.tracking.sources import StoredPredictions

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--daily", type=Path, default=Path("data/processed/daily_v2"))
parser.add_argument("--run", default="scss_nssc_heads_s42")
parser.add_argument("--out", type=Path, help="default outputs/tracks/<run>")
parser.add_argument("--start", help="first requested date (default: the archive's first)")
parser.add_argument("--end", help="last requested date (default: the archive's last)")
parser.add_argument("--update", action="store_true", help="continue the catalogue in --out")
parser.add_argument("--rotation", choices=["carrington", "howard"], default="carrington")
args = parser.parse_args()

out = args.out or Path("outputs/tracks") / args.run
source = StoredPredictions(args.daily, args.run)
if args.update:
    tracker = Tracker.load(out)
    start = args.start or tracker.last["date"]
else:
    if (out / "state.json").exists():
        raise SystemExit(f"{out} holds a catalogue: pass --update to extend it, or another --out")
    tracker = Tracker(TrackingConfig(rotation=args.rotation), source=source.source)
    start = args.start
days = source.samples["date"]
total = int(((days >= (start or "")) & (days <= (args.end or "9999"))).sum())
began = time.time()
for frame in tqdm(source.frames(start, args.end), total=total, unit="day"):
    tracker.update(frame)
tracker.save(out)
tracks = tracker.result()
print(tracks)
print(f"{total} days in {time.time() - began:.0f} s; skipped (unusable): {len(tracker.skipped)}; "
      f"wrote {out}/")
