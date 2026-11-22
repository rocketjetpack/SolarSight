"""Fetch the Helioviewer JP2 frame nearest 00:00 UT on every day, all 7 AIA EUV channels.

Run from the repository root:

    python scripts/fetch_daily_frames.py                         # 2010-05-13 .. today
    python scripts/fetch_daily_frames.py --start 2014-01-01 --end 2014-01-07   # a trial

Resumable: interrupt and run again to continue. Frames go to data/raw/helioviewer/ (shared
with the annotation fetch, so existing frames are reused); outcomes go to
data/manifests/daily_helioviewer.jsonl.
"""

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from solarsight.data.daily_frames import (
    AIA_EUV_WAVELENGTHS,
    AIA_FIRST_DAY,
    daily_dates,
    fetch_daily_frames,
)
from solarsight.data.frame_store import FrameStore

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--start", type=date.fromisoformat, default=AIA_FIRST_DAY)
parser.add_argument("--end", type=date.fromisoformat, default=datetime.now(UTC).date())
parser.add_argument("--hour", type=int, default=0, help="UT hour requested each day")
parser.add_argument("--wavelengths", type=int, nargs="+", default=list(AIA_EUV_WAVELENGTHS))
parser.add_argument("--workers", type=int, default=3)
parser.add_argument("--tolerance-hours", type=float, default=6.0)
parser.add_argument("--retry-failed", action="store_true")
parser.add_argument("--store", type=Path, default=Path("data/raw/helioviewer"))
parser.add_argument("--manifest", type=Path, default=Path("data/manifests/daily_helioviewer.jsonl"))
args = parser.parse_args()

stats = fetch_daily_frames(
    daily_dates(args.start, args.end, args.hour), args.wavelengths, FrameStore(args.store),
    args.manifest, workers=args.workers, tolerance=timedelta(hours=args.tolerance_hours),
    retry_failed=args.retry_failed,
)
print(f"[sweep] finished: downloaded {stats.downloaded}, reused {stats.reused}, "
      f"skipped {stats.skipped}, failed {stats.failed} (no frame {stats.no_frame})", flush=True)
