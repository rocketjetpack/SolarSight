"""Fetch AIA synoptic FITS from JSOC: level 1.5, 1024 px at 2.4"/px, 2-minute cadence.

See solarsight.data.aia_synoptic for the product (DN per 0.6" pixel; ``read`` divides by
EXPTIME; full dynamic range). One file: ~1.25 MB (171 A); all seven EUV channels at one time
~7 MB. Downloads run in parallel (--workers) under one throughput limit (--max-mbps, MB/s).

Selection, per wavelength, from each hour directory's listing:
- ``--cadence 2`` (default): every file in [start, end);
- ``--cadence N``: the file nearest each time start + k*N minutes, within N/2;
- ``--times FILE``: the file nearest each ISO time in FILE (one per line), within --tolerance.
Files land in <out>/YYYY/MM/DD/<name>; each request is appended to <out>/manifest.json with
its purpose. Resumable: files already on disk are skipped; files are checked to be whole FITS
files and written atomically.

    python scripts/fetch_aia_synoptic.py --start 2015-03-28 --end 2015-04-02 --wavelengths 171 \\
        --purpose "rotation pilot" --max-mbps 40
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from solarsight.data import aia_synoptic as syn
from solarsight.data.download import Downloader
from solarsight.data.helioviewer import build_session
from solarsight.io import atomic_write

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--start", help="UTC, inclusive")
parser.add_argument("--end", help="UTC, exclusive")
parser.add_argument("--times", type=Path, help="file of ISO times (one per line)")
parser.add_argument("--wavelengths", type=int, nargs="+", default=[171])
parser.add_argument("--cadence", type=float, default=2.0, help="minutes (2 = every file)")
parser.add_argument("--tolerance", type=float, default=6.0, help="minutes, with --times")
parser.add_argument("--out", type=Path, default=Path("data/raw/aia_synoptic"))
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--max-mbps", type=float, default=40.0, help="throughput limit, MB/s")
parser.add_argument("--purpose", required=True)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
if not args.times and not (args.start and args.end):
    parser.error("give --start and --end, or --times")

local = threading.local()


def session():
    if not hasattr(local, "session"):
        local.session = build_session()
    return local.session


if args.times:
    targets = pd.DatetimeIndex(pd.to_datetime(
        [x.strip() for x in args.times.read_text().splitlines() if x.strip()], utc=True))
    tolerance = pd.Timedelta(minutes=args.tolerance)
    hours = sorted({h for t in targets
                    for h in ((t - tolerance).floor("h"), (t + tolerance).floor("h"))})
else:
    start, end = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
    hours = list(pd.date_range(start.floor("h"), end, freq="h", inclusive="left"))
    targets = None
    if args.cadence > 2:
        targets = pd.date_range(start, end, freq=pd.Timedelta(minutes=args.cadence),
                                inclusive="left")
        tolerance = pd.Timedelta(minutes=args.cadence / 2)

with ThreadPoolExecutor(args.workers) as pool:
    files = pd.concat(list(pool.map(lambda h: syn.listing(session(), h), hours)),
                      ignore_index=True)
files["time"] = pd.to_datetime(files["time"], utc=True)
files = files[files["wavelength"].isin(args.wavelengths)]
if targets is None:
    files = files[(files["time"] >= start) & (files["time"] < end)]
else:
    files = syn.nearest(files, targets, tolerance)
files = files.sort_values(["time", "wavelength"]).reset_index(drop=True)

counts = files.groupby("wavelength").size().to_dict()
print(f"{len(files)} files {counts} from {len(hours)} hour listings", flush=True)
if args.dry_run:
    raise SystemExit
downloader = Downloader(args.workers, args.max_mbps,
                        progress=lambda r, n: print(f"{r.fetched + r.skipped}/{n}: "
                                                    f"{r.summary()}", flush=True))
report = downloader.fetch_many(syn.item(r.name, r.time, args.out)
                               for r in files.itertuples(index=False))

manifest_path = args.out / "manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
    "source": syn.BASE, "note": "JSOC AIA synoptic: level 1.5, 1024 px, 2.4\"/px, DN per 0.6\" "
    "pixel (divide by EXPTIME)", "requests": []}
manifest["requests"].append({
    "purpose": args.purpose, "requested": datetime.now(UTC).isoformat(),
    "start": args.start, "end": args.end, "times": str(args.times) if args.times else None,
    "wavelengths": args.wavelengths, "cadence_minutes": args.cadence, "files": len(files),
    "fetched": report.fetched, "bytes": report.bytes, "max_mb_per_s": args.max_mbps,
    "failed": [f"{u}: {e}" for u, e in report.failed]})
args.out.mkdir(parents=True, exist_ok=True)
atomic_write(manifest_path, json.dumps(manifest, indent=2).encode())
print(report.summary(), "->", args.out)
