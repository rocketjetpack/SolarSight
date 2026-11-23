"""Fetch 4096 px AIA JP2s from Helioviewer's static archive, month by month.

See solarsight.data.helioviewer_archive for the product (8-bit, Helioviewer's byte scaling,
~1.08 MB a file, FITS keywords inside). Downloads run in parallel (--workers) under one
throughput limit (--max-mbps, MB/s); Helioviewer is a small project's server, so keep both modest.

Selection, per wavelength, from each channel-day listing:
- ``--cadence N``: the file nearest each time start + k*N minutes, within N/2;
- ``--clock DIR``: a film clock (DIR/clock.json from art/rotation/stack.py) and ``--per-frame``
  M: the files nearest each film frame's M evenly spaced sample times (M=1: the film time).
Files land in <out>/aia/<wl>/<YYYY>/<MM>/<name>; <out>/manifests/<tag>/<YYYY-MM>.parquet lists
each month's files (target, wavelength, name, time) and is written last, so finished months are
skipped. Stops before free disk falls under --min-free-gb.

    python scripts/fetch_helioviewer_jp2.py --start 2024-01 --end 2026-01 --wavelengths 171 \\
        --clock data/processed/rotation/30fps-30s --per-frame 1 --purpose "rotation film, 4096"
"""

import argparse
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.data import helioviewer_archive as hva
from solarsight.data.archive import nearest
from solarsight.data.download import Downloader
from solarsight.data.helioviewer import build_session
from solarsight.io import atomic_write

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--start", required=True, help="first month, YYYY-MM")
parser.add_argument("--end", required=True, help="month after the last, YYYY-MM")
parser.add_argument("--wavelengths", type=int, nargs="+", default=[171])
parser.add_argument("--cadence", type=float, help="minutes")
parser.add_argument("--clock", type=Path, help="directory holding a film's clock.json")
parser.add_argument("--per-frame", type=int, default=1)
parser.add_argument("--out", type=Path, default=Path("data/raw/helioviewer_4096"))
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--max-mbps", type=float, default=20.0, help="throughput limit, MB/s")
parser.add_argument("--min-free-gb", type=float, default=60.0)
parser.add_argument("--purpose", required=True)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
if (args.cadence is None) == (args.clock is None):
    parser.error("give one of --cadence or --clock")

if args.clock:
    clock = json.loads((args.clock / "clock.json").read_text())
    epoch, dt = pd.Timestamp(clock["epoch"]), pd.Timedelta(minutes=clock["dt_minutes"])
    m = args.per_frame
    tolerance = max(dt / (2 * m), pd.Timedelta(minutes=2))
    tag = f"{args.clock.name}-n{m}"
else:
    tolerance = pd.Timedelta(minutes=args.cadence / 2)
    tag = f"cadence{args.cadence:g}min"
manifests = args.out / "manifests" / tag
local = threading.local()


def session():
    if not hasattr(local, "session"):
        local.session = build_session()
    return local.session


def targets_in(m0: pd.Timestamp, m1: pd.Timestamp) -> pd.DatetimeIndex:
    if args.clock:
        ks = np.arange(int(np.ceil((m0 - epoch) / dt)), int(np.ceil((m1 - epoch) / dt)))
        offsets = (np.arange(m) + 0.5) / m - 0.5  # in units of dt, around each film time
        return pd.DatetimeIndex([epoch + k * dt + o * dt for k in ks for o in offsets])
    return pd.date_range(m0, m1, freq=pd.Timedelta(minutes=args.cadence), inclusive="left")


downloader = Downloader(args.workers, args.max_mbps)
for period in pd.period_range(args.start, pd.Period(args.end, "M") - 1, freq="M"):
    month = f"{period:%Y-%m}"
    done = manifests / f"{month}.parquet"
    if done.exists():
        print(f"{month}: done already", flush=True)
        continue
    free = shutil.disk_usage(args.out if args.out.exists() else ".").free / 1e9
    if free < args.min_free_gb and not args.dry_run:
        raise SystemExit(f"{month}: only {free:.0f} GB free; stopping")
    m0 = period.start_time.tz_localize("UTC")
    m1 = (period + 1).start_time.tz_localize("UTC")
    started = time.time()
    targets = targets_in(m0, m1)
    days = pd.date_range((m0 - tolerance).normalize(), (m1 + tolerance).normalize(), freq="D")
    with ThreadPoolExecutor(args.workers) as pool:
        listed = pd.concat(list(pool.map(lambda dw: hva.listing(session(), *dw),
                                         [(d, w) for d in days for w in args.wavelengths])),
                           ignore_index=True)
    chosen = nearest(listed, targets, tolerance)
    missing = len(targets) * len(args.wavelengths) - len(chosen)
    print(f"{month}: {len(targets)} targets, {len(chosen)} files ({len(chosen) * 1.08e-3:.1f} GB "
          f"est.), {missing} targets without a file within {tolerance}", flush=True)
    if args.dry_run:
        continue
    report = downloader.fetch_many(hva.item(r.name, r.time, r.wavelength, args.out)
                                   for r in chosen.itertuples(index=False))
    failed = {u.rsplit("/", 1)[1] for u, _ in report.failed}
    manifests.mkdir(parents=True, exist_ok=True)
    tmp = manifests / f".{month}.parquet"
    chosen[~chosen["name"].isin(failed)].to_parquet(tmp)
    tmp.rename(done)
    with open(manifests / "log.jsonl", "a") as log:
        log.write(json.dumps({"month": month, "purpose": args.purpose, "files": len(chosen),
                              "bytes": report.bytes, "seconds": round(time.time() - started),
                              "max_mb_per_s": args.max_mbps,
                              "finished": datetime.now(UTC).isoformat(),
                              "failed": [f"{u}: {e}" for u, e in report.failed]}) + "\n")
    print(f"{month}: {report.summary()}", flush=True)
if not args.dry_run:
    atomic_write(args.out / "README.json", json.dumps({
        "source": hva.BASE, "module": "solarsight.data.helioviewer_archive",
        "note": "Helioviewer 8-bit JP2, 4096 px: invert the byte scaling; bytes 0 and 255 are "
                "bounds; FITS keywords are embedded"}, indent=2).encode())
