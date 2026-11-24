"""Fetch 4096 px AIA JP2s from Helioviewer's static archive, month by month.

See solarsight.data.helioviewer_archive for the product (8-bit, Helioviewer's byte scaling,
~1.08 MB a file, FITS keywords inside). Downloads run in parallel (--workers) under one
throughput limit (--max-mbps, MB/s); Helioviewer is a small project's server, so keep both modest.

Selection, per wavelength, from each channel-day listing:
- ``--cadence N``: the file nearest each time start + k*N minutes, within N/2;
- ``--clock DIR``: a film clock (DIR/clock.json from art/rotation/stack.py) and ``--per-frame``
  M: the files nearest each film frame's M evenly spaced sample times (M=1: the film time).
Storage:
- with ``--store DIR`` (recommended for bulk data, e.g. on Ceph): each month is downloaded to the
  local staging folder --out, then each wavelength's files are packed into one shard of the
  store (solarsight.data.shards), ``aia_<wl>_<YYYY-MM>``, whose manifest part lists each file's
  time, wavelength and the film time (target) it was chosen for; every member is checked
  against its SHA-256 before the staged files are deleted (--keep-staging keeps them). A month
  whose shards are all in the store is skipped. Read a frame with
  ``ShardStore(DIR).read("aia_171_2024-05/<name>")`` and decode the bytes with
  ``preprocessing.decode.decode_jp2(data, reduce=1)`` (2048 px).
- without it: files stay in <out>/aia/<wl>/<YYYY>/<MM>/<name>, and
  <out>/manifests/<tag>/<YYYY-MM>.parquet lists each month's files (written last).
Stops before free disk (of the staging folder) falls under --min-free-gb.

    python scripts/fetch_helioviewer_jp2.py --start 2024-01 --end 2026-01 \\
        --wavelengths 171 193 304 --clock data/processed/rotation/30fps-30s --per-frame 1 \\
        --store /mnt/ceph/users/<me>/solarsight/raw/helioviewer_4096 --purpose "rotation film"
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
from solarsight.data.shards import ShardStore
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
parser.add_argument("--store", type=Path, help="shard store for the files (see above)")
parser.add_argument("--keep-staging", action="store_true", help="with --store: keep --out files")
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


class MonthStore:
    """The shard store, one shard per wavelength and month."""

    def __init__(self, root: Path):
        self.shards = ShardStore(root)

    @staticmethod
    def name(wl: int, month: str) -> str:
        return f"aia_{wl}_{month}"

    def has_month(self, month: str) -> bool:
        return all(self.shards.has_shard(self.name(wl, month)) for wl in args.wavelengths)

    def write_month(self, month: str, files: pd.DataFrame) -> None:
        for wl, group in files.groupby("wavelength"):
            paths = [hva.local_path(args.out, r.name, r.time, wl)
                     for r in group.itertuples(index=False)]
            meta = group.rename(columns={"name": "member"})[["member", "time", "wavelength",
                                                             "target"]]
            self.shards.write_shard(self.name(wl, month), list(zip(meta["member"], paths)),
                                    meta=meta)  # every member checked before this returns
            if not args.keep_staging:
                for p in paths:
                    p.unlink(missing_ok=True)


store = MonthStore(args.store) if args.store else None
downloader = Downloader(args.workers, args.max_mbps)
for period in pd.period_range(args.start, pd.Period(args.end, "M") - 1, freq="M"):
    month = f"{period:%Y-%m}"
    done = manifests / f"{month}.parquet"
    if (store.has_month(month) if store else done.exists()):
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
    kept = chosen[~chosen["name"].isin(failed)]
    if store:
        store.write_month(month, kept)
    else:
        manifests.mkdir(parents=True, exist_ok=True)
        tmp = manifests / f".{month}.parquet"
        kept.to_parquet(tmp)
        tmp.rename(done)
    log_dir = args.store or manifests  # store mode: the log lives with the shards
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "log.jsonl", "a") as log:
        log.write(json.dumps({"month": month, "purpose": args.purpose, "files": len(chosen),
                              "bytes": report.bytes, "seconds": round(time.time() - started),
                              "max_mb_per_s": args.max_mbps,
                              "finished": datetime.now(UTC).isoformat(),
                              "failed": [f"{u}: {e}" for u, e in report.failed]}) + "\n")
    print(f"{month}: {report.summary()}", flush=True)
if not args.dry_run:
    readme_dir = args.store or args.out
    readme_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(readme_dir / "README.json", json.dumps({
        "source": hva.BASE, "module": "solarsight.data.helioviewer_archive",
        "layout": ("shard store (solarsight.data.shards): aia_<wl>_<YYYY-MM>.zip + manifest/"
                   if args.store else "aia/<wl>/<YYYY>/<MM>/<name>.jp2"),
        "note": "Helioviewer 8-bit JP2, 4096 px: invert the byte scaling; bytes 0 and 255 are "
                "bounds; FITS keywords are embedded"}, indent=2).encode())
