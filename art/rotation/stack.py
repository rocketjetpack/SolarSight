"""Stacks for long films: month by month, fetch the synoptic files each film frame needs,
compose the film frames (frames.py: shutterN average, gap fill), store them, delete the raw.

Film clock: --fps and --rot (film seconds per 27.2753-day rotation) give DT; film frame k is at
EPOCH + k*DT, so frame indices run on across months (keep --epoch fixed for one film). For a
month [m0, m1) and a wavelength: the frames with times in [m0, m1); each needs the files
nearest its N sample times; files are also fetched for frames within 13 h either side, so gap
frames at the month's edges find neighbours (frames.GAP_MAX = 12 h).

Output, <root>/<clock>/<wavelength>/:
  <YYYY-MM>.npy      (n, 1024, 1024) float16 log10(DN/s), NOT degradation-corrected (missing
                     frames are NaN)
  <YYYY-MM>.parquet  k, time, cx, cy, radius, how (observed/filled/missing), n; written last,
                     so it marks the month done (resumable)
<root>/<clock>/stack_log.jsonl: one line per month (files, bytes, seconds, counts, failures).
Raw files go to --raw and are deleted once the month is stored (unless --keep-raw). Downloads:
solarsight.data.download.Downloader, --threads workers under --max-mbps.

    python art/rotation/stack.py --start 2024-05 --end 2024-06 --fps 30 --rot 30
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "art/rotation")
from frames import compose, sample_times  # noqa: E402

from solarsight.data import aia_synoptic as syn  # noqa: E402
from solarsight.data.download import Downloader  # noqa: E402
from solarsight.data.helioviewer import build_session  # noqa: E402
from solarsight.io import atomic_write  # noqa: E402

PERIOD = 27.2753
MARGIN = pd.Timedelta(hours=13)
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--start", required=True, help="first month, YYYY-MM")
parser.add_argument("--end", required=True, help="month after the last, YYYY-MM")
parser.add_argument("--epoch", default="2024-01-01", help="film frame 0 (UTC)")
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--rot", type=float, default=30.0, help="film seconds per rotation")
parser.add_argument("--variant", default="shutter4")
parser.add_argument("--wavelengths", type=int, nargs="+", default=[171, 193, 304])
parser.add_argument("--root", type=Path, default=Path("data/processed/rotation"))
parser.add_argument("--raw", type=Path, default=Path("data/raw/aia_synoptic_stack"))
parser.add_argument("--workers", type=int, default=24)
parser.add_argument("--threads", type=int, default=8, help="concurrent downloads")
parser.add_argument("--max-mbps", type=float, default=40.0, help="download limit, MB/s")
parser.add_argument("--min-free-gb", type=float, default=40.0)
parser.add_argument("--keep-raw", action="store_true")
args = parser.parse_args()

EPOCH = pd.Timestamp(args.epoch, tz="UTC")
DT = pd.Timedelta(days=PERIOD / (args.fps * args.rot))
M = int(args.variant[len("shutter"):])
CLOCK = f"{args.fps}fps-{args.rot:g}s"
OUT = args.root / CLOCK
FILES: dict[int, pd.DataFrame] = {}
DOWNLOADER = Downloader(args.threads, args.max_mbps)
local = threading.local()


def session():
    if not hasattr(local, "session"):
        local.session = build_session()
    return local.session


def frames_in(t0: pd.Timestamp, t1: pd.Timestamp) -> range:
    return range(int(np.ceil((t0 - EPOCH) / DT)), int(np.ceil((t1 - EPOCH) / DT)))


def job(item):
    wl, k = item
    t = EPOCH + k * DT
    dn, disk, how, n = compose(t, FILES[wl], DT, args.variant)
    if dn is None:
        return wl, k, None, (np.nan, np.nan, np.nan), how, 0
    v = np.log10(np.maximum(dn, 1e-3)).astype(np.float16)
    return wl, k, v, (disk.cx, disk.cy, disk.radius), how, n


def month(period: pd.Period) -> None:
    m0 = period.start_time.tz_localize("UTC")
    m1 = (period + 1).start_time.tz_localize("UTC")
    tag = f"{period:%Y-%m}"
    todo = [wl for wl in args.wavelengths if not (OUT / str(wl) / f"{tag}.parquet").exists()]
    if not todo:
        print(f"{tag}: done already", flush=True)
        return
    free = shutil.disk_usage(args.root.resolve().anchor if not args.root.exists()
                             else args.root).free / 1e9
    if free < args.min_free_gb:
        raise SystemExit(f"{tag}: only {free:.0f} GB free; stopping")
    started = time.time()
    hours = list(pd.date_range((m0 - MARGIN).floor("h"), m1 + MARGIN, freq="h",
                               inclusive="left"))
    with ThreadPoolExecutor(args.threads) as pool:
        listed = pd.concat(list(pool.map(lambda h: syn.listing(session(), h), hours)),
                           ignore_index=True)
    listed["time"] = pd.to_datetime(listed["time"], utc=True)
    ks = frames_in(m0, m1)
    margin_ks = frames_in(m0 - MARGIN, m1 + MARGIN)
    targets = [s for k in margin_ks for s in sample_times(EPOCH + k * DT, DT, M)]
    wanted = syn.nearest(listed[listed["wavelength"].isin(todo)], targets, DT / (2 * M))
    report = DOWNLOADER.fetch_many(syn.item(r.name, r.time, args.raw)
                                   for r in wanted.itertuples(index=False))
    nbytes = report.bytes
    failed = [f"{u}: {e}" for u, e in report.failed]  # a failed file acts as a gap
    fetched = time.time()
    for wl in todo:
        sel = wanted[wanted["wavelength"] == wl]
        paths = [syn.local_path(args.raw, r.name, r.time) for r in sel.itertuples(index=False)]
        keep = [p.exists() for p in paths]
        FILES[wl] = pd.DataFrame({"path": np.array(paths, dtype=object)[keep],
                                  "time": sel["time"].to_numpy()[keep]}) \
            .sort_values("time", ignore_index=True)
    counts = {}
    for wl in todo:
        dest = OUT / str(wl)
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest / f".{tag}.npy"
        stack = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                          shape=(len(ks), 1024, 1024))
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:  # forked after FILES is set
            for _, k, v, (cx, cy, r), how, n in pool.map(job, [(wl, k) for k in ks],
                                                          chunksize=4):
                stack[k - ks.start] = np.nan if v is None else v
                rows.append({"k": k, "time": EPOCH + k * DT, "cx": cx, "cy": cy, "radius": r,
                             "how": how, "n": n})
        stack.flush()
        del stack
        tmp.rename(dest / f"{tag}.npy")
        index = pd.DataFrame(rows)
        index.to_parquet(dest / f".{tag}.parquet")
        (dest / f".{tag}.parquet").rename(dest / f"{tag}.parquet")
        counts[wl] = index["how"].value_counts().to_dict()
    if not args.keep_raw:
        for wl in todo:
            for p in FILES[wl]["path"]:
                Path(p).unlink(missing_ok=True)
    record = {"month": tag, "clock": CLOCK, "variant": args.variant, "epoch": str(EPOCH),
              "frames": len(ks), "files": len(wanted), "bytes": nbytes, "failed": failed,
              "max_mb_per_s": args.max_mbps,
              "fetch_s": round(fetched - started), "compose_s": round(time.time() - fetched),
              "counts": {str(k): v for k, v in counts.items()},
              "finished": datetime.now(UTC).isoformat()}
    with open(OUT / "stack_log.jsonl", "a") as log:
        log.write(json.dumps(record) + "\n")
    print(f"{tag}: {len(ks)} frames, {len(wanted)} files, {nbytes / 1e9:.1f} GB in "
          f"{record['fetch_s']} s, composed in {record['compose_s']} s, {counts}, "
          f"{len(failed)} failed", flush=True)


OUT.mkdir(parents=True, exist_ok=True)
atomic_write(OUT / "clock.json", json.dumps({
    "epoch": str(EPOCH), "fps": args.fps, "seconds_per_rotation": args.rot,
    "period_days": PERIOD, "dt_minutes": DT.total_seconds() / 60, "variant": args.variant,
    "unit": "log10 DN/s (synoptic DN / EXPTIME), not degradation-corrected"}, indent=2).encode())
for p in pd.period_range(args.start, pd.Period(args.end, "M") - 1, freq="M"):
    month(p)
