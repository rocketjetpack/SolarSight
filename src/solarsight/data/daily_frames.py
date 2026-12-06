"""
Bulk retrieval of Helioviewer JP2 frames on a regular date grid (a "daily sweep").

Unlike scss_net_images, which fetches the frames behind each annotation, this fetches
the frame nearest each requested date (e.g. every day at 00:00 UT) for each wavelength,
independent of labels. Frames go to the same FrameStore, so frames already fetched for
annotations are reused, not downloaded again.

Each (requested_date, wavelength) pair is one task, recorded in a JSON Lines manifest of
DailyFrameRecord; the latest record for a pair is authoritative. Runs are resumable:
stored tasks and time-offset rejections (no frame near that date) are skipped; every
other failure is retried. Dates are fetched by a few worker threads, each with its own
HTTP session; all seven wavelengths of a date are fetched by the same worker, so two
workers never write the same frame. Runs of consecutive network or server errors abort
the run; local storage errors propagate.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path

from solarsight.data.fetching import (
    SweepStats,
    drop_incomplete_final_line,
    fetch_frame,
    is_complete,
    load_latest,
    run_fetches,
    run_lock,
)
from solarsight.data.frame_store import FrameStore
from solarsight.data.helioviewer import HelioviewerClient
from solarsight.data.scss_net_images import AIA_EUV_WAVELENGTHS
from solarsight.models.frames import DailyFrameRecord
from solarsight.models.helioviewer import AIA_SOURCE_IDS, HelioviewerRequest

# First day of routine AIA science data.
AIA_FIRST_DAY = date(2010, 5, 13)
DEFAULT_TOLERANCE = timedelta(hours=6)

DailyKey = tuple[str, int]


def daily_dates(start: date, end: date, hour: int = 0) -> list[datetime]:
    """Every day from start to end inclusive, at ``hour`` UT."""
    if end < start:
        raise ValueError("end is before start")
    days = (end - start).days + 1
    return [datetime.combine(start + timedelta(days=k), dtime(hour), tzinfo=UTC)
            for k in range(days)]


def _key(requested: datetime, wavelength: int) -> DailyKey:
    return (requested.astimezone(UTC).isoformat(), wavelength)


def load_daily_manifest(path: str | Path) -> dict[DailyKey, DailyFrameRecord]:
    """The latest record for each (requested_date, wavelength); see fetching.load_latest."""
    return load_latest(path, DailyFrameRecord, lambda r: _key(r.requested_date, r.wavelength),
                       stacklevel=3)


def fetch_one(requested: datetime, wavelength: int, client: HelioviewerClient,
              store: FrameStore, tolerance: timedelta) -> tuple[DailyFrameRecord, str, int]:
    """Fetch (or reuse) one frame. Returns the record, 'downloaded'/'reused'/'failed',
    and the bytes downloaded."""
    source_id = AIA_SOURCE_IDS[wavelength]
    request = HelioviewerRequest(date=requested, source_ids=(source_id,),
                                 max_time_offset=tolerance)
    result = fetch_frame(request, source_id, client, store)
    record = DailyFrameRecord(requested_date=requested, wavelength=wavelength,
                              source_id=source_id, recorded_at=datetime.now(UTC),
                              **result.record_fields())
    return record, result.outcome, result.size


def fetch_daily_frames(
    dates: Sequence[datetime],
    wavelengths: Sequence[int],
    store: FrameStore,
    manifest_path: str | Path,
    *,
    client_factory: Callable[[], HelioviewerClient] = HelioviewerClient,
    workers: int = 3,
    tolerance: timedelta = DEFAULT_TOLERANCE,
    retry_failed: bool = False,
    log_every: int = 25,
    log=None,
) -> SweepStats:
    """Fetch and store the nearest frame for every (date, wavelength) not already done.

    Progress lines (dates done, frames downloaded, rate, ETA) go to ``log`` (default
    stdout) every ``log_every`` dates.
    """
    unsupported = [w for w in wavelengths if w not in AIA_SOURCE_IDS]
    if unsupported:
        raise ValueError(f"Unsupported AIA wavelengths: {unsupported}")
    log = log or sys.stdout
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    stats = SweepStats()

    with run_lock(manifest_path.with_suffix(".lock")):
        drop_incomplete_final_line(manifest_path)
        latest = load_daily_manifest(manifest_path)
        todo = []
        for requested in dates:
            pending = [w for w in wavelengths
                       if not is_complete(latest.get(_key(requested, w)), store, retry_failed)]
            stats.skipped += len(wavelengths) - len(pending)
            if pending:
                todo.append((requested, pending))
        print(f"[sweep] {len(dates)} dates, {len(todo)} with work to do, "
              f"{stats.skipped} frames already complete", file=log, flush=True)

        def work(item, client):
            requested, pending = item
            return [fetch_one(requested, w, client, store, tolerance) for w in pending]

        run_fetches(todo, work, client_factory, manifest_path, stats, workers=workers, log=log,
                    log_every=log_every, tag="sweep", unit="dates",
                    describe=lambda item, results: f"{item[0]:%Y-%m-%d}")
    return stats


__all__ = ["AIA_EUV_WAVELENGTHS", "AIA_FIRST_DAY", "DEFAULT_TOLERANCE", "SweepStats",
           "daily_dates", "fetch_daily_frames", "fetch_one", "load_daily_manifest"]
