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

import os
import sys
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path

from solarsight.data.frame_store import FrameConflictError, FrameStore
from solarsight.data.helioviewer import HelioviewerClient, HelioviewerFetchError
from solarsight.data.scss_net_images import (
    AIA_EUV_WAVELENGTHS,
    MAX_CONSECUTIVE_FAILURES,
    RunAborted,
    _drop_incomplete_final_line,
    _run_lock,
)
from solarsight.models.frames import DailyFrameRecord
from solarsight.models.helioviewer import AIA_SOURCE_IDS, HelioviewerImage, HelioviewerRequest

# First day of routine AIA science data.
AIA_FIRST_DAY = date(2010, 5, 13)
DEFAULT_TOLERANCE = timedelta(hours=6)

DailyKey = tuple[str, int]


@dataclass
class SweepStats:
    downloaded: int = 0
    reused: int = 0
    skipped: int = 0
    failed: int = 0
    no_frame: int = 0  # failed because nothing was observed near the requested date
    bytes: int = 0
    started: float = field(default_factory=time.monotonic)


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
    """The latest record for each (requested_date, wavelength); see load_manifest."""
    path = Path(path)
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    latest: dict[DailyKey, DailyFrameRecord] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = DailyFrameRecord.model_validate_json(line)
        except ValueError as exc:
            if number == len(lines):
                warnings.warn(f"{path}:{number}: ignoring incomplete final line", stacklevel=2)
                continue
            raise ValueError(f"{path}:{number}: invalid manifest record: {exc}") from exc
        latest[_key(record.requested_date, record.wavelength)] = record
    return latest


def _is_complete(previous: DailyFrameRecord | None, store: FrameStore, retry_failed: bool) -> bool:
    if previous is None:
        return False
    if previous.status == "stored":
        frame = store.load(previous.frame)
        return frame is not None and frame.sha256 == previous.sha256
    return previous.error_type == "time_offset" and not retry_failed


def fetch_one(requested: datetime, wavelength: int, client: HelioviewerClient,
              store: FrameStore, tolerance: timedelta) -> tuple[DailyFrameRecord, str, int]:
    """Fetch (or reuse) one frame. Returns the record, 'downloaded'/'reused'/'failed',
    and the bytes downloaded."""
    source_id = AIA_SOURCE_IDS[wavelength]
    request = HelioviewerRequest(date=requested, source_ids=(source_id,),
                                 max_time_offset=tolerance)
    header = None
    stage = "getClosestImage"

    def failed(error_type, message, status_code=None):
        return DailyFrameRecord(
            requested_date=requested, wavelength=wavelength, source_id=source_id,
            status="failed",
            date_obs=header.date_obs if header else None,
            time_offset_seconds=request.time_offset(header).total_seconds() if header else None,
            error_endpoint=stage, error_type=error_type, error_message=message,
            status_code=status_code, recorded_at=datetime.now(UTC),
        ), "failed", 0

    try:
        closest = client.closest_image(request, source_id)
        stage = "getJP2Header"
        header = client.jp2_header(closest.id)
        if not request.within_time_tolerance(header):
            return failed("time_offset",
                          f"Nearest frame observed at {header.date_obs.isoformat()}, "
                          f"{request.time_offset(header)} from the requested date "
                          f"(tolerance {tolerance})")
        stage = "store"
        frame = store.get(header)
        size = 0
        if frame is not None:
            if frame.header != header:
                return failed("conflict", "Stored frame's header differs from Helioviewer's")
            outcome = "reused"
        else:
            stage = "getJP2Image"
            jp2 = client.jp2_image(request, source_id)
            image = HelioviewerImage(source_id=source_id, image_id=closest.id, header=header,
                                     jp2=jp2)
            stage = "store"
            frame = store.save(image, retrieved_with=request.params_for(source_id))
            outcome, size = "downloaded", len(jp2)
    except HelioviewerFetchError as exc:
        stage = exc.endpoint
        return failed(exc.error_type, exc.message, exc.status_code)
    except FrameConflictError as exc:
        return failed("conflict", str(exc))
    except ValueError as exc:
        return failed("invalid_response", str(exc))

    return DailyFrameRecord(
        requested_date=requested, wavelength=wavelength, source_id=source_id, status="stored",
        frame=store.relative(store.path_for(header)), sha256=frame.sha256,
        date_obs=header.date_obs,
        time_offset_seconds=request.time_offset(header).total_seconds(),
        recorded_at=datetime.now(UTC),
    ), outcome, size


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

    with _run_lock(manifest_path.with_suffix(".lock")):
        _drop_incomplete_final_line(manifest_path)
        latest = load_daily_manifest(manifest_path)
        todo = []
        for requested in dates:
            pending = [w for w in wavelengths
                       if not _is_complete(latest.get(_key(requested, w)), store, retry_failed)]
            stats.skipped += len(wavelengths) - len(pending)
            if pending:
                todo.append((requested, pending))
        print(f"[sweep] {len(dates)} dates, {len(todo)} with work to do, "
              f"{stats.skipped} frames already complete", file=log, flush=True)


        local = threading.local()

        def work(item):
            requested, pending = item
            if not hasattr(local, "client"):
                local.client = client_factory()
            return requested, [fetch_one(requested, w, local.client, store, tolerance)
                               for w in pending]

        consecutive = 0
        done = 0
        with open(manifest_path, "ab") as manifest, \
                ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for requested, results in pool.map(work, todo):
                for record, outcome, size in results:
                    manifest.write(record.model_dump_json().encode("utf-8") + b"\n")
                    if outcome == "downloaded":
                        stats.downloaded += 1
                        stats.bytes += size
                    elif outcome == "reused":
                        stats.reused += 1
                    else:
                        stats.failed += 1
                        stats.no_frame += record.error_type == "time_offset"
                    if outcome == "failed" and (record.error_type == "network"
                                                or (record.status_code or 0) >= 500):
                        consecutive += 1
                    elif outcome != "failed":
                        consecutive = 0
                manifest.flush()
                os.fsync(manifest.fileno())
                done += 1
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise RunAborted(f"{consecutive} consecutive network/server failures; "
                                     f"last: {record.error_endpoint}: {record.error_message}")
                if done % log_every == 0 or done == len(todo):
                    elapsed = time.monotonic() - stats.started
                    rate = done / elapsed if elapsed else 0
                    eta = (len(todo) - done) / rate / 60 if rate else float("nan")
                    print(f"[sweep] {done}/{len(todo)} dates (now {requested:%Y-%m-%d}): "
                          f"downloaded {stats.downloaded} ({stats.bytes / 1e9:.2f} GB), "
                          f"reused {stats.reused}, failed {stats.failed} "
                          f"(no frame {stats.no_frame}); {rate * 60:.1f} dates/min, "
                          f"ETA {eta:.0f} min", file=log, flush=True)
    return stats


__all__ = ["AIA_EUV_WAVELENGTHS", "AIA_FIRST_DAY", "DEFAULT_TOLERANCE", "SweepStats",
           "daily_dates", "fetch_daily_frames", "fetch_one", "load_daily_manifest"]
