"""
Fetch the AIA frames that pair with an external label set's observations.

Some label sets are drawn on another instrument (MAGFiLO: filaments on GONG H-alpha). To use
them with SolarSight's AIA inputs, each labelled observation needs the AIA frames nearest its
observation time. This module fetches those frames and records *why* each one exists: every
manifest line (LabelFrameRecord) names the label dataset, the feature, the instrument the
labels were drawn on, the labelled file and its time, and a purpose statement. Read alone, the
manifest says which frames serve which labels; nothing has to be inferred from file names.

Frames go to the shared FrameStore, so frames already fetched (annotation fetch, daily sweep)
are reused, not downloaded again. Each (label_dataset, label_file, wavelength) is one task;
the latest record for a task is authoritative. Runs are resumable on the same rules as the
daily sweep: stored tasks and time-offset rejections are skipped, other failures are retried,
and runs of consecutive network or server errors abort.

Requests whose label times lie within twice the tolerance of each other are fetched by the
same worker in sequence, so two workers never write the same frame.
"""

from __future__ import annotations

import os
import statistics
import sys
import threading
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from solarsight.data.daily_frames import SweepStats, fetch_one
from solarsight.data.frame_store import FrameStore
from solarsight.data.helioviewer import HelioviewerClient
from solarsight.data.scss_net_images import (
    MAX_CONSECUTIVE_FAILURES,
    RunAborted,
    _drop_incomplete_final_line,
    _run_lock,
)
from solarsight.models.frames import LabelFrameRecord
from solarsight.models.helioviewer import AIA_SOURCE_IDS

DEFAULT_TOLERANCE = timedelta(minutes=10)

LabelKey = tuple[str, str, int]


@dataclass(frozen=True)
class LabelRequest:
    """One labelled observation that needs AIA frames, and why."""

    dataset: str  # e.g. "MAGFiLO"
    feature: str  # e.g. "filament"
    instrument: str  # instrument the labels were drawn on, e.g. "GONG H-alpha"
    label_file: str  # the labelled observation's file name in the label set
    label_time: datetime  # its observation time (aware)
    purpose: str

    def __post_init__(self):
        if self.label_time.utcoffset() is None:
            raise ValueError("label_time must be timezone-aware")
        for name in ("dataset", "feature", "instrument", "label_file", "purpose"):
            if not getattr(self, name):
                raise ValueError(f"{name} must not be empty")

    def key(self, wavelength: int) -> LabelKey:
        return (self.dataset, self.label_file, wavelength)


def _record_key(record: LabelFrameRecord) -> LabelKey:
    return (record.label_dataset, record.label_file, record.wavelength)


def load_label_manifest(path: str | Path) -> dict[LabelKey, LabelFrameRecord]:
    """The latest record for each (label_dataset, label_file, wavelength)."""
    path = Path(path)
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    latest: dict[LabelKey, LabelFrameRecord] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = LabelFrameRecord.model_validate_json(line)
        except ValueError as exc:
            if number == len(lines):
                warnings.warn(f"{path}:{number}: ignoring incomplete final line", stacklevel=2)
                continue
            raise ValueError(f"{path}:{number}: invalid manifest record: {exc}") from exc
        latest[_record_key(record)] = record
    return latest


def _is_complete(previous: LabelFrameRecord | None, store: FrameStore,
                 retry_failed: bool) -> bool:
    if previous is None:
        return False
    if previous.status == "stored":
        frame = store.load(previous.frame)
        return frame is not None and frame.sha256 == previous.sha256
    return previous.error_type == "time_offset" and not retry_failed


def fetch_for_label(request: LabelRequest, wavelength: int, client: HelioviewerClient,
                    store: FrameStore, tolerance: timedelta
                    ) -> tuple[LabelFrameRecord, str, int]:
    """Fetch (or reuse) the frame nearest request.label_time; record it against the label."""
    record, outcome, size = fetch_one(request.label_time.astimezone(UTC), wavelength, client,
                                      store, tolerance)
    fields = record.model_dump(exclude={"schema_version", "requested_date"})
    return LabelFrameRecord(
        label_dataset=request.dataset, label_feature=request.feature,
        label_instrument=request.instrument, label_file=request.label_file,
        label_time=request.label_time, purpose=request.purpose, **fields,
    ), outcome, size


def _clusters(items: list[tuple[LabelRequest, list[int]]], gap: timedelta):
    """Chain time-sorted requests closer than ``gap`` into one work item."""
    items = sorted(items, key=lambda item: item[0].label_time)
    out: list[list[tuple[LabelRequest, list[int]]]] = []
    for item in items:
        if out and item[0].label_time - out[-1][-1][0].label_time < gap:
            out[-1].append(item)
        else:
            out.append([item])
    return out


def fetch_label_frames(
    requests: Sequence[LabelRequest],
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
    """Fetch and store the AIA frame nearest every request for every wavelength not done."""
    unsupported = [w for w in wavelengths if w not in AIA_SOURCE_IDS]
    if unsupported:
        raise ValueError(f"Unsupported AIA wavelengths: {unsupported}")
    keys = [r.key(0)[:2] for r in requests]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate (dataset, label_file) in requests")
    log = log or sys.stdout
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    stats = SweepStats()

    with _run_lock(manifest_path.with_suffix(".lock")):
        _drop_incomplete_final_line(manifest_path)
        latest = load_label_manifest(manifest_path)
        pending_items = []
        for request in requests:
            pending = [w for w in wavelengths
                       if not _is_complete(latest.get(request.key(w)), store, retry_failed)]
            stats.skipped += len(wavelengths) - len(pending)
            if pending:
                pending_items.append((request, pending))
        todo = _clusters(pending_items, 2 * tolerance)
        print(f"[labels] {len(requests)} labelled observations, {len(pending_items)} with work "
              f"to do ({len(todo)} work items), {stats.skipped} frames already complete",
              file=log, flush=True)

        local = threading.local()

        def work(cluster):
            if not hasattr(local, "client"):
                local.client = client_factory()
            return [fetch_for_label(request, w, local.client, store, tolerance)
                    for request, pending in cluster for w in pending]

        consecutive = 0
        done = 0
        with open(manifest_path, "ab") as manifest, \
                ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for results in pool.map(work, todo):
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
                    print(f"[labels] {done}/{len(todo)} items (now {record.label_file}): "
                          f"downloaded {stats.downloaded} ({stats.bytes / 1e9:.2f} GB), "
                          f"reused {stats.reused}, failed {stats.failed} "
                          f"(no frame {stats.no_frame}); {rate * 60:.1f} items/min, "
                          f"ETA {eta:.0f} min", file=log, flush=True)
    return stats


def summarise_label_manifest(path: str | Path, wavelengths: Sequence[int]) -> dict:
    """Coverage per label dataset: observations with every channel, offsets, failures."""
    latest = load_label_manifest(path)
    by_file: dict[tuple[str, str], dict[int, LabelFrameRecord]] = defaultdict(dict)
    for (dataset, label_file, wavelength), record in latest.items():
        by_file[(dataset, label_file)][wavelength] = record
    out: dict[str, dict] = {}
    for dataset in sorted({d for d, _ in by_file}):
        files = {f: recs for (d, f), recs in by_file.items() if d == dataset}
        stored = [r for recs in files.values() for r in recs.values() if r.status == "stored"]
        failed = [r for recs in files.values() for r in recs.values() if r.status == "failed"]
        offsets = sorted(abs(r.time_offset_seconds) for r in stored)
        complete = [f for f, recs in files.items()
                    if all(w in recs and recs[w].status == "stored" for w in wavelengths)]
        errors: dict[str, int] = defaultdict(int)
        for r in failed:
            errors[r.error_type] += 1
        out[dataset] = {
            "features": sorted({r.label_feature for recs in files.values()
                                for r in recs.values()}),
            "purposes": sorted({r.purpose for recs in files.values() for r in recs.values()}),
            "observations": len(files),
            "observations_all_channels": len(complete),
            "frames_stored": len(stored),
            "frames_failed": len(failed),
            "failures_by_type": dict(errors),
            "abs_offset_seconds": {
                "median": statistics.median(offsets) if offsets else None,
                "p95": offsets[int(0.95 * (len(offsets) - 1))] if offsets else None,
                "max": offsets[-1] if offsets else None,
            },
        }
    return out


__all__ = ["DEFAULT_TOLERANCE", "LabelRequest", "fetch_for_label", "fetch_label_frames",
           "load_label_manifest", "summarise_label_manifest"]
