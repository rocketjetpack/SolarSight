"""Plumbing shared by the Helioviewer frame fetchers (scss_net_images, daily_frames,
label_frames) and the scripts that read their manifests.

- ``load_latest``: the latest record per key of an append-only JSON Lines manifest.
- ``drop_incomplete_final_line`` / ``run_lock``: manifest repair and the one-run-at-a-time lock.
- ``is_complete``: whether a task recorded in a manifest needs no further work.
- ``fetch_frame``: the header-first fetch of one frame into a FrameStore (getClosestImage,
  getJP2Header, time check, reuse or getJP2Image + save), reported as a ``FrameFetch``.
- ``run_fetches``: the threaded run loop (records appended and fsynced in task order, abort on
  consecutive network/server failures, progress lines with an ETA).
"""

from __future__ import annotations

import json
import os
import time
import warnings
from collections.abc import Callable, Hashable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from solarsight.data.download import per_thread
from solarsight.data.frame_store import FrameConflictError, FrameStore
from solarsight.data.helioviewer import HelioviewerFetchError
from solarsight.models.frames import StoredFrame
from solarsight.models.helioviewer import (
    HelioviewerImage,
    HelioviewerJP2Header,
    HelioviewerRequest,
)

MAX_CONSECUTIVE_FAILURES = 10


class RunAborted(Exception):
    """The run stopped because of repeated network or server failures."""


@dataclass
class SweepStats:
    downloaded: int = 0
    reused: int = 0
    skipped: int = 0
    failed: int = 0
    no_frame: int = 0  # failed because nothing was observed near the requested date
    bytes: int = 0
    started: float = field(default_factory=time.monotonic)


# --- manifests ---------------------------------------------------------------------


def load_latest(
    path: str | Path,
    model: Any | None,
    key: Callable[[Any], Hashable],
    *,
    keep: Callable[[Any], bool] | None = None,
    stacklevel: int = 2,
) -> dict:
    """The latest record for each ``key(record)`` in a JSON Lines manifest ({} if no file).

    Each line is parsed with ``model.model_validate_json`` (a pydantic model), or as plain JSON
    when ``model`` is None. With ``keep``, records it rejects are ignored before taking the
    latest. Blank lines are skipped; a malformed final line (an interrupted write) is skipped
    with a warning; any other malformed line raises ValueError.
    """
    path = Path(path)
    if not path.exists():
        return {}
    parse = json.loads if model is None else model.model_validate_json
    lines = path.read_text(encoding="utf-8").splitlines()
    latest: dict = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = parse(line)
        except ValueError as exc:  # json.JSONDecodeError and pydantic's ValidationError
            if number == len(lines):
                warnings.warn(
                    f"{path}:{number}: ignoring incomplete final line (interrupted write?)",
                    stacklevel=stacklevel,
                )
                continue
            raise ValueError(f"{path}:{number}: invalid manifest record: {exc}") from exc
        if keep is None or keep(record):
            latest[key(record)] = record
    return latest


def stored_records(path: str | Path, key: str = "file_name") -> dict[Any, dict]:
    """Lines of a plain-JSON manifest with status "stored", the latest per ``record[key]``
    (e.g. data/manifests/magfilo_gong.jsonl from scripts/fetch_magfilo_images.py)."""
    return load_latest(path, None, lambda r: r[key], keep=lambda r: r["status"] == "stored",
                       stacklevel=3)


def drop_incomplete_final_line(path: Path) -> None:
    """Truncate a partial final line so the next append starts on a new line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with open(path, "r+b") as file:
            file.truncate(data.rfind(b"\n") + 1)


@contextmanager
def run_lock(lock_path: Path) -> Iterator[None]:
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(
            f"{lock_path} exists, so another fetch may be running. If none is "
            "(for example after a crash), delete the file and run again."
        ) from None
    try:
        with os.fdopen(fd, "w") as file:
            file.write(f"{os.getpid()}\n")
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def is_complete(previous, store: FrameStore, retry_failed: bool) -> bool:
    """True if a task's latest manifest record (Annotation/Daily/LabelFrameRecord) needs no
    more work: its frame is still stored with the recorded checksum, or it failed for lack
    of a frame near the requested time (not transient) and ``retry_failed`` is off."""
    if previous is None:
        return False
    if previous.status == "stored":
        frame = store.load(previous.frame)
        return frame is not None and frame.sha256 == previous.sha256
    return previous.error_type == "time_offset" and not retry_failed


# --- one frame -----------------------------------------------------------------------

OFFSET_MESSAGE = ("Nearest frame observed at {observed}, {offset} from the requested date "
                  "(tolerance {tolerance})")
CONFLICT_MESSAGE = "Stored frame's header differs from Helioviewer's"


@dataclass(frozen=True)
class FrameFetch:
    """What fetching one frame came to.

    ``outcome`` is "downloaded", "reused" or "failed". A success has ``frame`` (its sidecar)
    and ``path`` (relative to the store root); a failure has ``stage`` (the endpoint or
    "store"), ``error_type``, ``message`` and maybe ``status_code``. ``header`` is set once the
    header was fetched, failures included.
    """

    outcome: str
    request: HelioviewerRequest
    header: HelioviewerJP2Header | None = None
    frame: StoredFrame | None = None
    path: str | None = None
    size: int = 0  # bytes downloaded
    stage: str | None = None
    error_type: str | None = None
    message: str | None = None
    status_code: int | None = None

    def record_fields(self) -> dict:
        """Status, frame/sha256 or error, date_obs and time offset, as manifest record fields."""
        header = self.header
        fields = {
            "date_obs": header.date_obs if header is not None else None,
            "time_offset_seconds": (self.request.time_offset(header).total_seconds()
                                    if header is not None else None),
        }
        if self.outcome == "failed":
            return {"status": "failed", **fields, "error_endpoint": self.stage,
                    "error_type": self.error_type, "error_message": self.message,
                    "status_code": self.status_code}
        return {"status": "stored", **fields, "frame": self.path, "sha256": self.frame.sha256}


def fetch_frame(
    request: HelioviewerRequest,
    source_id: int,
    client,
    store: FrameStore,
    *,
    offset_message: str = OFFSET_MESSAGE,
    conflict_message: str = CONFLICT_MESSAGE,
) -> FrameFetch:
    """Fetch (or reuse) the frame nearest ``request.date`` for ``source_id``.

    Network, HTTP and validation failures, frames outside ``request.max_time_offset`` and
    store conflicts come back as a failed FrameFetch; local storage errors (OSError) propagate.
    ``offset_message`` is formatted with ``observed``, ``offset`` and ``tolerance``.
    """
    header = None
    stage = "getClosestImage"

    def failed(error_type, message, status_code=None) -> FrameFetch:
        return FrameFetch("failed", request, header, stage=stage, error_type=error_type,
                          message=message, status_code=status_code)

    try:
        closest = client.closest_image(request, source_id)
        stage = "getJP2Header"
        header = client.jp2_header(closest.id)
        if not request.within_time_tolerance(header):
            return failed("time_offset", offset_message.format(
                observed=header.date_obs.isoformat(), offset=request.time_offset(header),
                tolerance=request.max_time_offset))
        stage = "store"
        frame = store.get(header)
        if frame is not None:
            if frame.header != header:
                return failed("conflict", conflict_message)
            return FrameFetch("reused", request, header, frame,
                              store.relative(store.path_for(header)))
        stage = "getJP2Image"
        jp2 = client.jp2_image(request, source_id)
        image = HelioviewerImage(source_id=source_id, image_id=closest.id, header=header,
                                 jp2=jp2)
        stage = "store"
        frame = store.save(image, retrieved_with=request.params_for(source_id))
        return FrameFetch("downloaded", request, header, frame,
                          store.relative(store.path_for(header)), size=len(jp2))
    except HelioviewerFetchError as exc:
        stage = exc.endpoint
        return failed(exc.error_type, exc.message, exc.status_code)
    except FrameConflictError as exc:
        return failed("conflict", str(exc))
    except ValueError as exc:
        # Failed validation or a JP2 that does not decode.
        return failed("invalid_response", str(exc))


# --- the threaded run loop -------------------------------------------------------------

Result = tuple[Any, str, int]  # (manifest record, "downloaded"/"reused"/"failed", bytes)


def run_fetches(
    todo: Sequence,
    work: Callable[[Any, Any], list[Result]],
    client_factory: Callable[[], Any],
    manifest_path: Path,
    stats: SweepStats,
    *,
    workers: int,
    log: TextIO,
    log_every: int,
    tag: str,
    unit: str,
    describe: Callable[[Any, list[Result]], str],
) -> None:
    """Run ``work(item, client)`` for every item of ``todo`` in a thread pool (one client per
    thread, from ``client_factory``) and append each item's records to the manifest in
    ``todo`` order, fsyncing after each item.

    Network failures and HTTP status >= 500 count as consecutive failures, other failures
    leave the count alone and any success resets it; after an item that brings the count to
    MAX_CONSECUTIVE_FAILURES, pending items are cancelled and RunAborted is raised. Every
    ``log_every`` items (and after the last) a progress line goes to ``log``:
    ``[tag] done/total unit (now <describe(item, results)>): ...``.
    """
    client = per_thread(client_factory)
    consecutive = 0
    done = 0
    with open(manifest_path, "ab") as manifest, \
            ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for item, results in zip(todo, pool.map(lambda item: work(item, client()), todo)):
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
                print(f"[{tag}] {done}/{len(todo)} {unit} (now {describe(item, results)}): "
                      f"downloaded {stats.downloaded} ({stats.bytes / 1e9:.2f} GB), "
                      f"reused {stats.reused}, failed {stats.failed} "
                      f"(no frame {stats.no_frame}); {rate * 60:.1f} {unit}/min, "
                      f"ETA {eta:.0f} min", file=log, flush=True)


__all__ = ["CONFLICT_MESSAGE", "MAX_CONSECUTIVE_FAILURES", "OFFSET_MESSAGE", "FrameFetch",
           "RunAborted", "SweepStats", "drop_incomplete_final_line", "fetch_frame",
           "is_complete", "load_latest", "run_fetches", "run_lock", "stored_records"]
