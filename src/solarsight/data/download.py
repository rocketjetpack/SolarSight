"""Parallel file downloads under one throughput limit.

``Downloader`` fetches many URLs with a pool of worker threads, each streaming its file in
chunks through one shared ``RateLimiter``, so the whole pool stays under ``max_mb_per_s`` however
many workers run (the cluster guidance: bulk downloads at most 1-2 Gbps, i.e. 125-250 MB/s;
public archives deserve less). Each file is written to a temporary name beside its target,
checked (``DownloadItem.validate``), then renamed into place: a file at the target path is
always complete, so a download that finds its target present skips it (resumable). Failures are
retried with backoff and then reported, not raised, so one bad file does not stop a run.

    from solarsight.data.download import Downloader, DownloadItem
    report = Downloader(workers=8, max_mb_per_s=40).fetch_many(items)
    print(report.summary())
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from solarsight.io import fsync_directory

CHUNK_BYTES = 256 * 1024
PART_SUFFIX = ".part"

T = TypeVar("T")


def per_thread(factory: Callable[[], T]) -> Callable[[], T]:
    """A getter returning one ``factory()`` object per thread, made on the thread's first call
    (e.g. one HTTP session per worker: ``session = per_thread(build_session)``)."""
    local = threading.local()

    def get() -> T:
        if not hasattr(local, "value"):
            local.value = factory()
        return local.value

    return get


class RateLimiter:
    """A token bucket shared by threads: on average at most ``mb_per_s`` megabytes (1e6 bytes)
    per second, with bursts up to ``burst_s`` seconds' worth. ``None`` or 0 means unlimited.

    ``consume(n)`` takes n bytes from the bucket; when it runs into debt the caller sleeps until
    the debt is repaid, so concurrent callers share the rate."""

    def __init__(self, mb_per_s: float | None, burst_s: float = 1.0):
        self.rate = mb_per_s * 1e6 if mb_per_s else None
        self.capacity = (self.rate or 0) * burst_s
        self.tokens = self.capacity
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def consume(self, nbytes: int) -> float:
        """Take ``nbytes``; returns the seconds slept."""
        if self.rate is None or nbytes <= 0:
            return 0.0
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            self.tokens -= nbytes
            wait = -self.tokens / self.rate if self.tokens < 0 else 0.0
        if wait > 0:
            time.sleep(wait)
        return wait


@dataclass(frozen=True)
class DownloadItem:
    url: str
    path: Path
    # Called with the downloaded temporary file; raise to reject it (it is then retried).
    validate: Callable[[Path], None] | None = None


@dataclass
class DownloadReport:
    fetched: int = 0
    skipped: int = 0
    bytes: int = 0
    seconds: float = 0.0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (url, error)

    @property
    def mb_per_s(self) -> float:
        return self.bytes / 1e6 / self.seconds if self.seconds > 0 else 0.0

    def summary(self) -> str:
        return (f"fetched {self.fetched}, skipped {self.skipped}, {self.bytes / 1e9:.2f} GB in "
                f"{self.seconds:.0f} s ({self.mb_per_s:.1f} MB/s), failed {len(self.failed)}")


class NotFound(Exception):
    """The server has no such file (not retried)."""


class Downloader:
    """Fetch files in parallel under a shared throughput limit.

    ``session_factory`` makes one requests-like session per worker thread (default: the
    project's ``build_session``, which already retries connection failures and 429/5xx with
    backoff); ``retries`` more attempts follow any other failure, including a rejected file."""

    def __init__(self, workers: int = 8, max_mb_per_s: float | None = None,
                 session_factory: Callable[[], object] | None = None, retries: int = 2,
                 timeout: float = 120.0, chunk_bytes: int = CHUNK_BYTES,
                 progress: Callable[[DownloadReport, int], None] | None = None,
                 progress_every: int = 500):
        if session_factory is None:
            from solarsight.data.helioviewer import build_session

            session_factory = build_session
        self.workers = workers
        self.limiter = RateLimiter(max_mb_per_s)
        self.session_factory = session_factory
        self.retries = retries
        self.timeout = timeout
        self.chunk_bytes = chunk_bytes
        self.progress = progress
        self.progress_every = progress_every
        self._session = per_thread(lambda: self.session_factory())

    def _once(self, item: DownloadItem) -> int:
        part = item.path.with_name(f".{item.path.name}{PART_SUFFIX}")
        item.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._session().get(item.url, stream=True, timeout=self.timeout) as r:
                if r.status_code == 404:
                    raise NotFound(item.url)
                r.raise_for_status()
                size = 0
                with open(part, "wb") as out:
                    for chunk in r.iter_content(self.chunk_bytes):
                        self.limiter.consume(len(chunk))
                        out.write(chunk)
                        size += len(chunk)
                    out.flush()
                    os.fsync(out.fileno())
            if item.validate is not None:
                item.validate(part)
            os.replace(part, item.path)
            fsync_directory(item.path.parent)
            return size
        finally:
            part.unlink(missing_ok=True)

    def fetch(self, item: DownloadItem) -> int:
        """Download one file unless present; bytes written (0 if it was already there)."""
        if item.path.exists():
            return 0
        for attempt in range(self.retries + 1):
            try:
                return self._once(item)
            except NotFound:
                raise
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    def fetch_many(self, items: Iterable[DownloadItem]) -> DownloadReport:
        report = DownloadReport()
        started = time.monotonic()
        items = list(items)
        with ThreadPoolExecutor(self.workers) as pool:
            futures = {pool.submit(self.fetch, item): item for item in items}
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    n = future.result()
                    report.fetched += n > 0
                    report.skipped += n == 0
                    report.bytes += n
                except Exception as error:
                    report.failed.append((futures[future].url, f"{type(error).__name__}: "
                                                               f"{error}"))
                report.seconds = time.monotonic() - started
                if self.progress is not None and i % self.progress_every == 0:
                    self.progress(report, len(items))
        report.seconds = time.monotonic() - started
        return report


def check_prefix(prefix: bytes, min_bytes: int = 0, multiple_of: int | None = None):
    """A validator: the file starts with ``prefix``, has at least ``min_bytes`` and (optionally)
    a size that is a multiple of ``multiple_of`` (FITS: 2880)."""

    def validate(path: Path) -> None:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(len(prefix))
        if head != prefix:
            raise ValueError(f"{path.name}: unexpected content")
        if size < min_bytes or (multiple_of and size % multiple_of):
            raise ValueError(f"{path.name}: unexpected size {size}")

    return validate
