import functools
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from solarsight.data.download import (
    Downloader,
    DownloadItem,
    NotFound,
    RateLimiter,
    check_prefix,
    per_thread,
)


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "served"
    root.mkdir()
    handler = functools.partial(QuietHandler, directory=str(root))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def make(root, name, size, prefix=b"SIMPLE  ="):
    data = prefix + bytes(size - len(prefix))
    (root / name).write_bytes(data)
    return data


def test_fetch_many_writes_and_skips(server, tmp_path):
    root, url = server
    files = {f"f{i}.bin": make(root, f"f{i}.bin", 10_000 + i) for i in range(6)}
    items = [DownloadItem(f"{url}/{n}", tmp_path / "out" / n) for n in files]
    d = Downloader(workers=3, session_factory=requests.Session)
    report = d.fetch_many(items)
    assert (report.fetched, report.skipped, report.failed) == (6, 0, [])
    assert report.bytes == sum(len(v) for v in files.values())
    for n, data in files.items():
        assert (tmp_path / "out" / n).read_bytes() == data
    assert not list((tmp_path / "out").glob("*.part"))
    again = d.fetch_many(items)  # resumable: everything present is skipped
    assert (again.fetched, again.skipped) == (0, 6)


def test_rejected_and_missing_files_are_reported(server, tmp_path):
    root, url = server
    make(root, "bad.fits", 3000, prefix=b"NOTFITS")
    make(root, "good.fits", 2880 * 2)
    validate = check_prefix(b"SIMPLE  =", multiple_of=2880)
    items = [DownloadItem(f"{url}/{n}", tmp_path / n, validate)
             for n in ("bad.fits", "good.fits", "missing.fits")]
    report = Downloader(workers=2, session_factory=requests.Session, retries=1).fetch_many(items)
    assert report.fetched == 1
    failed = dict(report.failed)
    assert "unexpected content" in failed[f"{url}/bad.fits"]
    assert failed[f"{url}/missing.fits"].startswith("NotFound")
    assert not (tmp_path / "bad.fits").exists()  # a rejected file never lands
    assert not list(tmp_path.glob(".*.part"))
    with pytest.raises(NotFound):
        Downloader(session_factory=requests.Session).fetch(items[2])


def test_rate_limiter_shares_the_rate_across_threads():
    limiter = RateLimiter(2.0, burst_s=0.05)  # 2 MB/s, 0.1 MB burst
    started = time.monotonic()
    threads = [threading.Thread(target=lambda: [limiter.consume(100_000) for _ in range(3)])
               for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    elapsed = time.monotonic() - started
    # 1.2 MB at 2 MB/s with a 0.1 MB burst: at least ~0.55 s
    assert elapsed >= 0.5
    assert RateLimiter(None).consume(10**9) == 0.0


def test_downloader_stays_under_the_limit(server, tmp_path):
    root, url = server
    for i in range(4):
        make(root, f"g{i}.bin", 750_000)
    items = [DownloadItem(f"{url}/g{i}.bin", tmp_path / f"g{i}.bin") for i in range(4)]
    report = Downloader(workers=4, max_mb_per_s=2.0, session_factory=requests.Session,
                        chunk_bytes=64 * 1024).fetch_many(items)
    assert report.fetched == 4
    # 3 MB at 2 MB/s with a one-second (2 MB) burst: at least ~0.5 s, and the average rate
    # over the run can exceed 2 MB/s only by the burst
    assert report.seconds >= 0.45
    assert report.bytes / 1e6 <= 2.0 * report.seconds + 2.0 + 0.1


def test_per_thread_makes_one_object_per_thread():
    made = []
    get = per_thread(lambda: made.append(object()) or made[-1])
    first = get()
    assert get() is first  # reused within a thread
    others = []
    threads = [threading.Thread(target=lambda: others.append((get(), get()))) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(a is b for a, b in others)  # one per thread, reused there
    assert len({id(first), *(id(a) for a, _ in others)}) == 4 and len(made) == 4
