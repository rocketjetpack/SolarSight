"""The daily-sweep fetcher, against the FakeServer from test_scss_net_images."""

import io
from datetime import UTC, date, datetime, timedelta

import pytest
from test_scss_net_images import FakeServer, network_error

from solarsight.data.daily_frames import (
    daily_dates,
    fetch_daily_frames,
    load_daily_manifest,
)
from solarsight.data.frame_store import FrameStore
from solarsight.data.scss_net_images import RunAborted
from solarsight.models.frames import DailyFrameRecord


def sweep(tmp_path, server, days=3, wavelengths=(171, 193), **options):
    dates = daily_dates(date(2014, 1, 1), date(2014, 1, days))
    stats = fetch_daily_frames(
        dates, wavelengths, FrameStore(tmp_path / "store"), tmp_path / "manifest.jsonl",
        client_factory=lambda: server, workers=options.pop("workers", 2), log=io.StringIO(),
        **options,
    )
    return stats, load_daily_manifest(tmp_path / "manifest.jsonl")


def test_daily_dates_are_midnight_utc_inclusive():
    d = daily_dates(date(2014, 1, 30), date(2014, 2, 2))
    assert d == [datetime(2014, 1, 30, tzinfo=UTC) + timedelta(days=k) for k in range(4)]
    with pytest.raises(ValueError):
        daily_dates(date(2014, 1, 2), date(2014, 1, 1))


def test_stores_every_date_and_wavelength(tmp_path):
    server = FakeServer(offsets={171: timedelta(seconds=11), 193: timedelta(seconds=-7)})
    stats, manifest = sweep(tmp_path, server)
    assert stats.downloaded == 6 and stats.failed == 0
    assert len(manifest) == 6
    rec = manifest[(datetime(2014, 1, 2, tzinfo=UTC).isoformat(), 171)]
    assert rec.status == "stored" and rec.time_offset_seconds == pytest.approx(11)
    assert FrameStore(tmp_path / "store").load(rec.frame) is not None


def test_second_run_skips_everything_without_requests(tmp_path):
    server = FakeServer()
    sweep(tmp_path, server)
    calls = sum(server.calls.values())
    stats, _ = sweep(tmp_path, server)
    assert stats.skipped == 6 and stats.downloaded == 0
    assert sum(server.calls.values()) == calls


def test_frames_already_in_the_store_are_reused_not_downloaded(tmp_path):
    server = FakeServer()
    sweep(tmp_path, server, days=2)
    (tmp_path / "manifest.jsonl").unlink()  # forget the sweep; frames stay in the store
    stats, _ = sweep(tmp_path, server, days=2)
    assert stats.reused == 4 and stats.downloaded == 0


def test_day_without_a_nearby_frame_is_recorded_and_not_retried(tmp_path):
    server = FakeServer(offsets={193: timedelta(hours=9)})
    stats, manifest = sweep(tmp_path, server, tolerance=timedelta(hours=6))
    assert stats.no_frame == 3 and stats.downloaded == 3
    rec = manifest[(datetime(2014, 1, 1, tzinfo=UTC).isoformat(), 193)]
    assert rec.status == "failed" and rec.error_type == "time_offset"
    again, _ = sweep(tmp_path, server, tolerance=timedelta(hours=6))
    assert again.skipped == 6
    retried, _ = sweep(tmp_path, server, tolerance=timedelta(hours=12), retry_failed=True)
    assert retried.downloaded == 3


def test_network_failures_are_retried_next_run(tmp_path):
    server = FakeServer()
    server.failures["closest_image"] = [network_error()]
    stats, manifest = sweep(tmp_path, server, workers=1)
    assert stats.failed == 1
    again, manifest = sweep(tmp_path, server, workers=1)
    assert again.downloaded == 1
    assert all(r.status == "stored" for r in manifest.values())


def test_consecutive_network_failures_abort(tmp_path):
    server = FakeServer()
    server.failures["closest_image"] = [network_error() for _ in range(40)]
    with pytest.raises(RunAborted):
        sweep(tmp_path, server, days=10, workers=1)
    assert not (tmp_path / "manifest.lock").exists()


def test_record_contract():
    now = datetime(2014, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError):
        DailyFrameRecord(requested_date=now, wavelength=171, source_id=10, status="stored",
                         recorded_at=now)
    with pytest.raises(ValueError):
        DailyFrameRecord(requested_date=now, wavelength=171, source_id=10, status="failed",
                         recorded_at=now)
