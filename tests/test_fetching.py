"""Shared fetcher plumbing (data.fetching): manifest loading, the threaded run loop's abort
and logging rules, and the manifest line formats the three fetchers write."""

import io
import json
import warnings
from datetime import UTC, date, datetime, timedelta

import pytest
from test_scss_net_images import FakeServer, make_annotation, run

from solarsight.data.daily_frames import daily_dates, fetch_daily_frames
from solarsight.data.fetching import (
    MAX_CONSECUTIVE_FAILURES,
    RunAborted,
    SweepStats,
    load_latest,
    run_fetches,
    stored_records,
)
from solarsight.data.frame_store import FrameStore
from solarsight.data.scss_net_images import load_manifest
from solarsight.models.frames import DailyFrameRecord

NOW = datetime(2014, 1, 1, tzinfo=UTC)


def stored(day: int = 1) -> DailyFrameRecord:
    t = NOW + timedelta(days=day)
    return DailyFrameRecord(requested_date=t, wavelength=171, source_id=10, status="stored",
                            frame=f"f{day}.jp2", sha256="0" * 64, date_obs=t,
                            time_offset_seconds=0.0, recorded_at=NOW)


def failed(error_type: str = "network", status_code: int | None = None) -> DailyFrameRecord:
    return DailyFrameRecord(requested_date=NOW, wavelength=171, source_id=10, status="failed",
                            error_endpoint="getClosestImage", error_type=error_type,
                            error_message="x", status_code=status_code, recorded_at=NOW)


# --- load_latest ---------------------------------------------------------------------


def test_load_latest_keeps_the_last_record_per_key_in_first_seen_order(tmp_path):
    path = tmp_path / "m.jsonl"
    rows = [{"k": "a", "v": 1}, {"k": "b", "v": 2}, {"k": "a", "v": 3}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    latest = load_latest(path, None, lambda r: r["k"])
    assert list(latest) == ["a", "b"] and latest["a"]["v"] == 3
    assert load_latest(tmp_path / "missing.jsonl", None, lambda r: r["k"]) == {}


def test_load_latest_skips_a_torn_final_line_but_not_a_malformed_earlier_one(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text(stored(1).model_dump_json() + "\n" + stored(2).model_dump_json()[:30])
    with pytest.warns(UserWarning, match="incomplete final line") as caught:
        latest = load_latest(path, DailyFrameRecord, lambda r: r.requested_date)
    assert len(latest) == 1
    assert caught[0].filename == __file__  # the warning points at the caller

    path.write_text("not json\n" + stored(1).model_dump_json() + "\n")
    with pytest.raises(ValueError, match=r"m.jsonl:1: invalid manifest record"):
        load_latest(path, DailyFrameRecord, lambda r: r.requested_date)


def test_stored_records_takes_the_latest_stored_line_per_file(tmp_path):
    path = tmp_path / "gong.jsonl"
    rows = [{"file_name": "a", "status": "stored", "jpg": "1"},
            {"file_name": "a", "status": "failed"},
            {"file_name": "b", "status": "failed"},
            {"file_name": "a", "status": "stored", "jpg": "2"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert {k: r["jpg"] for k, r in stored_records(path).items()} == {"a": "2"}


# --- run_fetches ---------------------------------------------------------------------


def run_items(tmp_path, items, **options):
    """Each item is the list of records its work returns (outcome from the record)."""
    def work(item, client):
        return [(r, "downloaded" if r.status == "stored" else "failed", 5) for r in item]

    stats, log = SweepStats(), io.StringIO()
    error = None
    try:
        run_fetches(items, work, object, tmp_path / "m.jsonl", stats, workers=1, log=log,
                    log_every=options.get("log_every", 1000), tag="t", unit="things",
                    describe=lambda item, results: f"#{items.index(item)}")
    except RunAborted as exc:
        error = exc
    lines = (tmp_path / "m.jsonl").read_text().splitlines()
    return stats, lines, log.getvalue(), error


def test_network_and_5xx_failures_count_other_failures_do_not_reset(tmp_path):
    items = [[failed()] for _ in range(MAX_CONSECUTIVE_FAILURES - 2)]
    items += [[failed("time_offset")], [failed("http", 503)], [failed()], [stored()]]
    stats, lines, _, error = run_items(tmp_path, items)
    assert isinstance(error, RunAborted) and "10 consecutive" in str(error)
    assert len(lines) == len(items) - 1  # the item after the abort is never written
    assert stats.failed == len(items) - 1 and stats.no_frame == 1


def test_a_success_resets_the_failure_count(tmp_path):
    items = ([[failed()] for _ in range(MAX_CONSECUTIVE_FAILURES - 1)] + [[stored()]]
             + [[failed()] for _ in range(MAX_CONSECUTIVE_FAILURES - 1)])
    stats, lines, _, error = run_items(tmp_path, items)
    assert error is None and len(lines) == len(items)
    assert (stats.downloaded, stats.bytes, stats.failed) == (1, 5, 2 * MAX_CONSECUTIVE_FAILURES - 2)


def test_records_are_written_in_task_order_and_progress_is_logged(tmp_path):
    items = [[stored(1), stored(2)], [stored(3)], [failed("time_offset")]]
    _, lines, log, _ = run_items(tmp_path, items, log_every=2)
    assert lines == [r.model_dump_json() for item in items for r in item]
    first, last = log.splitlines()
    assert first.startswith("[t] 2/3 things (now #1): downloaded 3 (0.00 GB), reused 0, "
                            "failed 0 (no frame 0); ")
    assert last.startswith("[t] 3/3 things (now #2): ") and "things/min, ETA" in last


# --- manifest formats ----------------------------------------------------------------


def test_annotation_manifest_lines_keep_their_fields_order_and_wording(tmp_path):
    server = FakeServer(offsets={193: timedelta(minutes=2)})
    run(tmp_path, [make_annotation()], server)
    raw = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert list(raw[0]) == [
        "schema_version", "annotation_file", "feature_type", "annotated_wavelength", "wavelength",
        "source_id", "requested_date", "status", "frame", "sha256", "date_obs",
        "time_offset_seconds", "exact_match", "radius_ratio", "error_endpoint", "error_type",
        "error_message", "status_code", "recorded_at"]
    assert raw[0]["exact_match"] is True and raw[1]["exact_match"] is None
    assert raw[1]["error_message"].startswith("Nearest frame was observed at ")
    assert raw[1]["error_message"].endswith("from the requested date (tolerance 0:01:00)")
    assert len(load_manifest(tmp_path / "manifest.jsonl")) == 2


def test_daily_manifest_failure_wording(tmp_path):
    server = FakeServer(offsets={171: timedelta(hours=9)})
    fetch_daily_frames(daily_dates(date(2014, 1, 1), date(2014, 1, 1)), (171,),
                       FrameStore(tmp_path / "store"), tmp_path / "m.jsonl",
                       client_factory=lambda: server, log=io.StringIO())
    raw = json.loads((tmp_path / "m.jsonl").read_text())
    assert raw["error_message"] == ("Nearest frame observed at 2014-01-01T09:00:00+00:00, "
                                    "9:00:00 from the requested date (tolerance 6:00:00)")


def test_stored_frame_header_conflict_wording_differs_by_manifest(tmp_path):
    server = FakeServer()
    dates = daily_dates(date(2014, 1, 1), date(2014, 1, 1))
    store = FrameStore(tmp_path / "store")
    fetch_daily_frames(dates, (171,), store, tmp_path / "d.jsonl", client_factory=lambda: server,
                       log=io.StringIO())
    server.fits_overrides[171] = {"R_SUN": "26.0"}
    (tmp_path / "d.jsonl").unlink()
    fetch_daily_frames(dates, (171,), store, tmp_path / "d.jsonl", client_factory=lambda: server,
                       log=io.StringIO())
    daily = json.loads((tmp_path / "d.jsonl").read_text())
    assert (daily["error_type"], daily["error_message"]) == (
        "conflict", "Stored frame's header differs from Helioviewer's")

    annotation = make_annotation(datetime(2014, 1, 1, tzinfo=UTC))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(tmp_path, [annotation], server, wavelengths=(171,))
    record = load_manifest(tmp_path / "manifest.jsonl")[(annotation.source.original_file, 171)]
    assert record.error_message == (
        "The stored frame's header differs from the header Helioviewer now serves")
