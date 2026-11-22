"""Label-pairing fetcher (data.label_frames), against the FakeServer from test_scss_net_images."""

import io
import json
from datetime import UTC, datetime, timedelta

import pytest
from test_scss_net_images import FakeServer, network_error

from solarsight.data.frame_store import FrameStore
from solarsight.data.label_frames import (
    LabelRequest,
    fetch_label_frames,
    load_label_manifest,
    summarise_label_manifest,
)
from solarsight.data.scss_net_images import RunAborted
from solarsight.models.frames import LabelFrameRecord

PURPOSE = "AIA inputs for filament labels"


def requests(times=((2014, 1, 1, 10, 47, 34), (2014, 1, 2, 8, 26, 34))):
    return [LabelRequest(dataset="MAGFiLO", feature="filament", instrument="GONG H-alpha",
                         label_file=f"{datetime(*t):%Y%m%d%H%M%S}Lh.jpeg",
                         label_time=datetime(*t, tzinfo=UTC), purpose=PURPOSE)
            for t in times]


def fetch(tmp_path, server, reqs=None, wavelengths=(171, 193), **options):
    stats = fetch_label_frames(
        reqs or requests(), wavelengths, FrameStore(tmp_path / "store"),
        tmp_path / "manifest.jsonl", client_factory=lambda: server,
        workers=options.pop("workers", 2), log=io.StringIO(), **options)
    return stats, load_label_manifest(tmp_path / "manifest.jsonl")


def test_records_say_what_each_frame_is_for(tmp_path):
    server = FakeServer(offsets={171: timedelta(seconds=9), 193: timedelta(seconds=-20)})
    stats, manifest = fetch(tmp_path, server)
    assert stats.downloaded == 4 and stats.failed == 0 and len(manifest) == 4
    rec = manifest[("MAGFiLO", "20140101104734Lh.jpeg", 193)]
    assert (rec.label_dataset, rec.label_feature, rec.label_instrument, rec.purpose) == (
        "MAGFiLO", "filament", "GONG H-alpha", PURPOSE)
    assert rec.label_time == datetime(2014, 1, 1, 10, 47, 34, tzinfo=UTC)
    assert rec.status == "stored" and rec.time_offset_seconds == pytest.approx(-20)
    assert FrameStore(tmp_path / "store").load(rec.frame).sha256 == rec.sha256
    # every raw manifest line carries the label fields, not just the parsed latest view
    for line in (tmp_path / "manifest.jsonl").read_text().splitlines():
        raw = json.loads(line)
        assert raw["label_dataset"] == "MAGFiLO" and raw["purpose"] == PURPOSE


def test_second_run_skips_without_requests(tmp_path):
    server = FakeServer()
    fetch(tmp_path, server)
    calls = sum(server.calls.values())
    stats, _ = fetch(tmp_path, server)
    assert stats.skipped == 4 and stats.downloaded == 0
    assert sum(server.calls.values()) == calls


def test_frames_already_stored_are_reused(tmp_path):
    server = FakeServer()
    fetch(tmp_path, server)
    (tmp_path / "manifest.jsonl").unlink()
    stats, _ = fetch(tmp_path, server)
    assert stats.reused == 4 and stats.downloaded == 0


def test_nearby_labels_share_a_frame_without_conflict(tmp_path):
    # two GONG frames 20 s apart both resolve to the same AIA frame
    server = FakeServer(snap={171: datetime(2014, 1, 1, 10, 48, tzinfo=UTC)})
    reqs = requests(((2014, 1, 1, 10, 47, 34), (2014, 1, 1, 10, 47, 54)))
    stats, manifest = fetch(tmp_path, server, reqs, wavelengths=(171,), workers=4)
    assert stats.failed == 0 and stats.downloaded + stats.reused == 2
    assert len({r.frame for r in manifest.values()}) == 1


def test_offset_beyond_tolerance_is_recorded_and_not_retried(tmp_path):
    server = FakeServer(offsets={193: timedelta(minutes=30)})
    stats, manifest = fetch(tmp_path, server)
    assert stats.no_frame == 2
    rec = manifest[("MAGFiLO", "20140102082634Lh.jpeg", 193)]
    assert rec.status == "failed" and rec.error_type == "time_offset"
    assert rec.purpose == PURPOSE  # failures say what they were for, too
    calls = sum(server.calls.values())
    stats, _ = fetch(tmp_path, server)
    assert stats.skipped == 4 and sum(server.calls.values()) == calls
    stats, _ = fetch(tmp_path, server, retry_failed=True)
    assert stats.no_frame == 2


def test_consecutive_network_failures_abort(tmp_path):
    server = FakeServer()
    server.failures["closest_image"] = [network_error() for _ in range(50)]
    reqs = requests(tuple((2014, 1, d, 12, 0, 0) for d in range(1, 13)))
    with pytest.raises(RunAborted):
        fetch(tmp_path, server, reqs, workers=1)


def test_summary_and_contract(tmp_path):
    server = FakeServer(offsets={193: timedelta(minutes=30)})
    fetch(tmp_path, server)
    summary = summarise_label_manifest(tmp_path / "manifest.jsonl", (171, 193))["MAGFiLO"]
    assert summary["observations"] == 2 and summary["observations_all_channels"] == 0
    assert summary["frames_stored"] == 2 and summary["failures_by_type"] == {"time_offset": 2}
    assert summary["features"] == ["filament"] and summary["purposes"] == [PURPOSE]
    with pytest.raises(ValueError):
        LabelRequest(dataset="MAGFiLO", feature="filament", instrument="GONG H-alpha",
                     label_file="x", label_time=datetime(2014, 1, 1), purpose=PURPOSE)
    with pytest.raises(ValueError):
        LabelFrameRecord(label_dataset="MAGFiLO", label_feature="filament",
                         label_instrument="GONG", label_file="x",
                         label_time=datetime(2014, 1, 1, tzinfo=UTC), purpose=PURPOSE,
                         wavelength=171, source_id=10, status="stored",
                         recorded_at=datetime.now(UTC))  # stored without a frame
    with pytest.raises(ValueError):
        fetch(tmp_path, server, requests() + requests()[:1])
