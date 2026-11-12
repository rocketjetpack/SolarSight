import warnings
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest
from jp2_factory import date_obs_text, make_fits, make_jp2
from pydantic import ValidationError

from solarsight.data.frame_store import FrameStore
from solarsight.data.helioviewer import HelioviewerFetchError
from solarsight.data.scss_net_images import (
    MAX_CONSECUTIVE_FAILURES,
    RunAborted,
    fetch_annotation_images,
    load_manifest,
    summarize_manifest,
    verify_manifest,
)
from solarsight.models.annotations import (
    AnnotationPolygon,
    ImageCoordinateSystem,
    ImageGeometry,
    SolarAnnotation,
    SolarObservation,
    SourceMetadata,
)
from solarsight.models.frames import AnnotationFrameRecord
from solarsight.models.helioviewer import (
    AIA_SOURCE_IDS,
    HelioviewerClosestImage,
    HelioviewerJP2Header,
)

T0 = datetime(2012, 5, 15, 0, 0, 0, 340000, tzinfo=UTC)
WAVELENGTH_BY_SOURCE = {source_id: wavelength for wavelength, source_id in AIA_SOURCE_IDS.items()}


def make_annotation(timestamp=T0, wavelength=171, radius=25.5) -> SolarAnnotation:
    prefix = "ar" if wavelength == 171 else "ch"
    return SolarAnnotation(
        source=SourceMetadata(
            archive=f"{prefix}_custom.zip",
            original_file=f"{prefix}_custom/{timestamp:%Y_%m_%d__%H_%M_%S}_{wavelength}.txt",
        ),
        observation=SolarObservation(timestamp=timestamp, wavelength_angstrom=wavelength),
        image_geometry=ImageGeometry(width=4096, height=4096, solar_radius_pixels=radius),
        coordinate_system=ImageCoordinateSystem(),
        feature_type="active_region" if wavelength == 171 else "coronal_hole",
        polygons=[AnnotationPolygon(source_id=0, vertices=[(0, 0), (1, 0), (1, 1)])],
    )


class FakeServer:
    """Stands in for HelioviewerClient. The nearest frame for a wavelength is at the
    requested date plus offsets[wavelength], or at snap[wavelength] if set."""

    def __init__(self, offsets=None, snap=None):
        self.offsets = offsets or {}
        self.snap = snap or {}
        self.fits_overrides = {}
        self.failures = {}  # method name -> list of exceptions to raise, in order
        self.calls = Counter()
        self._images = {}

    def _call(self, method):
        self.calls[method] += 1
        pending = self.failures.get(method)
        if pending:
            raise pending.pop(0)

    def _frame(self, request, source_id):
        wavelength = WAVELENGTH_BY_SOURCE[source_id]
        date = self.snap.get(wavelength, request.date + self.offsets.get(wavelength, timedelta(0)))
        image_id = int(date.timestamp() * 100) * 100 + source_id
        fits = make_fits(wavelength, date_obs_text(date), **self.fits_overrides.get(wavelength, {}))
        self._images[image_id] = make_jp2(fits)
        return image_id, self._images[image_id]

    def closest_image(self, request, source_id):
        self._call("closest_image")
        image_id, _ = self._frame(request, source_id)
        return HelioviewerClosestImage(id=image_id)

    def jp2_header(self, image_id):
        self._call("jp2_header")
        return HelioviewerJP2Header.from_xml(self._images[image_id])

    def jp2_image(self, request, source_id):
        self._call("jp2_image")
        return self._frame(request, source_id)[1]


def network_error(endpoint="getClosestImage"):
    return HelioviewerFetchError(endpoint, "network", "connection reset")


def run(tmp_path, annotations, server, wavelengths=(171, 193), **options):
    return fetch_annotation_images(
        annotations,
        wavelengths,
        server,
        FrameStore(tmp_path / "store"),
        tmp_path / "manifest.jsonl",
        **options,
    )


def manifest(tmp_path):
    return load_manifest(tmp_path / "manifest.jsonl")


def manifest_lines(tmp_path):
    path = tmp_path / "manifest.jsonl"
    return path.read_text().splitlines() if path.exists() else []


def test_stores_each_wavelength_and_links_it_to_the_annotation(tmp_path):
    annotation = make_annotation(radius=25.5)
    server = FakeServer(offsets={193: timedelta(seconds=-4.5)})

    stats = run(tmp_path, [annotation], server)

    assert (stats.downloaded, stats.reused, stats.skipped, stats.failed) == (2, 0, 0, 0)
    key = annotation.source.original_file
    own, other = manifest(tmp_path)[(key, 171)], manifest(tmp_path)[(key, 193)]

    assert own.status == other.status == "stored"
    assert own.exact_match is True
    assert own.radius_ratio == pytest.approx(25.5 / 25.0)
    assert other.exact_match is None and other.radius_ratio is None
    assert other.time_offset_seconds == pytest.approx(-4.5)
    assert FrameStore(tmp_path / "store").load(other.frame).sha256 == other.sha256


def test_annotations_that_resolve_to_the_same_frame_share_one_download(tmp_path):
    annotations = [make_annotation(T0), make_annotation(T0 + timedelta(seconds=20))]
    server = FakeServer(snap={193: T0 - timedelta(seconds=4.5)})

    stats = run(tmp_path, annotations, server, wavelengths=(193,))

    assert (stats.downloaded, stats.reused) == (1, 1)
    assert server.calls["jp2_image"] == 1
    assert len({record.frame for record in manifest(tmp_path).values()}) == 1


def test_a_second_run_skips_completed_tasks_without_any_requests(tmp_path):
    annotations = [make_annotation()]
    server = FakeServer()
    run(tmp_path, annotations, server)
    calls_after_first_run = sum(server.calls.values())

    stats = run(tmp_path, annotations, server)

    assert stats.skipped == 2
    assert sum(server.calls.values()) == calls_after_first_run


def test_no_frame_within_tolerance_is_recorded_and_only_retried_on_request(tmp_path):
    annotations = [make_annotation()]
    server = FakeServer(offsets={193: timedelta(minutes=2)})

    run(tmp_path, annotations, server)
    record = manifest(tmp_path)[(annotations[0].source.original_file, 193)]

    assert record.status == "failed"
    assert (record.error_type, record.error_endpoint) == ("time_offset", "getJP2Header")
    assert record.time_offset_seconds == pytest.approx(120)
    assert server.calls["jp2_image"] == 1  # only the 171 frame was downloaded

    run(tmp_path, annotations, server)
    assert server.calls["closest_image"] == 2

    run(tmp_path, annotations, server, retry_failed=True)
    assert server.calls["closest_image"] == 3


def test_network_failures_are_retried_on_the_next_run(tmp_path):
    annotations = [make_annotation()]
    server = FakeServer()
    server.failures["jp2_image"] = [network_error("getJP2Image")]

    run(tmp_path, annotations, server, wavelengths=(171,))
    first = manifest(tmp_path)[(annotations[0].source.original_file, 171)]
    assert (first.status, first.error_type, first.error_endpoint) == (
        "failed",
        "network",
        "getJP2Image",
    )

    run(tmp_path, annotations, server, wavelengths=(171,))
    assert manifest(tmp_path)[(annotations[0].source.original_file, 171)].status == "stored"


def test_inexact_annotated_frame_is_stored_and_flagged(tmp_path):
    annotations = [make_annotation()]
    server = FakeServer(offsets={171: timedelta(seconds=12)})

    run(tmp_path, annotations, server, wavelengths=(171,))
    record = manifest(tmp_path)[(annotations[0].source.original_file, 171)]

    assert record.status == "stored"
    assert record.exact_match is False
    summary = "\n".join(summarize_manifest(manifest(tmp_path), annotations, (171,)))
    assert "NOT the exact annotated frame: 1" in summary


def test_stored_frame_with_a_different_header_is_a_conflict(tmp_path):
    server = FakeServer(snap={193: T0 - timedelta(seconds=4.5)})
    run(tmp_path, [make_annotation(T0)], server, wavelengths=(193,))

    server.fits_overrides[193] = {"R_SUN": "26.0"}
    later = make_annotation(T0 + timedelta(seconds=20))
    run(tmp_path, [later], server, wavelengths=(193,))

    record = manifest(tmp_path)[(later.source.original_file, 193)]
    assert (record.status, record.error_type, record.error_endpoint) == (
        "failed",
        "conflict",
        "store",
    )


def test_consecutive_network_failures_abort_the_run(tmp_path):
    annotations = [make_annotation(T0 + timedelta(days=day)) for day in range(8)]
    server = FakeServer()
    server.failures["closest_image"] = [network_error() for _ in range(20)]

    with pytest.raises(RunAborted):
        run(tmp_path, annotations, server)

    assert len(manifest_lines(tmp_path)) == MAX_CONSECUTIVE_FAILURES
    assert not (tmp_path / "manifest.lock").exists()


def test_local_storage_failure_aborts_without_recording_a_failure(tmp_path, monkeypatch):
    def full_disk(self, image, retrieved_with, retrieved_at=None):
        raise OSError("No space left on device")

    monkeypatch.setattr(FrameStore, "save", full_disk)

    with pytest.raises(OSError, match="No space left"):
        run(tmp_path, [make_annotation()], FakeServer())

    assert manifest_lines(tmp_path) == []
    assert not (tmp_path / "manifest.lock").exists()


def test_an_existing_lock_blocks_a_concurrent_run(tmp_path):
    (tmp_path / "manifest.lock").write_text("12345\n")

    with pytest.raises(RuntimeError, match="another fetch may be running"):
        run(tmp_path, [make_annotation()], FakeServer())


def test_torn_final_line_is_ignored_and_repaired_by_the_next_run(tmp_path):
    server = FakeServer()
    run(tmp_path, [make_annotation(T0)], server)
    with open(tmp_path / "manifest.jsonl", "ab") as file:
        file.write(b'{"schema_version": "1.0", "annotation_fi')

    with pytest.warns(UserWarning, match="incomplete final line"):
        assert len(manifest(tmp_path)) == 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(tmp_path, [make_annotation(T0 + timedelta(days=1))], server)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(manifest(tmp_path)) == 4


def test_malformed_line_before_the_end_raises(tmp_path):
    server = FakeServer()
    run(tmp_path, [make_annotation()], server, wavelengths=(171,))
    path = tmp_path / "manifest.jsonl"
    path.write_text("not json\n" + path.read_text())

    with pytest.raises(ValueError, match=r"manifest.jsonl:1"):
        manifest(tmp_path)


def test_verify_manifest_reports_frames_removed_from_the_store(tmp_path):
    run(tmp_path, [make_annotation()], FakeServer(), wavelengths=(171,))
    store = FrameStore(tmp_path / "store")
    assert verify_manifest(manifest(tmp_path), store) == []

    record = next(iter(manifest(tmp_path).values()))
    (tmp_path / "store" / record.frame).unlink()

    assert "is missing" in verify_manifest(manifest(tmp_path), store)[0]


RECORD = dict(
    annotation_file="ar_custom/x_171.txt",
    feature_type="active_region",
    annotated_wavelength=171,
    wavelength=193,
    source_id=11,
    requested_date=T0,
    recorded_at=T0,
)


@pytest.mark.parametrize(
    "fields",
    [
        dict(status="stored", frame="a.jp2", date_obs=T0, time_offset_seconds=0.0),
        dict(status="failed", error_type=None, error_message="x"),
        dict(status="failed", error_type="network", error_message="x", exact_match=True),
        dict(
            status="stored",
            frame="a.jp2",
            sha256="0" * 64,
            date_obs=T0,
            time_offset_seconds=0.0,
            error_type="network",
        ),
    ],
    ids=[
        "stored-without-sha",
        "failed-without-type",
        "flag-on-other-wavelength",
        "stored-with-error",
    ],
)
def test_record_contract_rejects_inconsistent_records(fields):
    with pytest.raises(ValidationError):
        AnnotationFrameRecord(**RECORD, **fields)
