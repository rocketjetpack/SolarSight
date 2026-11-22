import json

import pytest
from jp2_factory import make_fits, make_image, make_jp2

from solarsight import io as io_module
from solarsight.data.frame_store import FrameConflictError, FrameStore
from solarsight.models.frames import StoredFrame
from solarsight.models.helioviewer import HelioviewerImage, HelioviewerJP2Header

QUERY = {"date": "2012-05-15T00:00:00.340Z", "sourceId": 11}
FITS_193 = make_fits(193, "2012-05-14T23:59:55.84")
EXPECTED_PATH = "aia/193/2012/05/2012_05_14__23_59_55_84__SDO_AIA_AIA_193.jp2"


def all_files(root):
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def test_save_writes_jp2_and_sidecar_at_the_date_obs_path(tmp_path):
    store = FrameStore(tmp_path)
    image = make_image(FITS_193, image_id=25727862)

    frame = store.save(image, QUERY)

    # The frame is from the day before a midnight request, and is filed by DATE-OBS.
    assert store.relative(store.path_for(image.header)) == EXPECTED_PATH
    assert (tmp_path / EXPECTED_PATH).read_bytes() == image.jp2
    assert all_files(tmp_path) == [EXPECTED_PATH, EXPECTED_PATH.replace(".jp2", ".json")]
    assert frame.image_id == 25727862
    assert frame.retrieved_with == QUERY


def test_sidecar_uses_fits_keywords_and_round_trips(tmp_path):
    store = FrameStore(tmp_path)
    frame = store.save(make_image(FITS_193), QUERY)

    sidecar = (tmp_path / EXPECTED_PATH).with_suffix(".json").read_text()

    assert json.loads(sidecar)["header"]["DATE-OBS"].startswith("2012-05-14T23:59:55.84")
    assert StoredFrame.model_validate_json(sidecar) == frame
    assert store.get(frame.header) == frame
    assert store.load(EXPECTED_PATH) == frame


def test_saving_identical_bytes_again_is_idempotent(tmp_path):
    store = FrameStore(tmp_path)
    image = make_image(FITS_193)

    first = store.save(image, QUERY)

    assert store.save(image, QUERY) == first
    assert len(all_files(tmp_path)) == 2


def test_different_bytes_for_the_same_observation_are_never_overwritten(tmp_path):
    store = FrameStore(tmp_path)
    original = make_image(FITS_193, fill=7)
    store.save(original, QUERY)

    with pytest.raises(FrameConflictError, match="refusing to overwrite"):
        store.save(make_image(FITS_193, fill=200), QUERY)

    assert (tmp_path / EXPECTED_PATH).read_bytes() == original.jp2


def test_missing_jp2_with_committed_sidecar_is_repaired(tmp_path):
    store = FrameStore(tmp_path)
    image = make_image(FITS_193)
    store.save(image, QUERY)
    (tmp_path / EXPECTED_PATH).unlink()

    assert store.get(image.header) is None

    store.save(image, QUERY)

    assert (tmp_path / EXPECTED_PATH).read_bytes() == image.jp2


def image_with_jp2(jp2: bytes) -> HelioviewerImage:
    return HelioviewerImage(
        source_id=11, image_id=1, header=HelioviewerJP2Header.from_xml(jp2), jp2=jp2
    )


@pytest.mark.parametrize(
    "jp2",
    [
        make_jp2(FITS_193)[:-30],
        make_jp2(FITS_193, mode="RGB"),
        make_jp2(FITS_193, size=32),
    ],
    ids=["truncated", "rgb", "wrong-size"],
)
def test_images_that_do_not_decode_as_described_are_not_written(tmp_path, jp2):
    store = FrameStore(tmp_path)

    with pytest.raises(ValueError):
        store.save(image_with_jp2(jp2), QUERY)

    assert all_files(tmp_path) == []


def test_non_aia_frames_are_rejected(tmp_path):
    image = make_image(make_fits(171, TELESCOP="SOHO"))

    with pytest.raises(ValueError, match="Only SDO/AIA"):
        FrameStore(tmp_path).save(image, QUERY)


def test_2010_headers_with_telescope_sdo_aia_are_accepted(tmp_path):
    image = make_image(make_fits(171, "2010-07-01T00:00:42.62", TELESCOP="SDO/AIA"))
    frame = FrameStore(tmp_path).save(image, QUERY)
    assert frame.header.telescope == "SDO/AIA"
    assert FrameStore(tmp_path).get(image.header) is not None


def test_failed_write_leaves_no_partial_or_temporary_file(tmp_path, monkeypatch):
    def failing_replace(source, destination):
        raise OSError("disk full")

    # FrameStore writes through solarsight.io.atomic_write.
    monkeypatch.setattr(io_module.os, "replace", failing_replace)

    with pytest.raises(OSError, match="disk full"):
        FrameStore(tmp_path).save(make_image(FITS_193), QUERY)

    assert all_files(tmp_path) == []


def test_verify_passes_for_a_clean_store(tmp_path):
    store = FrameStore(tmp_path)
    store.save(make_image(FITS_193), QUERY)
    store.save(make_image(make_fits(171)), QUERY)

    assert store.verify() == []


def test_verify_reports_damaged_missing_orphaned_and_temporary_files(tmp_path):
    store = FrameStore(tmp_path)
    store.save(make_image(FITS_193), QUERY)
    store.save(make_image(make_fits(171)), QUERY)

    tampered = tmp_path / EXPECTED_PATH
    data = bytearray(tampered.read_bytes())
    data[-10] ^= 0xFF
    tampered.write_bytes(bytes(data))

    missing = store.path_for(make_image(make_fits(171)).header)
    missing.unlink()

    orphan = tmp_path / "aia/193/2013/01/orphan.jp2"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"partial")
    (orphan.parent / ".orphan.json.tmp").write_bytes(b"partial")

    problems = "\n".join(store.verify())

    assert "sha256 does not match" in problems
    assert "JP2 file is missing" in problems
    assert "orphan.jp2: JP2 without sidecar" in problems
    assert ".orphan.json.tmp: leftover temporary file" in problems
