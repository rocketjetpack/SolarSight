from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from solarsight.models.helioviewer import (
    JP2_SIGNATURE,
    HelioviewerClosestImage,
    HelioviewerImage,
    HelioviewerJP2Header,
    HelioviewerRequest,
    HelioviewerResult,
)

REQUESTED = datetime(2012, 5, 15, 0, 0, 0, 340000, tzinfo=UTC)

# Values from the live AIA 171 header nearest REQUESTED.
FITS_171 = {
    "DATE-OBS": "2012-05-15T00:00:00.34",
    "TELESCOP": "SDO",
    "INSTRUME": "AIA_3",
    "WAVELNTH": "171",
    "NAXIS1": "4096",
    "NAXIS2": "4096",
    "CRPIX1": "2062.6899",
    "CRPIX2": "2044.7500",
    "CDELT1": "0.59907600",
    "CDELT2": "0.59907600",
    "CROTA2": "0.10262700",
    "R_SUN": "1584.6080",
}

# Values from the live AIA 193 header nearest REQUESTED for the keys these tests
# depend on. Other keys are copied from 171.
FITS_193 = {
    **FITS_171,
    "DATE-OBS": "2012-05-14T23:59:55.84",
    "WAVELNTH": "193",
    "CRPIX1": "2050.4700",
    "R_SUN": "1581.3798",
}


def make_header_xml(fits: dict[str, str | None]) -> bytes:
    """Build a getJP2Header-style response. Keys set to None are left out."""
    keys = "".join(f"<{key}>{value}</{key}>" for key, value in fits.items() if value is not None)
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f"<meta><fits>{keys}</fits><helioviewer></helioviewer></meta>"
    ).encode()


def make_jp2(header_xml: bytes) -> bytes:
    """Build a stand-in JP2 file: signature, embedded XML header, then filler."""
    return JP2_SIGNATURE + b"\x00" * 64 + header_xml + b"\xff\x4f" + b"\x00" * 64


def make_header(fits: dict[str, str | None] = FITS_171) -> HelioviewerJP2Header:
    return HelioviewerJP2Header.from_xml(make_header_xml(fits))


def make_image(source_id=10, fits=FITS_171, jp2_fits=None) -> HelioviewerImage:
    return HelioviewerImage(
        source_id=source_id,
        image_id=25210063,
        header=make_header(fits),
        jp2=make_jp2(make_header_xml(jp2_fits or fits)),
    )


def make_request(**overrides) -> HelioviewerRequest:
    return HelioviewerRequest(**{"date": REQUESTED, "source_ids": (10, 11), **overrides})


# HelioviewerRequest


def test_params_for_formats_utc_date_with_milliseconds():
    request = make_request()

    assert request.params_for(10) == {"date": "2012-05-15T00:00:00.340Z", "sourceId": 10}
    assert request.params_for(11) == {"date": "2012-05-15T00:00:00.340Z", "sourceId": 11}


def test_params_for_rejects_source_outside_request():
    with pytest.raises(ValueError, match="not part of this request"):
        make_request().params_for(12)


def test_params_for_converts_other_timezones_to_utc():
    plus_two = timezone(timedelta(hours=2))
    request = make_request(date=datetime(2012, 5, 15, 2, 0, 0, 340000, tzinfo=plus_two))

    assert request.params_for(10)["date"] == "2012-05-15T00:00:00.340Z"


def test_request_defaults_to_60_second_tolerance():
    assert make_request().max_time_offset == timedelta(seconds=60)


@pytest.mark.parametrize(
    "overrides",
    [
        {"date": datetime(2012, 5, 15)},
        {"source_ids": ()},
        {"source_ids": (10, 10)},
        {"source_ids": (0,)},
        {"max_time_offset": timedelta(0)},
        {"max_time_offset": timedelta(seconds=-1)},
        {"unexpected": 1},
    ],
    ids=[
        "naive-date",
        "no-sources",
        "duplicate-sources",
        "non-positive-source",
        "zero-tolerance",
        "negative-tolerance",
        "extra-field",
    ],
)
def test_request_rejects_invalid_input(overrides):
    with pytest.raises(ValidationError):
        make_request(**overrides)


@pytest.mark.parametrize(
    "date_obs, max_time_offset, expected",
    [
        ("2012-05-15T00:00:00.34", timedelta(seconds=60), True),
        ("2012-05-14T23:59:55.84", timedelta(seconds=60), True),
        ("2012-05-14T23:59:55.84", timedelta(seconds=1), False),
        ("2012-05-14T23:59:55.84", timedelta(seconds=4.5), True),
    ],
    ids=["exact", "193-within-default", "193-beyond-1s", "at-limit"],
)
def test_within_time_tolerance(date_obs, max_time_offset, expected):
    request = make_request(max_time_offset=max_time_offset)
    header = make_header({**FITS_171, "DATE-OBS": date_obs})

    assert request.within_time_tolerance(header) is expected


def test_nearest_frame_years_away_is_outside_tolerance():
    # Helioviewer answers a 1990 request (before SDO launched) with a 2010 frame.
    request = make_request(date=datetime(1990, 1, 1, tzinfo=UTC), source_ids=(10,))
    header = make_header({**FITS_171, "DATE-OBS": "2010-06-02T00:05:36.06Z"})

    assert not request.within_time_tolerance(header)


# HelioviewerClosestImage


def test_closest_image_parses_numeric_string_id():
    response = {"id": "25210063", "date": "2012-05-15 00:00:00", "name": "AIA 171"}

    assert HelioviewerClosestImage.model_validate(response).id == 25210063


def test_closest_image_requires_id():
    with pytest.raises(ValidationError):
        HelioviewerClosestImage.model_validate({"date": "2012-05-15 00:00:00"})


# HelioviewerJP2Header


def test_header_parses_standalone_and_embedded_xml():
    xml = make_header_xml(FITS_171)
    header = HelioviewerJP2Header.from_xml(xml)

    assert header == HelioviewerJP2Header.from_xml(make_jp2(xml))
    assert header.date_obs == REQUESTED
    assert header.wavelength_angstrom == 171
    assert header.width == header.height == 4096
    assert header.crpix1 == pytest.approx(2062.6899)
    assert header.r_sun_pixels == pytest.approx(1584.608)


@pytest.mark.parametrize("date_obs", ["2012-05-15T00:00:00.34", "2012-05-15T00:00:00.34Z"])
def test_header_date_obs_is_utc_with_or_without_zone(date_obs):
    assert make_header({**FITS_171, "DATE-OBS": date_obs}).date_obs == REQUESTED


def test_header_ignores_unused_fits_keys():
    assert make_header({**FITS_171, "WAVE_STR": "171_THIN"}) == make_header()


def test_header_records_quality_and_exposure_when_present():
    header = make_header({**FITS_171, "QUALITY": "1073741824", "EXPTIME": "1.9994820"})

    assert header.quality == 1073741824
    assert header.exptime == pytest.approx(1.999482)


def test_header_quality_and_exposure_are_optional():
    header = make_header()

    assert header.quality is None and header.exptime is None


def test_header_requires_r_sun():
    with pytest.raises(ValidationError):
        make_header({**FITS_171, "R_SUN": None})


def test_header_reports_malformed_xml_as_value_error():
    with pytest.raises(ValueError, match="Malformed XML"):
        HelioviewerJP2Header.from_xml(b"<meta><fits><NAXIS1>4096</fits></meta>")


def test_header_requires_meta_block():
    with pytest.raises(ValueError, match="No <meta>"):
        HelioviewerJP2Header.from_xml(JP2_SIGNATURE + b"\x00" * 128)


# HelioviewerImage


def test_image_accepts_jp2_matching_checked_header():
    assert make_image().header.wavelength_angstrom == 171


def test_image_rejects_non_jp2_bytes():
    with pytest.raises(ValidationError, match="not a JPEG2000 file"):
        HelioviewerImage(
            source_id=10,
            image_id=25210063,
            header=make_header(),
            jp2=b"\x89PNG\r\n\x1a\n" + make_header_xml(FITS_171),
        )


def test_image_rejects_jp2_from_a_different_frame():
    with pytest.raises(ValidationError, match="does not match the checked header"):
        make_image(jp2_fits={**FITS_171, "DATE-OBS": "2012-05-15T00:00:36.34"})


def test_image_rejects_wavelength_that_does_not_match_source():
    with pytest.raises(ValidationError, match="is AIA 171"):
        make_image(source_id=10, fits=FITS_193)


# HelioviewerResult


def test_result_accepts_all_sources_in_request_order():
    result = HelioviewerResult(
        request=make_request(),
        images=(make_image(10, FITS_171), make_image(11, FITS_193)),
    )

    assert result.time_offsets == {10: timedelta(0), 11: timedelta(seconds=-4.5)}


@pytest.mark.parametrize("source_ids", [(10,), (11, 10)], ids=["missing", "reordered"])
def test_result_rejects_missing_or_reordered_images(source_ids):
    images = {10: make_image(10, FITS_171), 11: make_image(11, FITS_193)}

    with pytest.raises(ValidationError, match="do not match the requested sources"):
        HelioviewerResult(
            request=make_request(),
            images=tuple(images[source_id] for source_id in source_ids),
        )


def test_result_rejects_image_outside_time_tolerance():
    with pytest.raises(ValidationError, match="beyond"):
        HelioviewerResult(
            request=make_request(max_time_offset=timedelta(seconds=1)),
            images=(make_image(10, FITS_171), make_image(11, FITS_193)),
        )


def test_models_are_frozen():
    request = make_request()

    with pytest.raises(ValidationError):
        request.max_time_offset = timedelta(seconds=5)
