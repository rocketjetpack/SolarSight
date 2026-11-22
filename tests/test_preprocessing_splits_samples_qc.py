from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from jp2_factory import make_fits
from pydantic import ValidationError

from solarsight.models.annotations import (
    AnnotationPolygon,
    ImageCoordinateSystem,
    ImageGeometry,
    SolarAnnotation,
    SolarObservation,
    SourceMetadata,
)
from solarsight.models.frames import AnnotationFrameRecord
from solarsight.models.helioviewer import HelioviewerJP2Header
from solarsight.preprocessing import qc
from solarsight.preprocessing.samples import assemble_samples
from solarsight.preprocessing.splits import SplitConfig, YearBlocks, assign_splits

SHA = "0" * 64

# --- splits -------------------------------------------------------------------

CONFIG = SplitConfig(
    years={2013: YearBlocks(validation=[3], test=[9])}, buffer_days=7
)


def t(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.mark.parametrize(
    ("time", "expected"),
    [
        (t(2013, 3, 15), "validation"),
        (t(2013, 9, 30, 23), "test"),
        (t(2013, 6, 1), "train"),
        (t(2013, 2, 25), "buffer"),  # within 7 days before the validation block
        (t(2013, 4, 6), "buffer"),  # within 7 days after it
        (t(2013, 4, 9), "train"),
        (t(2013, 10, 7, 23), "buffer"),
    ],
)
def test_assign_splits(time, expected):
    assert assign_splits([time], CONFIG) == [expected]


def test_unconfigured_year_raises_and_overlap_is_rejected():
    with pytest.raises(ValueError, match="2014"):
        assign_splits([t(2014, 1, 1)], CONFIG)
    with pytest.raises(ValidationError):
        YearBlocks(validation=[3, 4], test=[4])


# --- samples ------------------------------------------------------------------


def make_annotation(timestamp: datetime, feature: str) -> SolarAnnotation:
    prefix, wl = ("ch", 193) if feature == "coronal_hole" else ("ar", 171)
    return SolarAnnotation(
        source=SourceMetadata(
            archive=f"{prefix}_custom.zip",
            original_file=f"{prefix}_custom/{timestamp:%Y%m%d_%H%M%S}_{wl}.txt",
        ),
        observation=SolarObservation(timestamp=timestamp, wavelength_angstrom=wl),
        image_geometry=ImageGeometry(width=4096, height=4096, solar_radius_pixels=1600),
        coordinate_system=ImageCoordinateSystem(origin="upper_left"),
        feature_type=feature,
        polygons=[AnnotationPolygon(source_id=0, vertices=[(0, 0), (1, 0), (1, 1)])],
    )


def record(a: SolarAnnotation, wavelength: int, frame: str | None) -> AnnotationFrameRecord:
    annotated = wavelength == a.observation.wavelength_angstrom
    common = dict(
        annotation_file=a.source.original_file,
        feature_type=a.feature_type,
        annotated_wavelength=a.observation.wavelength_angstrom,
        wavelength=wavelength,
        source_id=1,
        requested_date=a.observation.timestamp,
        recorded_at=a.observation.timestamp,
    )
    if frame is None:
        return AnnotationFrameRecord(
            **common, status="failed", error_type="time_offset", error_message="none"
        )
    return AnnotationFrameRecord(
        **common,
        status="stored",
        frame=frame,
        sha256=SHA,
        date_obs=a.observation.timestamp,
        time_offset_seconds=0.0,
        exact_match=True if annotated else None,
        radius_ratio=1.0 if annotated else None,
    )


def test_assemble_merges_close_ch_and_ar_and_uses_annotated_frames():
    ch = make_annotation(t(2013, 1, 1, 0, 0, 7), "coronal_hole")
    ar = make_annotation(t(2013, 1, 1, 0, 0, 12), "active_region")
    late = make_annotation(t(2013, 1, 2), "coronal_hole")
    manifest = {}
    for a in (ch, ar, late):
        for wl in (171, 193, 304):
            frame = None if (a is late and wl == 304) else f"{a.source.original_file}-{wl}.jp2"
            manifest[(a.source.original_file, wl)] = record(a, wl, frame)

    samples = assemble_samples([late, ar, ch], manifest, wavelengths=(171, 193, 304))
    assert len(samples) == 2
    merged, single = samples
    assert {label.feature_type for label in merged.labels} == {"coronal_hole", "active_region"}
    # Each labelled channel uses the frame its label was drawn on.
    assert merged.frame_for(171).frame == f"{ar.source.original_file}-171.jp2"
    assert merged.frame_for(193).frame == f"{ch.source.original_file}-193.jp2"
    # Other channels come from the earliest annotation.
    assert merged.frame_for(304).frame == f"{ch.source.original_file}-304.jp2"
    assert single.frame_for(304).frame is None
    assert merged.sample_id == "2013_01_01__00_00_07_00"


def test_assemble_keeps_same_feature_annotations_separate():
    a = make_annotation(t(2013, 1, 1, 0, 0, 0), "coronal_hole")
    b = make_annotation(t(2013, 1, 1, 0, 0, 30), "coronal_hole")
    manifest = {
        (x.source.original_file, 193): record(x, 193, f"{x.source.original_file}.jp2")
        for x in (a, b)
    }
    assert len(assemble_samples([a, b], manifest, wavelengths=(193,))) == 2


# --- qc -----------------------------------------------------------------------


def test_quality_bits_ignore_expected_quicklook_bit():
    assert qc.quality_bits(1073741824) == []
    assert qc.quality_bits(1073741828) == [2]
    assert qc.quality_bits(None) == []


def test_header_flags():
    good = HelioviewerJP2Header.model_validate(
        make_fits(NAXIS1="4096", NAXIS2="4096", CRPIX1="2048.5", CRPIX2="2048.5",
                  CDELT1="0.6", CDELT2="0.6", R_SUN="1600")
    )
    assert qc.header_flags(good) == []
    bad = good.model_copy(update={"crpix1": 2200.0, "r_sun_pixels": 1400.0})
    assert qc.header_flags(bad) == ["header_center", "header_radius"]


def test_image_stats_and_histogram():
    size = 128
    image = np.full((size, size), 100, dtype=np.uint8)
    image[40:60, 40:60] = 0  # dark-clipped region on the disk
    hist = qc.disk_histogram(image)
    assert hist.sum() > 0 and hist[0] == 400
    stats = qc.image_stats(image, hist)
    assert stats["disk_median"] == pytest.approx(100, abs=0.5)
    assert stats["disk_frac_floor"] == pytest.approx(400 / hist.sum())


def test_keyword_flags_use_missvals():
    assert qc.keyword_flags({"MISSVALS": "0"}) == []
    assert qc.keyword_flags({"MISSVALS": "12"}) == ["missing_pixels"]
    assert qc.keyword_flags({}) == []
    assert qc.keyword_int({"NSATPIX": "3"}, "NSATPIX") == 3


def test_flag_outliers_finds_a_brightness_spike():
    dates = pd.date_range("2013-01-01", periods=60, freq="D", tz="UTC")
    frames = pd.DataFrame(
        {
            "wavelength": 193,
            "lvl_num": 1.5,
            "date_obs": dates,
            "disk_median": 100.0 + np.sin(np.arange(60)),
            "disk_frac_255": 0.0,
        }
    )
    frames.loc[30, "disk_median"] = 160.0
    frames.loc[10, "disk_frac_255"] = 0.02
    flags = qc.flag_outliers(frames)
    assert flags[30] == "brightness_outlier"
    assert flags[10] == "saturation"
    assert (flags.drop([10, 30]) == "").all()
