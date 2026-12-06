"""solarsight.art.sources over the tiny hand-built cache and a synthetic frame store."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cache_workspace import CX, CY, TABLE, R
from tiny_cache import SIZE, SQUARE, WAVELENGTHS

from solarsight.art.sources import (
    SolarArchive,
    disk_to_canonical,
    logit_maps,
    model_input,
    probability_maps,
    sigmoid,
)
from solarsight.config import DataConfig
from solarsight.models.unet import build_model
from solarsight.preprocessing.intensity import bytes_to_dn_per_s
from solarsight.preprocessing.labels import rasterize


def test_relative_log_is_zero_on_typical_disk_and_positive_on_bright_feature(cache):
    archive = SolarArchive(cache)
    frame = archive.frame("s0", 193)
    assert frame.data.dtype == np.float32 and frame.shape == (SIZE, SIZE)
    assert frame.unit == "relative_log" and frame.registered
    inside = rasterize([SQUARE], SIZE) > 0
    # Bytes 60 everywhere (= the frame median) except 230 on the labelled square.
    np.testing.assert_allclose(frame.data[~inside], 0.0, atol=1e-6)
    assert (frame.data[inside] > 0.5).all()
    assert frame.provenance()["source"] == "cache"


def test_units_byte_and_dn_per_s(cache):
    archive = SolarArchive(cache)
    raw = archive.frame("s0", 171, unit="byte").data
    assert set(np.unique(raw)) == {60.0, 230.0}
    dn = archive.frame("s0", 171, unit="dn_per_s").data
    np.testing.assert_allclose(dn, bytes_to_dn_per_s(raw, 171), rtol=1e-5)
    with pytest.raises(ValueError):
        archive.frame("s0", 171, unit="kelvin")


def test_censored_bytes_are_marked(cache):
    images = np.load(cache / "images.npy")
    images[0, 3, 0, :5] = 0
    images[0, 3, 1, :7] = 255
    np.save(cache / "images.npy", images)
    frame = SolarArchive(cache).frame("s0", 193)  # channel index 3
    assert frame.censored_low.sum() == 5 and frame.censored_high.sum() == 7


def test_missing_channel_and_unknown_sample_raise(cache):
    archive = SolarArchive(cache)
    with pytest.raises(ValueError, match="not available"):
        archive.frame("s2", 94)
    with pytest.raises(KeyError):
        archive.frame("nope", 193)
    with pytest.raises(ValueError, match="no 1600"):
        archive.frame("s0", 1600)


def test_downsampled_frame_and_sample_filters(cache):
    archive = SolarArchive(cache)
    assert archive.frame("s1", 211, size=32).shape == (32, 32)
    assert archive.sample_ids(feature="coronal_hole") == ["s0", "s2"]
    assert archive.sample_ids(wavelength=94) == ["s0", "s1"]
    assert archive.wavelengths == WAVELENGTHS


def test_labels_masks_and_pixel_mapping(cache):
    archive = SolarArchive(cache)
    labels = archive.labels("s2")
    assert set(labels) == {"coronal_hole", "active_region"}
    assert labels["coronal_hole"][0].shape == (4, 2)
    mask = archive.label_mask("s2", "coronal_hole", size=128)
    assert mask.dtype == bool and np.array_equal(mask, rasterize([SQUARE], 128) > 0)
    assert not archive.label_mask("s1", "coronal_hole").any()
    frame = archive.frame("s2", 193)
    expected = np.asarray(SQUARE) @ disk_to_canonical(SIZE)[:, :2].T + disk_to_canonical(SIZE)[:, 2]
    np.testing.assert_allclose(frame.to_pixels(SQUARE), expected)
    r = frame.radius()
    assert r.min() < 0.05 and abs(float(frame.on_disk().mean()) - np.pi * 0.390625**2) < 0.03


@pytest.fixture
def built(workspace):
    from solarsight.preprocessing.cache import build_cache

    _, config = workspace
    return build_cache(config)


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_native_registered_frame_matches_cache(built):
    archive = SolarArchive(built)
    sid = archive.sample_ids()[0]
    cached = archive.frame(sid, 193)  # 64 px from the cache
    native = archive.frame(sid, 193, size=128)  # decoded from the JP2, registered in float
    assert native.provenance()["source"] == "native_jp2" and native.shape == (128, 128)
    assert native.valid.mean() > 0.9
    import cv2

    down = cv2.resize(native.data, (64, 64), interpolation=cv2.INTER_AREA)
    disk = cached.on_disk(0.9)
    corr = np.corrcoef(down[disk], cached.data[disk])[0, 1]
    assert corr > 0.95


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_unregistered_native_frame_maps_disk_centre_to_header_centre(built):
    archive = SolarArchive(built)
    sid = archive.sample_ids()[0]
    frame = archive.frame(sid, 171, size=128, registered=False)
    assert not frame.registered and frame.shape == (128, 128)
    np.testing.assert_allclose(frame.to_pixels([(0.0, 0.0)])[0], [CX, CY], atol=1e-6)
    np.testing.assert_allclose(frame.to_pixels([(1.0, 0.0)])[0], [CX + R, CY], atol=1e-6)
    r = frame.radius()
    assert r[int(CY), int(CX)] < 0.03


@pytest.fixture
def run(cache):
    torch.manual_seed(0)
    config = DataConfig(cache=cache, image_size=64)
    model = build_model(in_channels=2 * len(WAVELENGTHS) + 1, classes=2,
                        encoder_name="resnet18", encoder_weights=None).eval()
    return SimpleNamespace(model=model, data_config=config, thresholds={})


def test_model_input_logits_and_probabilities(run):
    image = model_input(run, "s1")
    assert tuple(image.shape) == (2 * len(WAVELENGTHS) + 1, 64, 64)
    logits = logit_maps(run, "s1", size=128)
    assert set(logits) == {"coronal_hole", "active_region"}
    assert logits["coronal_hole"].shape == (128, 128)
    probs = probability_maps(run, "s1", size=128)
    np.testing.assert_allclose(probs["active_region"], sigmoid(logits["active_region"]), atol=1e-6)
    assert 0.0 <= probs["coronal_hole"].min() and probs["coronal_hole"].max() <= 1.0
    with pytest.raises(KeyError):
        model_input(run, "missing")


def test_model_output_is_masked_off_disk_by_default(run):
    from solarsight.art.sources import OFF_DISK_LOGIT
    from solarsight.preprocessing.geometry import radius_grid

    masked = logit_maps(run, "s0", size=128)["coronal_hole"]
    raw = logit_maps(run, "s0", size=128, max_radius=None)["coronal_hole"]
    off = radius_grid(128) > 1.0
    assert np.all(masked[off] == OFF_DISK_LOGIT)
    np.testing.assert_allclose(masked[~off], raw[~off])
    assert not np.all(raw[off] == OFF_DISK_LOGIT)
    assert probability_maps(run, "s0", size=128)["coronal_hole"][off].max() < 1e-12


def test_canonical_to_disk_inverts_disk_to_canonical():
    from solarsight.art.sources import apply_affine, canonical_to_disk

    pts = np.array([[0.0, 0.0], [1.0, 0.0], [-0.3, 0.8]])
    for size in (512, 2048):
        back = apply_affine(canonical_to_disk(size), apply_affine(disk_to_canonical(size), pts))
        np.testing.assert_allclose(back, pts, atol=1e-12)


def test_time_window_accepts_naive_and_aware_bounds(cache):
    archive = SolarArchive(cache)  # samples on 2013-01-01, -02, -03 (UTC)
    assert archive.sample_ids(start="2013-01-02") == ["s1", "s2"]
    assert archive.sample_ids(start="2013-01-02", end="2013-01-03") == ["s1"]
    import pandas as pd

    aware = pd.Timestamp("2013-01-02T00:00", tz="US/Eastern")  # 05:00 UTC, after s1
    assert archive.sample_ids(start=aware) == ["s2"]


def test_provenance_reports_censoring_on_and_off_disk(cache):
    images = np.load(cache / "images.npy")
    images[0, 3, :2, :] = 0  # top rows: off the disk
    np.save(cache / "images.npy", images)
    p = SolarArchive(cache).frame("s0", 193).provenance()
    assert p["censored_low_on_disk"] == 0.0 and p["censored_low_off_disk"] > 0.0
    assert "censored_low_fraction" not in p


def test_carrington_windows():
    from solarsight.art.sources import carrington_windows

    (n, start, end), = carrington_windows(2167)
    assert n == 2167 and str(start.date()) == "2015-08-11" and str(end.date()) == "2015-09-07"


@pytest.mark.parametrize("size", [64, 100, 256, 1024])
def test_registered_frame_radius_is_the_canonical_grid(size):
    import cv2

    from solarsight.art.sources import Frame

    def frame(affine):
        z = np.zeros((size, size), bool)
        return Frame(np.zeros((size, size), np.float32), "byte", 193, "s", None, True, ~z, z,
                     z, affine)

    def by_affine(affine):  # the general formula, which unregistered frames use
        inverse = cv2.invertAffineTransform(affine)
        yy, xx = np.mgrid[0:size, 0:size]
        x = inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]
        y = inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]
        return np.hypot(x, y).astype(np.float32)

    f = frame(disk_to_canonical(size))
    r = f.radius()
    np.testing.assert_array_equal(r, by_affine(disk_to_canonical(size)))
    r[0, 0] = -1.0  # a copy: the cached grid is untouched
    np.testing.assert_array_equal(f.on_disk(0.9), by_affine(disk_to_canonical(size)) <= 0.9)
    shifted = disk_to_canonical(size) + np.array([[0, 0, 3.5], [0, 0, -2.0]])
    g = frame(shifted)
    np.testing.assert_array_equal(g.radius(), by_affine(shifted))
    np.testing.assert_array_equal(g.on_disk(), by_affine(shifted) <= 1.0)
