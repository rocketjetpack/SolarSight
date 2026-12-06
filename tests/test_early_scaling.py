"""Helioviewer's first AIA files (June 2010 - January 2011) are byte-scaled differently.

Their scaling is read per file from the embedded header (intensity.frame_scaling), so an early
file gives the model the same input as a standard file of the same scene, and an existing
daily cache can be brought up to date without re-registering frames (rescale_daily_cache).
"""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from cache_workspace import CACHE, TABLE, build_workspace
from test_daily_cache import daily_manifest_from

from solarsight.config import DataConfig
from solarsight.data.dataset import CacheReader, ScssNetDataset
from solarsight.preprocessing.cache import build_cache
from solarsight.preprocessing.daily_cache import build_daily_cache, rescale_daily_cache
from solarsight.preprocessing.decode import decode_jp2, read_embedded_fits_keywords
from solarsight.preprocessing.frame import inversion_ratio
from solarsight.preprocessing.intensity import (
    EARLY_DATA_MAX,
    EARLY_SETUP,
    UnknownScaling,
    bytes_to_dn_per_s,
    frame_scaling,
    relative_log,
)


def _early_bytes(dn: np.ndarray, wavelength: int, top: float) -> np.ndarray:
    """bytscl of alog10 (sqrt for 171) between the image's own extremes, as jp2gen 0.8."""
    clipped = np.minimum(dn, top)
    if wavelength == 171:
        scaled = np.sqrt(np.maximum(clipped, 0)) / np.sqrt(top)
    else:
        scaled = np.where(clipped > 0, np.log10(np.maximum(clipped, 1e-30)), 0) / np.log10(top)
        scaled[clipped <= 0] = 0
    return np.clip(np.floor(scaled * 255.9999), 0, 255)


@pytest.mark.parametrize("wavelength", [94, 171, 193])
def test_early_files_decode_to_dn_per_s(wavelength):
    rng = np.random.default_rng(0)
    exptime = 2.9
    dn = np.round(10 ** rng.uniform(0, 3.6, 20_000))
    dn[:2] = [0, 1]
    top = min(EARLY_DATA_MAX[wavelength], float(dn.max()))
    encoded = _early_bytes(dn, wavelength, top)
    scaling = frame_scaling(wavelength, {"HV_HVS_DETAILS_FILENAME": EARLY_SETUP,
                                         "EXPTIME": str(exptime), "DATAMAX": str(dn.max())})
    decoded = bytes_to_dn_per_s(encoded, wavelength, scaling) * exptime
    inside = (dn >= 1) & (dn < top)
    if wavelength == 171:  # within one byte width in sqrt(DN)
        error = np.abs(np.sqrt(decoded[inside]) - np.sqrt(dn[inside]))
        assert error.max() <= np.sqrt(top) / 256 * 0.51
    else:  # within half a byte width in log10(DN): the byte centre
        error = np.abs(np.log10(decoded[inside]) - np.log10(dn[inside]))
        assert error.max() <= np.log10(top) / 256 * 0.51
    # The standard scaling gets the contrast wrong (193: 2.10 decades over 255 bytes, not 3.6)
    if wavelength == 193:
        span_early = relative_log(193, 255.0, scaling=scaling)[0]
        span_standard = relative_log(193, 255.0)[0]
        assert span_early == pytest.approx(-np.log10(top) * 255 / 256, rel=1e-6)
        assert span_standard == pytest.approx(-np.log10(2500 / 20), rel=1e-6)


def test_which_files_have_their_own_scaling():
    assert frame_scaling(193, {}) is None  # later files carry no setup keyword
    assert frame_scaling(193, {"HV_HVS_DETAILS_FILENAME": "hvs_version5.pro"}) is None
    with pytest.raises(UnknownScaling):
        frame_scaling(193, {"HV_HVS_DETAILS_FILENAME": "hvs_version2.pro", "EXPTIME": "2"})
    with pytest.raises(UnknownScaling):
        frame_scaling(193, {"HV_HVS_DETAILS_FILENAME": EARLY_SETUP})  # no EXPTIME
    # The top of the scale: dataMax, or the image maximum when that is lower.
    full = frame_scaling(193, {"HV_HVS_DETAILS_FILENAME": EARLY_SETUP, "EXPTIME": "1",
                               "DATAMAX": "12066"})
    low = frame_scaling(193, {"HV_HVS_DETAILS_FILENAME": EARLY_SETUP, "EXPTIME": "1",
                              "DATAMAX": "900"})
    assert full.high == pytest.approx(5500 ** (255.5 / 256))
    assert low.high == pytest.approx(900 ** (255.5 / 256))


def _contrast(reader: CacheReader, sample: int, wavelength: int, standard=False) -> float:
    """log10 brightness of the feature patch over the disk around it, from the registered
    bytes and the frame's own table (unclipped); ``standard``: decoded as a standard file."""
    row = reader.samples.iloc[sample]
    scaling = None if standard else CacheReader.scaling(row, wavelength)
    table = relative_log(wavelength, float(row[f"median_byte_{wavelength}"]), scaling=scaling)
    image = table[np.asarray(reader.images[sample, reader.wavelengths.index(wavelength)])]
    c = CACHE // 64  # the workspace's patch and disk, in cache pixels
    patch = np.median(image[25 * c:27 * c, 30 * c:34 * c])
    disk = np.median(image[40 * c:44 * c, 30 * c:34 * c])
    return float(patch - disk)


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_an_early_file_gives_the_model_the_input_of_a_standard_one(tmp_path):
    early = frozenset({(0, 171), (0, 193)})
    _, standard_config = build_workspace(tmp_path / "standard")
    _, early_config = build_workspace(tmp_path / "early", early=early)
    standard, scaled = build_cache(standard_config), build_cache(early_config)

    frames = pd.read_parquet(scaled / "frames.parquet")
    marked = frames[frames.scale_kind != ""]
    assert set(zip(marked.sample_index, marked.wavelength)) == early
    assert set(marked.scale_kind) == {"log10", "sqrt"}
    assert marked.inversion_ratio.between(0.9, 1.1).all()  # the header check passes
    assert "inversion_outlier" not in ";".join(frames["flags"])

    a, b = CacheReader(standard), CacheReader(scaled)
    assert a.samples.sample_id[0] == b.samples.sample_id[0]
    for wavelength in (171, 193):
        truth = _contrast(a, 0, wavelength)
        assert abs(_contrast(b, 0, wavelength) - truth) < 0.03 * abs(truth)
    # Decoded as a standard file, the early 193 frame loses contrast (here ~20%: the synthetic
    # scene spans 2.6 decades in DN against the standard scaling's 2.1).
    truth = _contrast(a, 0, 193)
    assert abs(_contrast(b, 0, 193, standard=True) - truth) > 0.12 * abs(truth)

    # The model input (normalised, clipped) of the early file matches the standard one's.
    config = DataConfig(cache=standard, image_size=CACHE, channel_dropout=0.0,
                        features=["coronal_hole"])
    x = ScssNetDataset(standard, "train", config)[0]["image"][:2]
    y = ScssNetDataset(scaled, "train", config)[0]["image"][:2]
    on_disk = ScssNetDataset(standard, "train", config)[0]["loss_mask"][0] > 0
    assert float((x - y).abs()[:, on_disk].median()) < 0.05


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_rescaling_an_old_daily_cache_matches_a_rebuild(tmp_path):
    root, config = build_workspace(tmp_path, early=frozenset({(0, 171), (0, 193), (2, 193)}))
    train = build_cache(config)
    manifest = daily_manifest_from(root, train, root / "daily.jsonl")
    rebuilt = build_daily_cache(manifest, train, root / "processed/daily_new", config, workers=1)

    # The same cache as the code before per-frame scalings wrote it.
    old = root / "processed/daily_old"
    shutil.copytree(rebuilt, old)
    frames = pd.read_parquet(old / "frames.parquet")
    samples = pd.read_parquet(old / "samples.parquet")
    for i in frames.index[frames.scale_kind != ""]:
        data = (config.paths.frame_store / frames.at[i, "frame"]).read_bytes()
        frames.at[i, "inversion_ratio"] = inversion_ratio(
            decode_jp2(data, 0), int(frames.at[i, "wavelength"]), read_embedded_fits_keywords(data))
        frames.at[i, "flags"] = "inversion_outlier"
    frames.drop(columns=["scale_kind", "scale_low", "scale_high"]).to_parquet(
        old / "frames.parquet", index=False)
    samples.drop(columns=[c for c in samples if c.startswith("scale_")]).to_parquet(
        old / "samples.parquet", index=False)
    (old / "predictions_old.npy").write_bytes(b"stale")

    out = rescale_daily_cache(old, root / "processed/daily_rescaled", config, workers=1)
    for table in ("frames.parquet", "samples.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(out / table),
                                      pd.read_parquet(rebuilt / table), check_like=True)
    assert (out / "images.npy").stat().st_ino == (old / "images.npy").stat().st_ino
    assert not (out / "predictions_old.npy").exists()
    meta = json.loads((out / "preprocess_config.json").read_text())
    assert meta["rescaled_from"] == str(old)
    report = json.loads((out / "report.json").read_text())
    assert report["frames_by_scaling"] == {"standard": 3, "log10": 2, "sqrt": 1}
    reader = CacheReader(out)
    assert reader.luts.shape[0] == len(reader.samples)
