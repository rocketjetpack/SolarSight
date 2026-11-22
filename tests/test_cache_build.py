"""End-to-end build_cache on a small synthetic frame store."""

import json

import numpy as np
import pandas as pd
import pytest
from cache_workspace import CACHE, TABLE

from solarsight.config import DataConfig
from solarsight.data.dataset import ScssNetDataset
from solarsight.preprocessing.cache import build_cache


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_build_cache_end_to_end(workspace):
    tmp_path, config = workspace
    out = build_cache(config)
    assert out == tmp_path / "processed/synthetic"
    assert not (tmp_path / "processed/.synthetic.partial").exists()

    images = np.load(out / "images.npy")
    assert images.shape == (3, 2, CACHE, CACHE)
    samples = pd.read_parquet(out / "samples.parquet")
    assert samples["split"].tolist() == ["train", "train", "test"]
    assert samples["has_coronal_hole"].tolist() == [True, False, True]

    frames = pd.read_parquet(out / "frames.parquet")
    assert len(frames) == 6 and (frames["excluded"] == "").all()
    assert frames["sha256_ok"].all()
    # Lossless synthetic JP2s: inverting the bytes reproduces DATAMEAN.
    np.testing.assert_allclose(frames["inversion_ratio"], 1.0, atol=0.02)
    assert np.load(out / "frames_hist.npy").shape == (6, 256)

    meta = json.loads((out / "preprocess_config.json").read_text())
    assert meta["cache_format_version"] == 2
    assert set(meta["normalization"]) == {"171", "193"}

    # Labels landed on the patch: CH darker than the disk, AR brighter.
    label_qc = pd.read_parquet(out / "label_qc.parquet")
    ch = label_qc[label_qc.feature_type == "coronal_hole"]["contrast_ratio"]
    ar = label_qc[label_qc.feature_type == "active_region"]["contrast_ratio"]
    assert (ch < 0.6).all() and (ar > 1.5).all()
    assert len(pd.read_parquet(out / "polygon_qc.parquet")) == 3

    splits = json.loads((tmp_path / "splits/synthetic.json").read_text())
    assert splits["test"] == [samples["sample_id"][2]]

    # The dataset reads the new cache.
    ds = ScssNetDataset(out, "train", DataConfig(cache=out, image_size=CACHE))
    item = ds[0]
    assert item["image"].shape == (2 * 2 + 1, CACHE, CACHE)
    assert item["target"][0].sum() > 0


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_refit_normalization_updates_constants_in_place(workspace):
    from solarsight.preprocessing.cache import refit_normalization

    _, config = workspace
    out = build_cache(config)
    before = json.loads((out / "preprocess_config.json").read_text())["normalization"]
    images_mtime = (out / "images.npy").stat().st_mtime_ns
    loose = config.model_copy(
        update={"intensity": config.intensity.model_copy(update={"max_clip_fraction": 0.2})}
    )
    result = refit_normalization(out, loose)
    after = json.loads((out / "preprocess_config.json").read_text())
    # Nothing in the synthetic frames is clipped, so the constants are reproduced exactly.
    assert after["normalization"] == result["normalization"] == before
    assert after["config"]["intensity"]["max_clip_fraction"] == 0.2
    assert "normalization_refit_at" in after
    assert (out / "images.npy").stat().st_mtime_ns == images_mtime


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_build_cache_refuses_to_overwrite(workspace):
    _, config = workspace
    build_cache(config)
    with pytest.raises(FileExistsError):
        build_cache(config)
    build_cache(config, overwrite=True)
