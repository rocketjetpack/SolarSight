"""The daily cache gives the model exactly the input the training cache would."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from cache_workspace import CACHE, TABLE

from solarsight.config import DataConfig
from solarsight.data.dataset import CacheReader, ScssNetDataset
from solarsight.models.frames import DailyFrameRecord
from solarsight.preprocessing.cache import build_cache
from solarsight.preprocessing.daily_cache import build_daily_cache


def daily_manifest_from(workspace_root, cache_dir, path):
    """A daily manifest that points at the same stored frames as the training samples."""
    samples = pd.read_parquet(cache_dir / "samples.parquet")
    lines = []
    for _, row in samples.iterrows():
        requested = pd.Timestamp(row["time"]).floor("D").to_pydatetime()
        for w in (171, 193):
            lines.append(DailyFrameRecord(
                requested_date=requested, wavelength=w, source_id=10 if w == 171 else 11,
                status="stored", frame=row[f"frame_{w}"], sha256="0" * 64,
                date_obs=pd.Timestamp(row["time"]).to_pydatetime(), time_offset_seconds=7.84,
                recorded_at=requested,
            ).model_dump_json())
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_daily_cache_reproduces_training_inputs(workspace):
    root, config = workspace
    train = build_cache(config)
    manifest = daily_manifest_from(root, train, root / "daily.jsonl")
    daily = build_daily_cache(manifest, train, root / "processed/daily", config, workers=1)

    meta_t = json.loads((train / "preprocess_config.json").read_text())
    meta_d = json.loads((daily / "preprocess_config.json").read_text())
    assert meta_d["normalization"] == meta_t["normalization"]
    assert meta_d["kind"] == "daily"

    rt, rd = CacheReader(train), CacheReader(daily)
    assert rd.samples["split"].unique().tolist() == ["daily"]
    assert not rd.samples["has_coronal_hole"].any()
    assert rd.samples["sample_id"].str.startswith("daily_").all()
    assert len(rd.samples) == len(rt.samples)
    np.testing.assert_array_equal(np.asarray(rd.images), np.asarray(rt.images))
    for w in (171, 193):
        np.testing.assert_allclose(rd.samples[f"median_byte_{w}"], rt.samples[f"median_byte_{w}"])
        assert rd.samples[f"available_{w}"].tolist() == rt.samples[f"available_{w}"].tolist()

    cfg = DataConfig(cache=train, image_size=CACHE)
    ds_t = ScssNetDataset(train, "train", cfg)
    ds_d = ScssNetDataset(daily, "daily", cfg)
    t_ids = rt.samples.loc[ds_t.indices, "time"].tolist()
    for k, t in enumerate(t_ids):
        j = int(np.argmin(abs(rd.samples["time"] - t)))  # the daily sample for that day
        assert torch.equal(ds_t[k]["image"], ds_d[j]["image"])
    report = json.loads((daily / "report.json").read_text())
    assert report["samples"] == len(rt.samples)
    with pytest.raises(FileExistsError):
        build_daily_cache(manifest, train, root / "processed/daily", config, workers=1)
