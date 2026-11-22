"""The filament cache: training-cache inputs, MAGFiLO labels with annotator votes, exclusions."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from cache_workspace import CACHE, TABLE

from solarsight.config import DataConfig, FilamentCacheConfig
from solarsight.data.dataset import CacheReader, ScssNetDataset
from solarsight.models.filaments import (
    AnnotationInstance,
    FilamentObservation,
    FilamentPolygon,
    GongGeometry,
)
from solarsight.models.frames import LabelFrameRecord
from solarsight.preprocessing.cache import build_cache
from solarsight.preprocessing.filament_cache import build_filament_cache

SQUARE = [(-0.3, -0.3), (0.2, -0.3), (0.2, 0.2), (-0.3, 0.2)]
SHIFTED = [(x + 0.2, y) for x, y in SQUARE]


def observation(time, kind):
    def inst(k, polys):
        return AnnotationInstance(instance_id=f"{k:06d}-x", batch_code=f"{k:06d}", filaments=[
            FilamentPolygon(source_id=f"a{k}{j}", chirality="left", polygon=p,
                            spine=p[:2], area_source_px=100.0) for j, p in enumerate(polys)])
    instances = {"votes": [inst(1, [SQUARE]), inst(2, [SHIFTED]), inst(3, [])],
                 "empty": [inst(1, []), inst(2, [])],
                 "limb": [inst(1, [SQUARE])]}[kind]
    flags = {"votes": ["empty_instance"], "empty": ["empty_instance"],
             "limb": ["limb_fit_poor"]}[kind]
    return FilamentObservation(
        dataset_version="1.0", dataset_doi="doi:x", license="CC BY-NC 4.0",
        file_name=f"{time:%Y%m%d%H%M%S}Lh.jpeg", image_url="https://x", timestamp=time,
        site_code="L", site="Learmonth",
        geometry=GongGeometry(width=2048, height=2048, cx=1024, cy=1024, radius_px=903,
                              limb_rms_px=0.8, limb_points=700, limb_rays=720),
        instances=instances, flags=flags)


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_filament_cache_inputs_labels_and_exclusions(workspace):
    root, config = workspace
    train = build_cache(config)
    pre = root / "preprocess.yaml"
    pre.write_text(yaml.safe_dump(json.loads(config.model_dump_json())))
    samples = pd.read_parquet(train / "samples.parquet")

    (root / "magfilo").mkdir()
    lines = []
    for k, row in samples.iterrows():
        t = row["time"].to_pydatetime()
        obs = observation(t, ["votes", "empty", "limb"][k])
        (root / "magfilo" / f"{k}.json").write_text(obs.model_dump_json())
        for w in (171, 193):
            lines.append(LabelFrameRecord(
                label_dataset="MAGFiLO", label_feature="filament", label_instrument="GONG",
                label_file=obs.file_name, label_time=t, purpose="test", wavelength=w,
                source_id=10 if w == 171 else 11, status="stored", frame=row[f"frame_{w}"],
                sha256="0" * 64, date_obs=t, time_offset_seconds=1.5, recorded_at=t,
            ).model_dump_json())
    (root / "labels.jsonl").write_text("\n".join(lines) + "\n")
    cfg = FilamentCacheConfig(
        name="filaments", annotations=root / "magfilo", label_manifest=root / "labels.jsonl",
        train_cache=train, preprocess_config=pre, output_root=root / "processed",
        splits_dir=root / "splits", splits=config.splits.model_dump(),
        empty_frames="exclude")
    out = build_filament_cache(cfg, workers=1)

    rf, rt = CacheReader(out), CacheReader(train)
    np.testing.assert_array_equal(np.asarray(rf.images), np.asarray(rt.images))
    assert rf.metadata["normalization"] == rt.metadata["normalization"]
    assert rf.metadata["kind"] == "filament"
    s = rf.samples
    assert s["split"].tolist() == ["train", "excluded", "excluded"]
    assert s["exclusion_reason"].tolist() == ["", "no_annotations", "limb_fit_poor"]
    assert s["has_filament"].tolist() == [True, False, False]
    assert not s["has_coronal_hole"].any() and not s["has_active_region"].any()
    assert s["sample_id"].str.match(r"^\d{4}_\d\d_\d\d__\d\d_\d\d_\d\d_gong_L$").all()
    assert s["annotators_filament"].tolist() == [2, 0, 1]
    sid = s["sample_id"][0]
    assert list(rf.labels) == [sid] and len(rf.labels[sid]["filament"]) == 2  # union
    assert len(rf.votes[sid]["filament"]) == 2  # the empty instance is not a vote

    targets = {}
    for mode in ("mean", "majority", "union"):
        dc = DataConfig(cache=out, image_size=CACHE, features=["filament"],
                        annotator_votes=mode)
        item = ScssNetDataset(out, "train", dc)[0]
        targets[mode] = item["target"][0].numpy()
        assert item["loss_mask"][0].sum() > 0
    assert set(np.unique(targets["mean"])) == {0.0, 0.5, 1.0}
    limb = ScssNetDataset(out, "train", DataConfig(cache=out, image_size=CACHE,
                          features=["filament"], label_max_cmd_deg={"filament": 70}))[0]
    full = ScssNetDataset(out, "train", DataConfig(cache=out, image_size=CACHE,
                                                   features=["filament"]))[0]
    lm, fm = limb["loss_mask"][0].numpy(), full["loss_mask"][0].numpy()
    c = CACHE // 2
    assert lm[c, c] == 1 and fm[c, c + 24] == 1 and lm[c, c + 24] == 0  # 0.96 R, |CMD| > 70
    assert 0.02 < 1 - lm.sum() / fm.sum() < 0.12  # about 6% of the disk
    np.testing.assert_array_equal(targets["majority"], targets["mean"] >= 0.5)
    np.testing.assert_array_equal(targets["union"], targets["mean"] > 0)

    report = json.loads((out / "report.json").read_text())
    assert report["annotator_agreement"]["pairs"] == 1
    assert report["exclusion_reasons"] == {"no_annotations": 1, "limb_fit_poor": 1}
    assert json.loads((root / "splits/filaments.json").read_text())["train"] == [sid]
    with pytest.raises(FileExistsError):
        build_filament_cache(cfg, workers=1)


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_frames_where_everyone_drew_nothing_are_negatives_by_default(workspace):
    root, config = workspace
    train = build_cache(config)
    pre = root / "preprocess.yaml"
    pre.write_text(yaml.safe_dump(json.loads(config.model_dump_json())))
    row = pd.read_parquet(train / "samples.parquet").iloc[1]  # a training-split date
    t = row["time"].to_pydatetime()
    obs = observation(t, "empty")
    (root / "magfilo").mkdir()
    (root / "magfilo/0.json").write_text(obs.model_dump_json())
    (root / "labels.jsonl").write_text(LabelFrameRecord(
        label_dataset="MAGFiLO", label_feature="filament", label_instrument="GONG",
        label_file=obs.file_name, label_time=t, purpose="test", wavelength=193, source_id=11,
        status="stored", frame=row["frame_193"], sha256="0" * 64, date_obs=t,
        time_offset_seconds=1.5, recorded_at=t).model_dump_json() + "\n")
    cfg = FilamentCacheConfig(
        name="filaments", annotations=root / "magfilo", label_manifest=root / "labels.jsonl",
        train_cache=train, preprocess_config=pre, output_root=root / "processed",
        splits_dir=root / "splits", splits=config.splits.model_dump())
    out = build_filament_cache(cfg, workers=1)
    s = CacheReader(out).samples
    assert s["has_filament"].tolist() == [True] and s["negative_filament"].tolist() == [True]
    item = ScssNetDataset(out, "train", DataConfig(cache=out, image_size=CACHE,
                                                   features=["filament"]))[0]
    assert item["target"].sum() == 0 and item["loss_mask"].sum() > 0  # scored as "none"
