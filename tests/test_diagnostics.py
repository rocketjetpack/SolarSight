import json

import numpy as np
import pandas as pd
import pytest
import torch

from solarsight.analysis.diagnostics import (
    arcsec_per_pixel,
    bootstrap_mean,
    boundary,
    load_run,
    object_summary,
    paired_bootstrap,
    plateau_noise,
    predict,
    score_image,
    summarize_feature,
    tau_pixels,
    week_of,
)
from solarsight.config import DataConfig, TrainConfig
from solarsight.data.dataset import build_dataset
from solarsight.preprocessing.cache import build_cache
from solarsight.training.metrics import summarize_counts
from solarsight.training.trainer import train

SIZE = 512


def disk(cx: float, cy: float, radius: float, size: int = SIZE) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    return np.hypot(xx - cx, yy - cy) <= radius


def test_units():
    assert arcsec_per_pixel(512) == pytest.approx(4.8)
    assert tau_pixels(2, 1024) == 4 and tau_pixels(2, 512) == 2


def test_shifted_outline_is_boundary_disagreement_only():
    label = disk(256, 256, 40).astype(np.float32)
    probability = disk(258, 256, 40).astype(np.float32)  # same feature, 2 px to the right
    valid = np.ones((SIZE, SIZE), bool)
    record, objects = score_image(probability, label, valid, 0.5, taus=(1, 3))

    assert record["iou"] < 0.95
    assert record["band_iou@3"] == pytest.approx(1.0)
    assert record["surface_dice@3"] == pytest.approx(1.0)
    assert record["surface_dice@1"] < 1.0
    assert record["boundary_iou@3"] > record["iou"] - 1  # defined, in [0, 1]
    for kind in ("object", "other"):
        assert record[f"fp_{kind}@3"] == 0 and record[f"fn_{kind}@3"] == 0
    assert record["fp_boundary@3"] == record["fp"] and record["fn_boundary@3"] == record["fn"]
    assert record["missed_objects"] == 0 and record["extra_objects"] == 0
    assert {o["kind"] for o in objects} == {"label", "pred"} and all(o["matched"] for o in objects)


def test_extra_and_missed_objects_are_counted_as_whole_objects():
    label = disk(150, 256, 30) | disk(400, 256, 15)  # second feature will be missed
    probability = (disk(150, 256, 30) | disk(256, 420, 20)).astype(np.float32)  # one extra
    valid = np.ones((SIZE, SIZE), bool)
    record, objects = score_image(probability, label.astype(np.float32), valid, 0.5, taus=(2,))

    assert record["missed_objects"] == 1 and record["extra_objects"] == 1
    assert record["fp_object@2"] == disk(256, 420, 20).sum() == record["fp"]
    assert record["fn_object@2"] == disk(400, 256, 15).sum() == record["fn"]
    objects = pd.DataFrame(objects)
    summary = object_summary(objects, "coronal_hole")["all"]
    assert summary["recall"] == pytest.approx(0.5) and summary["precision"] == pytest.approx(0.5)
    extra = objects[(objects["kind"] == "pred") & ~objects["matched"]].iloc[0]
    assert extra["area_px"] == disk(256, 420, 20).sum()
    assert extra["distance_to_other_px"] > 100


def test_plain_iou_matches_training_metrics():
    rng = np.random.default_rng(1)
    label = disk(256, 256, 60)
    probability = rng.random((SIZE, SIZE)).astype(np.float32) * 0.6 + label * 0.3
    valid = disk(255.5, 255.5, 200)
    record, _ = score_image(probability, label.astype(np.float32), valid, 0.5, taus=(1,))
    expected = summarize_counts(np.array([[record["tp"], record["fp"], record["fn"]]]))
    assert record["iou"] == pytest.approx(expected["iou"])


def test_scoring_mask_edges_are_not_feature_boundaries():
    valid = disk(255.5, 255.5, 200)
    label = np.zeros((SIZE, SIZE), bool)
    label[200:300, 400:] = True  # a feature cut off by the limb
    edge = boundary(label & valid, valid)
    assert edge.any()
    assert not (edge & ~disk(255.5, 255.5, 198.5)).any()  # nothing on the limb itself
    record, _ = score_image(label.astype(np.float32), label.astype(np.float32), valid, 0.5,
                            taus=(1,))
    assert record["surface_dice@1"] == pytest.approx(1.0)
    assert record["hd95_px"] == pytest.approx(0.0)


def test_empty_image_contributes_nothing():
    zeros = np.zeros((SIZE, SIZE), np.float32)
    record, objects = score_image(zeros, zeros, np.ones((SIZE, SIZE), bool), 0.5, taus=(1,))
    assert np.isnan(record["iou"]) and np.isnan(record["surface_dice@1"]) and objects == []


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    values = np.random.default_rng(0).normal(0.6, 0.1, 100)
    mean, lo, hi = bootstrap_mean(values)
    assert bootstrap_mean(values) == (mean, lo, hi)
    assert lo < mean < hi and mean == pytest.approx(values.mean())
    days = pd.date_range("2013-01-01", periods=100).strftime("%Y_%m_%d__00_00_00_00")
    a = pd.Series(values, index=days)
    same = paired_bootstrap(a, a)
    assert same["mean_diff"] == 0 and same["n"] == 100
    shifted = paired_bootstrap(a + 0.01, a)
    assert shifted["lo"] == pytest.approx(0.01) and shifted["fraction_a_better"] == 1.0


def test_week_clusters_widen_the_interval_for_correlated_days():
    # 15 weeks; within a week every day has the same value (perfectly correlated).
    rng = np.random.default_rng(0)
    weekly = rng.normal(0.6, 0.1, 15)
    values = np.repeat(weekly, 7)
    days = pd.date_range("2013-01-07", periods=105).strftime("%Y_%m_%d__00_00_00_00")
    groups = np.array([week_of(d) for d in days])
    assert len(set(groups)) == 15
    _, ilo, ihi = bootstrap_mean(values)
    _, clo, chi = bootstrap_mean(values, groups)
    assert (chi - clo) > 2 * (ihi - ilo)


def test_plateau_noise(tmp_path):
    scores = [0.5, 0.6, 0.7, 0.72, 0.69, 0.71, 0.70]
    smoothed = pd.Series(scores).rolling(5, min_periods=1).mean()
    pd.DataFrame({"epoch": range(1, 8), "val_mean_iou": scores,
                  "val_mean_iou_smoothed": smoothed, "val_iou_coronal_hole": scores}).to_csv(
        tmp_path / "history.csv", index=False)
    noise = plateau_noise(tmp_path / "history.csv", ["coronal_hole"], window=3)
    assert noise["best_epoch"] == 4
    assert noise["selection_optimism"] == pytest.approx(0.72 - smoothed[3])
    assert noise["val_mean_iou_std_last"] == pytest.approx(np.std([0.69, 0.71, 0.70], ddof=1))


def test_load_run_and_predict_reproduce_metrics_json(workspace, tmp_path):
    _, preprocess = workspace
    cache = build_cache(preprocess)
    samples = pd.read_parquet(cache / "samples.parquet")
    samples["split"] = ["train", "validation", "test"]
    samples.to_parquet(cache / "samples.parquet", index=False)
    data = DataConfig(cache=cache, image_size=64)
    train_config = TrainConfig(max_epochs=2, batch_size=1, num_workers=0, warmup_epochs=1,
                               image_samples=1, runs_dir=tmp_path / "runs",
                               ablation_subsets={"all": [171, 193]})
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": 2, "architecture": "unet", "activation": None}
    train("diag", data, model, train_config)

    device = "cuda" if torch.cuda.is_available() else "cpu"  # as the trainer chose
    run = load_run(tmp_path / "runs/diag", device=device)
    assert run.data_config.image_size == 64 and run.metrics is not None
    test_set = build_dataset(run.data_config, "test")
    features = list(run.data_config.features)
    records = {f: [] for f in features}
    objects = {f: [] for f in features}
    for item in predict(run.model, test_set, device, batch_size=1, num_workers=0):
        for f, feature in enumerate(features):
            if item["loss_mask"][f].any():
                record, objs = score_image(item["probabilities"][f], item["target"][f],
                                           item["loss_mask"][f], run.thresholds[feature])
                records[feature].append(record)
                objects[feature] += objs
    reported = json.loads((tmp_path / "runs/diag/metrics.json").read_text())
    for feature in features:
        if not records[feature]:
            continue
        summary = summarize_feature(pd.DataFrame(records[feature]),
                                    pd.DataFrame(objects[feature], columns=["kind", "matched",
                                                                            "area_arcsec2"]),
                                    feature)
        expected = reported["test"]["chosen"]["disk"][feature]["iou"]
        if np.isfinite(expected):
            assert summary["iou"] == pytest.approx(expected, abs=1e-6)
