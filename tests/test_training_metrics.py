import math

import numpy as np
import pytest
import torch

from solarsight.config import DataConfig
from solarsight.training.metrics import SegmentationMetrics, summarize_counts

SIZE = 64


def test_summarize_counts_by_hand():
    # image 1: tp 30 fp 10 fn 20 -> IoU 0.5, Dice 2*30/(60+30)=0.667; image 2: perfect
    s = summarize_counts(np.array([[30, 10, 20], [50, 0, 0]]))
    assert s["images"] == 2
    assert s["iou"] == pytest.approx((0.5 + 1.0) / 2)
    assert s["dice"] == pytest.approx((60 / 90 + 1.0) / 2)
    assert s["iou_pooled"] == pytest.approx(80 / 110)
    assert s["precision"] == pytest.approx(80 / 90)
    assert s["recall"] == pytest.approx(80 / 100)
    assert s["area_ratio"] == pytest.approx(np.median([40 / 50, 1.0]))


def test_empty_label_and_prediction_is_skipped_not_scored():
    s = summarize_counts(np.array([[0, 0, 0], [10, 0, 10]]))
    assert s["images"] == 1 and s["iou"] == pytest.approx(0.5)
    assert math.isnan(summarize_counts(np.zeros((0, 3)))["iou"])


def test_metrics_respect_loss_mask_and_regions():
    target = torch.zeros(1, 2, SIZE, SIZE)
    target[0, 0, 20:40, 20:40] = 1
    probabilities = torch.zeros(1, 2, SIZE, SIZE)
    probabilities[0, 0, 20:40, 20:30] = 0.9  # half of the feature found
    mask = torch.ones(1, 2, SIZE, SIZE)
    mask[0, 1] = 0  # feature 2 unlabelled in this sample
    metrics = SegmentationMetrics(["coronal_hole", "active_region"], [0.5])
    metrics.update(probabilities, target, mask, ["s0"], [2013])
    summary = metrics.summary(0.5)
    assert summary["coronal_hole"]["iou"] == pytest.approx(0.5)
    assert summary["coronal_hole"]["recall"] == pytest.approx(0.5)
    assert summary["active_region"]["images"] == 0  # unlabelled: not scored
    assert metrics.years() == [2013]
    assert metrics.summary(0.5, region="central")["coronal_hole"]["images"] == 1
    with pytest.raises(ValueError):
        metrics.summary(0.3)


def test_best_threshold_maximises_iou():
    target = torch.zeros(1, 1, SIZE, SIZE)
    target[0, 0, 10:30, 10:30] = 1
    probabilities = torch.full((1, 1, SIZE, SIZE), 0.2)
    probabilities[0, 0, 10:30, 10:30] = 0.6
    metrics = SegmentationMetrics(["coronal_hole"], [0.1, 0.5, 0.9])
    metrics.update(probabilities, target, torch.ones_like(target), ["s0"])
    assert metrics.best_thresholds() == {"coronal_hole": 0.5}


def test_subset_scores_only_the_given_samples():
    target = torch.zeros(2, 1, SIZE, SIZE)
    target[:, 0, 10:30, 10:30] = 1
    probabilities = torch.zeros(2, 1, SIZE, SIZE)
    probabilities[0, 0, 10:30, 10:30] = 0.9  # s0 perfect, s1 misses everything
    metrics = SegmentationMetrics(["coronal_hole"], [0.5])
    metrics.update(probabilities, target, torch.ones_like(target), ["s0", "s1"], [2013, 2014])
    assert metrics.summary(0.5)["coronal_hole"]["iou"] == pytest.approx(0.5)
    only = metrics.subset(["s0"])
    assert only.summary(0.5)["coronal_hole"]["iou"] == pytest.approx(1.0)
    assert only.years() == [2013] and len(metrics.rows) == 4  # the original is unchanged


def test_keep_only_marks_channels_missing():
    from solarsight.analysis.evaluate import keep_only

    wavelengths = [171, 193]
    config = DataConfig(cache="x", fill_value=0.0)
    image = torch.ones(2, 5, 8, 8)  # 2 EUV + mu + 2 availability planes
    kept = keep_only(image, [193], wavelengths, config)
    assert torch.all(kept[:, 0] == 0) and torch.all(kept[:, 3] == 0)  # 171 data + plane
    assert torch.all(kept[:, 1] == 1) and torch.all(kept[:, 4] == 1)  # 193 untouched
    assert torch.all(kept[:, 2] == 1)  # mu untouched
    assert torch.all(image == 1)  # input not modified


def test_soft_targets_count_where_at_least_half_the_annotators_agree():
    target = torch.zeros(1, 1, SIZE, SIZE)
    target[0, 0, 10:20, 10:20] = 0.5  # one of two annotators
    target[0, 0, 30:40, 30:40] = 1 / 3  # one of three: not labelled
    probabilities = torch.zeros_like(target)
    probabilities[0, 0, 10:20, 10:20] = 0.9
    metrics = SegmentationMetrics(["thin_feature"], [0.5])
    metrics.update(probabilities, target, torch.ones_like(target), ["s0"])
    assert metrics.summary(0.5)["thin_feature"]["iou"] == pytest.approx(1.0)


def test_relaxed_metrics_forgive_a_one_pixel_shift():
    target = torch.zeros(1, 1, SIZE, SIZE)
    target[0, 0, 20:22, 10:50] = 1  # a thin feature, 2 px wide
    probabilities = torch.zeros_like(target)
    probabilities[0, 0, 21:23, 10:50] = 0.9  # shifted down by one pixel
    probabilities[0, 0, 40:42, 10:20] = 0.9  # and a false detection far away
    metrics = SegmentationMetrics(["thin_feature"], [0.5, 0.95], relaxed_tolerance_px=1)
    metrics.update(probabilities, target, torch.ones_like(target), ["s0"])
    assert metrics.summary(0.95)["thin_feature"]["relaxed_recall"] == 0.0  # nothing predicted
    s = metrics.summary(0.5)["thin_feature"]
    assert s["iou"] == pytest.approx(40 / (80 + 80 + 20 - 40))  # raw IoU punishes the shift
    assert s["relaxed_recall"] == pytest.approx(1.0)
    assert s["relaxed_precision"] == pytest.approx(80 / 100)
    assert s["relaxed_f1"] == pytest.approx(2 * 0.8 / 1.8)
    assert metrics.best_thresholds(key="relaxed_f1") == {"thin_feature": 0.5}
    plain = SegmentationMetrics(["thin_feature"], [0.5])
    plain.update(probabilities, target, torch.ones_like(target), ["s0"])
    assert "relaxed_f1" not in plain.summary(0.5)["thin_feature"]


def test_relaxed_selection_needs_a_tolerance():
    from solarsight.config import TrainConfig

    with pytest.raises(ValueError):
        TrainConfig(selection_metric="relaxed_f1")
    assert TrainConfig(selection_metric="relaxed_f1", relaxed_tolerance_px=1)


def test_each_feature_can_be_selected_on_its_own_metric():
    from solarsight.analysis.evaluate import balanced_metric
    from solarsight.config import TrainConfig

    with pytest.raises(ValueError):
        TrainConfig(selection_metric={"thin_feature": "relaxed_f1"})
    config = TrainConfig(selection_metric={"thin_feature": "relaxed_f1"}, relaxed_tolerance_px=1)
    assert config.selection_keys(["coronal_hole", "thin_feature"]) == {
        "coronal_hole": "iou", "thin_feature": "relaxed_f1"}
    assert config.selection_name == "score" and TrainConfig().selection_name == "iou"

    # Both features: label rows 20-21; row 21 at 0.8, row 22 at 0.6. At 0.5 the prediction is
    # shifted by a pixel (IoU 1/3, tolerant F1 1); at 0.7 it is row 21 alone (IoU 1/2, F1 1).
    target = torch.zeros(1, 2, SIZE, SIZE)
    target[0, :, 20:22, 10:50] = 1
    probabilities = torch.zeros_like(target)
    probabilities[0, :, 21, 10:50] = 0.8
    probabilities[0, :, 22, 10:50] = 0.6
    metrics = SegmentationMetrics(["coronal_hole", "thin_feature"], [0.5, 0.7],
                                  relaxed_tolerance_px=1)
    metrics.update(probabilities, target, torch.ones_like(target), ["s0"])
    keys = config.selection_keys(metrics.features)
    s = metrics.summary(0.5)
    assert s["coronal_hole"]["iou"] == pytest.approx(1 / 3)
    assert s["thin_feature"]["relaxed_f1"] == pytest.approx(1.0)
    assert balanced_metric(metrics, {"only": ["s0"]}, 0.5, key=keys) == pytest.approx(2 / 3)
    # IoU prefers 0.7; tolerant F1 ties, and the first (lowest) threshold wins the tie.
    assert metrics.best_thresholds(key=keys) == {"coronal_hole": 0.7, "thin_feature": 0.5}


@pytest.mark.parametrize("tolerance", [None, 1])
def test_a_threshold_subset_gives_the_same_values(tolerance):
    generator = torch.Generator().manual_seed(0)
    probabilities = torch.rand(3, 2, SIZE, SIZE, generator=generator)
    target = (torch.rand(3, 2, SIZE, SIZE, generator=generator) > 0.7).float()
    mask = (torch.rand(3, 2, SIZE, SIZE, generator=generator) > 0.1).float()
    full = SegmentationMetrics(["a", "b"], [0.1, 0.3, 0.5, 0.7, 0.9], tolerance)
    only = SegmentationMetrics(["a", "b"], [0.5], tolerance)
    for metrics in (full, only):
        metrics.update(probabilities, target, mask, ["s0", "s1", "s2"], [2015, 2015, 2016])
    for region in ("disk", "central"):
        assert full.summary(0.5, region=region) == only.summary(0.5, region=region)


def test_tolerant_counts_and_f1_by_hand():
    from solarsight.training.metrics import tolerant_counts, tolerant_f1

    label = np.zeros((9, 9), bool)
    label[4, 2:7] = True  # 5 px line
    pred = np.zeros((9, 9), bool)
    pred[5, 2:5] = True  # 3 px, one row below: all within 1 px of the label
    pred[0, 0] = True  # 1 px far away
    c = tolerant_counts(pred, label, 1)
    assert c.tolist() == [3, 4, 4, 5]  # pred near label, pred, label near pred, label
    s = tolerant_f1(c)
    assert s["precision"] == 0.75 and s["recall"] == 0.8
    assert s["f1"] == pytest.approx(2 * 0.75 * 0.8 / 1.55)
    # restricted to a region, the far pixel no longer counts
    region = np.ones((9, 9), bool)
    region[0, 0] = False
    assert tolerant_counts(pred, label, 1, region).tolist() == [3, 3, 4, 5]
    # an empty side: precision or recall NaN, F1 0
    empty = tolerant_f1(tolerant_counts(np.zeros_like(label), label, 1))
    assert math.isnan(empty["precision"]) and empty["recall"] == 0 and empty["f1"] == 0


def test_balanced_score_and_thresholds_weight_each_source_equally():
    from solarsight.analysis.evaluate import balanced_metric, mean_metric

    # Source a (1 image): IoU 0.25 at t=0.1 (a faint false region), 1.0 at t=0.5.
    # Source b (3 images): IoU 0.5 at t=0.1, nothing predicted at t=0.5 (IoU 0).
    target = torch.zeros(4, 1, SIZE, SIZE)
    target[:, 0, 10:30, 10:30] = 1  # 400 px
    probabilities = torch.zeros(4, 1, SIZE, SIZE)
    probabilities[0, 0, 10:30, 10:30] = 0.6
    probabilities[0, 0, 40:60, 0:60] = 0.2  # 1200 px
    probabilities[1:, 0, 10:30, 10:30] = 0.3
    probabilities[1:, 0, 40:60, 0:20] = 0.3  # 400 px
    metrics = SegmentationMetrics(["coronal_hole"], [0.1, 0.5])
    ids = ["a0", "b0", "b1", "b2"]
    metrics.update(probabilities, target, torch.ones_like(target), ids)
    sources = {"a": ["a0"], "b": ["b0", "b1", "b2"]}

    # Pooled over images, b's three images dominate: (0.25 + 3 x 0.5) / 4 beats 1 / 4.
    assert metrics.best_thresholds() == {"coronal_hole": 0.1}
    assert mean_metric(metrics.summary(0.5)) == pytest.approx(0.25)
    # Each source counting once: (0.25 + 0.5) / 2 = 0.375 at 0.1 < (1 + 0) / 2 at 0.5.
    assert metrics.best_thresholds(groups=sources) == {"coronal_hole": 0.5}
    assert balanced_metric(metrics, sources, 0.5) == pytest.approx(0.5)
    assert balanced_metric(metrics, sources, {"coronal_hole": 0.1}) == pytest.approx(0.375)
    # One source: the ordinary mean over features.
    assert balanced_metric(metrics, {"all": ids}, 0.5) == pytest.approx(0.25)
    assert metrics.best_thresholds(groups={"all": ids}) == {"coronal_hole": 0.1}
