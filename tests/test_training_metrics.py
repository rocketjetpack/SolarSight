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
    metrics = SegmentationMetrics(["filament"], [0.5])
    metrics.update(probabilities, target, torch.ones_like(target), ["s0"])
    assert metrics.summary(0.5)["filament"]["iou"] == pytest.approx(1.0)


def test_relaxed_metrics_forgive_a_one_pixel_shift():
    target = torch.zeros(1, 1, SIZE, SIZE)
    target[0, 0, 20:22, 10:50] = 1  # a thin filament, 2 px wide
    probabilities = torch.zeros_like(target)
    probabilities[0, 0, 21:23, 10:50] = 0.9  # shifted down by one pixel
    probabilities[0, 0, 40:42, 10:20] = 0.9  # and a false detection far away
    metrics = SegmentationMetrics(["filament"], [0.5, 0.95], relaxed_tolerance_px=1)
    metrics.update(probabilities, target, torch.ones_like(target), ["s0"])
    assert metrics.summary(0.95)["filament"]["relaxed_recall"] == 0.0  # nothing predicted
    s = metrics.summary(0.5)["filament"]
    assert s["iou"] == pytest.approx(40 / (80 + 80 + 20 - 40))  # raw IoU punishes the shift
    assert s["relaxed_recall"] == pytest.approx(1.0)
    assert s["relaxed_precision"] == pytest.approx(80 / 100)
    assert s["relaxed_f1"] == pytest.approx(2 * 0.8 / 1.8)
    assert metrics.best_thresholds(key="relaxed_f1") == {"filament": 0.5}
    plain = SegmentationMetrics(["filament"], [0.5])
    plain.update(probabilities, target, torch.ones_like(target), ["s0"])
    assert "relaxed_f1" not in plain.summary(0.5)["filament"]


def test_relaxed_selection_needs_a_tolerance():
    from solarsight.config import TrainConfig

    with pytest.raises(ValueError):
        TrainConfig(selection_metric="relaxed_f1")
    assert TrainConfig(selection_metric="relaxed_f1", relaxed_tolerance_px=1)
