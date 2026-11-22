"""ScssNetDataset over a tiny hand-built cache."""

import json

import pytest
import torch
from tiny_cache import SIZE, WAVELENGTHS

from solarsight.config import AugmentationConfig, DataConfig
from solarsight.data.dataset import ScssNetDataset


def config(**overrides) -> DataConfig:
    base = dict(cache="unused", image_size=SIZE, channel_dropout=0.0)
    base.update(overrides)
    return DataConfig(**base)


N_INPUT = 2 * len(WAVELENGTHS) + 1  # EUV + mu + availability planes


def test_shapes_and_partial_label_masking(cache):
    ds = ScssNetDataset(cache, "train", config())
    item = ds[0]
    assert item["image"].shape == (N_INPUT, SIZE, SIZE)
    assert item["target"].shape == item["loss_mask"].shape == (2, SIZE, SIZE)
    # Sample 0 is labelled for coronal holes only.
    assert item["loss_mask"][0].sum() > 0 and item["loss_mask"][1].sum() == 0
    assert item["target"][0].sum() > 0
    # Normalised: the disk median (byte 60) maps to (0 - mean) / std = 0.
    euv = item["image"][: len(WAVELENGTHS)]
    assert torch.isclose(euv[3, SIZE // 2, 5 + SIZE // 4], torch.tensor(0.0), atol=1e-5)
    assert item["sample_id"] == "s0"


def test_loss_region_and_off_limb_fill(cache):
    item = ScssNetDataset(cache, "train", config(fill_value=0.0))[0]
    mu = item["image"][len(WAVELENGTHS)]
    assert item["loss_mask"][0, 0, 0] == 0  # corner is off-disk
    assert torch.all(item["image"][: len(WAVELENGTHS), 0, 0] == 0.0)
    assert mu[0, 0] == 0.0  # mu is 0 off-disk
    assert mu.max() > 0.99


def test_missing_channel_is_filled_and_reported(cache):
    item = ScssNetDataset(cache, "train", config(fill_value=0.0))[2]
    assert not item["available"][0] and item["available"][1:].all()
    assert torch.all(item["image"][0] == 0.0)
    planes = item["image"][len(WAVELENGTHS) + 1 :]
    assert torch.all(planes[0] == 0) and torch.all(planes[1:] == 1)


def test_availability_planes_can_be_disabled(cache):
    item = ScssNetDataset(cache, "train", config(availability_planes=False))[0]
    assert item["image"].shape[0] == len(WAVELENGTHS) + 1


def test_overlap_of_two_labels_is_ignored(cache):
    item = ScssNetDataset(cache, "train", config())[2]
    both = (item["target"][0] > 0) & (item["target"][1] > 0)
    assert both.any()
    assert torch.all(item["loss_mask"][:, both] == 0)


def test_channel_dropout_keeps_at_least_one_channel(cache):
    ds = ScssNetDataset(cache, "train", config(channel_dropout=0.95), train=True)
    torch.manual_seed(0)
    for _ in range(20):
        item = ds[1]
        assert 1 <= int(item["available"].sum()) <= len(WAVELENGTHS)
        planes = item["image"][len(WAVELENGTHS) + 1 :, 0, 0]
        assert torch.equal(planes.bool(), item["available"])


def test_augmentation_moves_image_and_labels_together(cache):
    aug = AugmentationConfig(
        flip_horizontal=1.0, flip_vertical=1.0, rotation_degrees=10, channel_offset=0.0
    )
    ds = ScssNetDataset(cache, "train", config(augmentation=aug), train=True)
    torch.manual_seed(1)
    item = ds[0]
    target = item["target"][0] > 0
    plain = ScssNetDataset(cache, "train", config())[0]["target"][0] > 0
    assert not torch.equal(target, plain)  # the label moved...
    image = item["image"][3]
    assert image[target].mean() > image[~target & (item["loss_mask"][0] > 0)].mean() + 1.0


def test_unknown_split_raises(cache):
    with pytest.raises(ValueError, match="No samples"):
        ScssNetDataset(cache, "test", config())


def test_old_cache_format_is_rejected(cache):
    meta = json.loads((cache / "preprocess_config.json").read_text())
    meta["cache_format_version"] = 1
    (cache / "preprocess_config.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="format"):
        ScssNetDataset(cache, "train", config())


def test_build_dataset_uses_config_cache(cache):
    from solarsight.data.dataset import build_dataset

    ds = build_dataset(config(cache=str(cache)), "train")
    assert len(ds) == 3
