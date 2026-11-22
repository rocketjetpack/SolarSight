"""U-Net segmentation model."""

from pathlib import Path

import segmentation_models_pytorch as smp
import yaml


def build_model(
    in_channels: int = 15,
    classes: int = 2,
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
):
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,
    )


def build_model_from_config(path: str | Path = "configs/model_unet.yaml", **overrides):
    """Model from configs/model_unet.yaml (architecture must be 'unet')."""
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config.update(overrides)
    if config.get("architecture", "unet") != "unet":
        raise ValueError(f"Unsupported architecture {config['architecture']!r}")
    if config.get("activation") is not None:
        raise ValueError("activation must be null: losses expect raw logits")
    return build_model(
        in_channels=config["in_channels"],
        classes=config["classes"],
        encoder_name=config["encoder_name"],
        encoder_weights=config["encoder_weights"],
    )
