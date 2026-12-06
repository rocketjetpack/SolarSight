"""U-Net segmentation model."""

from pathlib import Path

import segmentation_models_pytorch as smp
import torch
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


def input_memory_format(model: torch.nn.Module) -> torch.memory_format:
    """The memory layout of the model's first convolution weight (channels-last when the model
    was moved there with ``model.to(memory_format=torch.channels_last)``), so inputs can be
    passed in the same layout."""
    for parameter in model.parameters():
        if parameter.dim() == 4 and not parameter.is_contiguous():
            if parameter.is_contiguous(memory_format=torch.channels_last):
                return torch.channels_last
            break
    return torch.contiguous_format


MODEL_KEYS = ("in_channels", "classes", "encoder_name", "encoder_weights")


def load_model_config(path: str | Path = "configs/model_unet.yaml") -> dict:
    """configs/model_unet.yaml as a dict, checked: the architecture must be 'unet', the
    activation null (the losses expect raw logits) and every argument of ``build_model``
    present."""
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if config.get("architecture", "unet") != "unet":
        raise ValueError(f"{path}: unsupported architecture {config['architecture']!r}")
    if config.get("activation") is not None:
        raise ValueError(f"{path}: activation must be null: losses expect raw logits")
    missing = [key for key in MODEL_KEYS if key not in config]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    return config
