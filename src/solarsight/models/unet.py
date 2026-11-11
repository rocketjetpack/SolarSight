"""U-Net segmentation model."""

import segmentation_models_pytorch as smp


def build_model(in_channels=1, classes=1):
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=in_channels,
        classes=classes,
        activation=None,
    )
