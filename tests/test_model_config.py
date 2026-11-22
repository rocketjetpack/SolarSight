import torch

from solarsight.models.unet import build_model_from_config


def test_model_from_config_has_expected_io(tmp_path):
    config = tmp_path / "model.yaml"
    config.write_text(
        "architecture: unet\nencoder_name: resnet18\nencoder_weights: null\n"
        "in_channels: 15\nclasses: 2\nactivation: null\n"
    )
    model = build_model_from_config(config).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 15, 64, 64))
    assert out.shape == (1, 2, 64, 64)
