import pytest
import torch

from solarsight.models.unet import build_model, load_model_config

VALID = ("architecture: unet\nencoder_name: resnet18\nencoder_weights: null\n"
         "in_channels: 15\nclasses: 2\nactivation: null\n")


def test_model_config_builds_a_model_with_expected_io(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text(VALID)
    config = load_model_config(path)
    model = build_model(**{k: config[k] for k in ("in_channels", "classes", "encoder_name",
                                                  "encoder_weights")}).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 15, 64, 64))
    assert out.shape == (1, 2, 64, 64)


@pytest.mark.parametrize("bad", [
    VALID.replace("architecture: unet", "architecture: fpn"),
    VALID.replace("activation: null", "activation: sigmoid"),
    VALID.replace("classes: 2\n", ""),
])
def test_model_config_rejects_what_training_cannot_use(tmp_path, bad):
    path = tmp_path / "model.yaml"
    path.write_text(bad)
    with pytest.raises(ValueError):
        load_model_config(path)


def test_repository_model_config_is_valid():
    from pathlib import Path

    load_model_config(Path(__file__).resolve().parents[1] / "configs/model_unet.yaml")


def test_input_memory_format_follows_the_model_layout():
    from solarsight.models.unet import input_memory_format

    model = build_model(in_channels=5, classes=2, encoder_name="resnet18", encoder_weights=None)
    assert input_memory_format(model) == torch.contiguous_format
    model = model.to(memory_format=torch.channels_last).eval()
    assert input_memory_format(model) == torch.channels_last
    x = torch.randn(1, 5, 64, 64)
    with torch.no_grad():
        a = model(x)
        b = model(x.contiguous(memory_format=torch.channels_last))
    torch.testing.assert_close(a, b)
