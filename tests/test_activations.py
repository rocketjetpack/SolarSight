import numpy as np
import pytest
import torch

from solarsight.models.unet import build_model
from solarsight.visualization.activations import (
    capture,
    effective_receptive_field,
    first_layer_filters,
    input_attribution,
    logits_with_coarse_skips,
    parameter_counts,
    receptive_fields,
    stage_stats,
    top_channels,
)

SIZE = 64


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    net = build_model(in_channels=5, classes=2, encoder_name="resnet18", encoder_weights=None)
    # One training-mode pass so BatchNorm running stats are not the defaults.
    net.train()
    with torch.no_grad():
        net(torch.randn(4, 5, SIZE, SIZE))
    return net.eval()


@pytest.fixture(scope="module")
def image():
    torch.manual_seed(1)
    return torch.randn(5, SIZE, SIZE)


def test_capture_shapes_and_logits_match_forward(model, image):
    trace = capture(model, image)
    assert [tuple(f.shape[1:]) for f in trace.encoder] == [
        (5, 64, 64), (64, 32, 32), (64, 16, 16), (128, 8, 8), (256, 4, 4), (512, 2, 2)]
    assert [tuple(d.shape[1:]) for d in trace.decoder] == [
        (256, 4, 4), (128, 8, 8), (64, 16, 16), (32, 32, 32), (16, 64, 64)]
    with torch.no_grad():
        expected = model(image[None])
    torch.testing.assert_close(trace.logits, expected)


def test_coarse_skips_change_the_output(model, image):
    trace = capture(model, image)
    coarse = logits_with_coarse_skips(model, trace)
    assert coarse.shape == trace.logits.shape
    assert not torch.allclose(coarse, trace.logits)


def test_top_channels_and_stats(model, image):
    act = capture(model, image).encoder[1][0]
    picks = top_channels(act, k=8)
    assert len(picks) == 8 and len(set(picks)) == 8
    stats = stage_stats(act)
    assert stats["channels"] == 64 and 0 <= stats["zero_fraction"] <= 1


def test_receptive_fields_grow_and_strides_double(model):
    fields = receptive_fields(model.encoder)
    assert [f["stage"] for f in fields] == ["stem", "layer1", "layer2", "layer3", "layer4"]
    assert fields[0] == {"stage": "stem", "receptive_field_px": 7, "stride_px": 2}
    assert [f["stride_px"] for f in fields] == [2, 4, 8, 16, 32]
    rf = [f["receptive_field_px"] for f in fields]
    assert rf == sorted(rf) and rf[-1] > SIZE


def test_attribution_and_effective_receptive_field(model, image):
    region = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    region[20:30, 20:30] = True
    attribution = input_attribution(model, image, feature=0, region=region)
    assert attribution.shape == (5, SIZE, SIZE) and np.isfinite(attribution).all()
    erf = effective_receptive_field(model, image, feature=0, point=(32, 32))
    assert erf.shape == (SIZE, SIZE) and erf.max() > 0
    # Pixels next to the chosen output pixel matter more than the far corner.
    assert erf[28:37, 28:37].mean() > erf[:6, :6].mean()


def test_filters_and_parameter_counts(model):
    assert first_layer_filters(model).shape == (64, 5, 7, 7)
    counts = parameter_counts(model)
    assert sum(counts.values()) == sum(p.numel() for p in model.parameters())
