import shutil

import pytest
import yaml

from solarsight.visualization.network import (
    describe_unet,
    model_config_from,
    network_graph,
    render_network,
)

CONFIG = {
    "architecture": "unet",
    "encoder_name": "resnet18",
    "encoder_weights": "imagenet",  # ignored: diagrams never load weights
    "in_channels": 15,
    "classes": 2,
    "activation": None,
}


def test_summary_traces_the_u():
    summary = describe_unet(CONFIG, image_size=64)
    assert (summary.input.channels, summary.input.size) == (15, 64)
    assert [(s.channels, s.size) for s in summary.encoder] == [
        (64, 32), (64, 16), (128, 8), (256, 4), (512, 2)
    ]
    assert [s.name for s in summary.encoder] == ["stem", "layer1", "layer2", "layer3", "layer4"]
    assert "2 × BasicBlock" in summary.encoder[1].detail
    assert [s.size for s in summary.decoder] == [4, 8, 16, 32, 64]
    # Every decoder block but the last (full resolution) concatenates an encoder skip.
    assert summary.skips == {0: 256, 1: 128, 2: 64, 3: 64}
    assert (summary.output.channels, summary.output.size) == (2, 64)
    assert "coronal_hole, active_region" in summary.output.detail
    assert "ImageNet init" in summary.encoder_note


def test_summary_names_restricted_wavelengths_and_run_features():
    data = {"features": ["coronal_hole"], "use_wavelengths": [193, 211]}
    summary = describe_unet({**CONFIG, "classes": 1}, image_size=64, data=data, name="pair")
    assert "7 EUV · μ · 7 availability" in summary.input.detail
    assert "193, 211 Å" in summary.input.detail
    assert summary.output.detail.endswith("coronal_hole")
    assert "pair" in summary.title


def test_diagram_pins_skips_across_matching_rows():
    source = network_graph(CONFIG, image_size=64).source
    assert "layout=neato" in source  # a saved .dot keeps the pinned layout
    for i in range(4):
        assert f"enc{i} -> dec{3 - i}" in source  # stem->block4 ... layer3->block1
    assert "enc0 -> dec4" not in source
    assert "dashed" in source


def test_config_from_run_directory_returns_model_and_data(tmp_path):
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"model": {**CONFIG, "classes": 1}, "data": {"image_size": 256}})
    )
    model_config, data = model_config_from(tmp_path)
    assert model_config["classes"] == 1
    assert data == {"image_size": 256}


def test_config_from_plain_model_config_has_no_data(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(CONFIG))
    assert model_config_from(path) == (CONFIG, None)


def test_rejects_other_architectures():
    with pytest.raises(ValueError, match="Unsupported architecture"):
        network_graph({**CONFIG, "architecture": "fpn"}, image_size=64)


def test_dot_output_needs_no_graphviz_binary(tmp_path):
    out = render_network(network_graph(CONFIG, image_size=64), tmp_path / "net.dot")
    assert out.read_text().startswith("digraph")


@pytest.mark.skipif(shutil.which("neato") is None, reason="Graphviz not installed")
def test_renders_svg(tmp_path):
    out = render_network(network_graph(CONFIG, image_size=64), tmp_path / "net.svg")
    assert out == tmp_path / "net.svg"
    assert "<svg" in out.read_text()
