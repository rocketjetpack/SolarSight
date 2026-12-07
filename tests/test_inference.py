"""The public API (solarsight.detect / fetch / load_model): same inputs as training, model
files that round-trip, and hole measurements with known answers."""

import json
import subprocess
import sys
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
import torch
from cache_workspace import CACHE, TABLE, TIMES

from solarsight.config import DataConfig
from solarsight.data.dataset import ScssNetDataset
from solarsight.inference import (
    MODELS,
    Detection,
    Model,
    Observation,
    _build_cache,
    _portable_preprocess,
    fetch,
    load_model,
    nearest_stored,
)
from solarsight.models.unet import build_model
from solarsight.preprocessing.cache import build_cache
from solarsight.preprocessing.geometry import canonical_center, canonical_radius

FEATURES = ["coronal_hole", "coronal_hole_nssc"]


def test_import_is_lazy():
    """`import solarsight` doesn't load torch; the API names load on first use."""
    code = ("import sys, solarsight; assert 'torch' not in sys.modules; "
            "assert solarsight.track.__module__ == 'solarsight.tracking'; "
            "assert 'torch' not in sys.modules; "  # tracking needs torch only to detect
            "assert solarsight.detect.__module__ == 'solarsight.inference'; "
            "assert {'detect', 'track', 'Tracks'} <= set(dir(solarsight))")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_nearest_stored(workspace):
    root, config = workspace
    store = config.paths.frame_store
    found = nearest_stored(store, 193, TIMES[0] + timedelta(minutes=10))
    assert found is not None
    path, t = found
    assert path.startswith("aia/193/2013/01/") and path.endswith(".jp2")
    assert abs(t - pd.Timestamp(TIMES[0])) < pd.Timedelta(seconds=1)
    assert nearest_stored(store, 193, TIMES[0] + timedelta(minutes=10),
                          timedelta(minutes=5)) is None
    assert nearest_stored(store, 94, TIMES[0]) is None


def test_fetch_offline(workspace):
    root, config = workspace
    obs = fetch(TIMES[1], store=config.paths.frame_store, offline=True,
                wavelengths=(94, 171, 193))
    assert sorted(obs.frames) == [171, 193] and list(obs.missing) == [94]
    assert "2/3 channels" in repr(obs)
    with pytest.raises(LookupError):
        fetch(TIMES[1] + timedelta(days=3), store=config.paths.frame_store, offline=True)


def tiny_model(train_cache) -> Model:
    meta = _portable_preprocess(json.loads((train_cache / "preprocess_config.json").read_text()))
    cfg = DataConfig(cache=train_cache, image_size=CACHE, features=FEATURES)
    torch.manual_seed(0)
    mc = {"in_channels": 2 + 1 + 2, "classes": 2, "encoder_name": "resnet18"}
    network = build_model(**mc, encoder_weights=None)
    return Model(network, name="tiny", features=FEATURES, thresholds={f: 0.5 for f in FEATURES},
                 data_config=cfg, preprocess=meta, model_config=mc, device="cpu",
                 channels_last=False)


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_predict_matches_training_inputs(workspace, tmp_path):
    """Frames fetched one time at a time reach the network exactly as the training cache's
    samples do, through a saved and reloaded model file."""
    root, config = workspace
    train = build_cache(config)
    model = tiny_model(train)
    path = tmp_path / "tiny.pt"
    model.save(path)
    loaded = load_model(path, device="cpu")
    assert loaded.features == FEATURES and loaded.data_config.image_size == CACHE
    for k, v in model.network.state_dict().items():
        assert torch.equal(v, loaded.network.state_dict()[k])

    samples = pd.read_parquet(train / "samples.parquet")
    store = config.paths.frame_store
    observations = [Observation(requested=pd.Timestamp(r.time), store=store,
                                frames={w: getattr(r, f"frame_{w}") for w in (171, 193)},
                                times={w: pd.Timestamp(r.time) for w in (171, 193)})
                    for r in samples.itertuples()]
    detections = loaded.predict(observations, batch_size=2)
    assert len(detections) == len(samples)

    cfg = model.data_config.model_copy(update={"features": ["coronal_hole"]})
    api_cache, _ = _build_cache(observations, model.preprocess, tmp_path / "api", workers=1)
    api = ScssNetDataset(api_cache, "daily", cfg)
    with torch.no_grad():
        for split in samples["split"].unique():
            dataset = ScssNetDataset(train, split, cfg)
            for k, index in enumerate(dataset.indices):
                item = dataset[k]
                assert torch.equal(api[int(index)]["image"], item["image"])  # bit for bit
                expected = torch.sigmoid(model.network(item["image"][None]))[0].numpy()
                det = detections[int(index)]
                # float32 sums differ in the last bits between batch sizes (2 here, 1 above)
                np.testing.assert_allclose(det.probabilities, expected, atol=1e-5)
                assert set(det.channels.values()) == {"used"}
                np.testing.assert_array_equal(det.image,
                                              dataset.reader.images[int(index), 1])
                assert det.time == pd.Timestamp(samples.loc[index, "time"])


def cap(size: int, radius_deg: float, shift_px: float = 0.0) -> np.ndarray:
    """A circular cap at disk centre (B0 = 0) of angular radius ``radius_deg``, optionally
    shifted west by ``shift_px``."""
    c, r = canonical_center(size), canonical_radius(size)
    yy, xx = np.mgrid[0:size, 0:size]
    rho = np.hypot(xx - c - shift_px, yy - c) / r
    return (rho <= np.sin(np.radians(radius_deg))).astype(np.float32)


def detection(probabilities: np.ndarray) -> Detection:
    det = Detection(requested=pd.Timestamp("2020-03-20 12:00", tz="UTC"),
                    time=pd.Timestamp("2020-03-20 12:00", tz="UTC"),
                    probabilities=probabilities, features=tuple(FEATURES),
                    thresholds={f: 0.5 for f in FEATURES},
                    labels={f: f.upper() for f in FEATURES}, image=None,
                    channels={193: "used", 171: "missing"}, model="test")
    det.__dict__["b0_deg"] = 0.0  # cached_property: a disk-centre cap stays at lat 0
    return det


def test_detection_measures_a_known_cap(tmp_path):
    size = 512
    big, small = cap(size, 30.0), cap(size, 10.0, shift_px=20)
    det = detection(np.stack([big, small]))
    det.__dict__["l0_deg"] = 100.0
    holes = det.holes(min_area=0)
    assert len(holes) == 1  # the small outline lies inside the big one: one hole
    hole = holes.iloc[0]
    expected = 1e6 * (1 - np.cos(np.radians(30)))  # cap area / hemisphere, in MSH
    assert hole.kind == "hole" and not hole.attached_to_cap
    assert hole.area_msh == pytest.approx(expected, rel=0.01)
    assert hole.area_coronal_hole == pytest.approx(expected, rel=0.01)
    assert hole.area_coronal_hole_nssc == pytest.approx(1e6 * (1 - np.cos(np.radians(10))),
                                                        rel=0.03)
    assert abs(hole.lat) < 0.1 and abs(hole.lon) < 0.1
    assert hole.carrington_lon == pytest.approx(100.0, abs=0.1)
    assert hole.mean_probability == pytest.approx(1.0)
    assert hole.overlap == pytest.approx(det.overlap)
    assert det.overlap == pytest.approx(small.sum() / big.sum(), rel=1e-6)
    summary = det.summary(min_area=0)
    assert summary["holes"].tolist() == [1, 1]
    assert summary.loc["coronal_hole", "disk_fraction"] == pytest.approx(0.25, rel=0.01)
    assert det.holes(min_area=expected * 2).empty
    assert "1/2 channels" in repr(det) and "1 hole," in repr(det)

    saved = np.load(det.save(tmp_path / "det"))
    assert saved["masks"].shape == (2, size, size) and "image_193" not in saved
    assert json.loads(str(saved["metadata"]))["note"] == "model predictions, not observations"


def test_detection_without_holes():
    det = detection(np.zeros((2, 64, 64), np.float32))
    det.__dict__["l0_deg"] = 0.0
    assert det.holes().empty and np.isnan(det.overlap)
    assert det.summary()["holes"].tolist() == [0, 0]


def test_load_model_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLARSIGHT_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="unknown model"):
        load_model("no-such-model")
    card = MODELS["coronal-holes"]
    if card.url is None:
        with pytest.raises(FileNotFoundError, match="not published yet"):
            load_model("coronal-holes")
