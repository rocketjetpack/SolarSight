"""End-to-end: train two epochs on the synthetic cache, evaluate, compare."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from cache_workspace import TABLE

from solarsight.config import DataConfig, TrainConfig
from solarsight.preprocessing.cache import build_cache
from solarsight.training.trainer import train

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_train_with_gradient_accumulation(workspace, tmp_path, monkeypatch):
    # One training batch per epoch with grad_accum_steps=3: the short final group
    # must still produce an optimizer step.
    _, preprocess = workspace
    cache = build_cache(preprocess)
    samples = pd.read_parquet(cache / "samples.parquet")
    samples["split"] = ["train", "validation", "test"]
    samples.to_parquet(cache / "samples.parquet", index=False)

    data = DataConfig(cache=cache, image_size=64)
    train_config = TrainConfig(
        max_epochs=2, batch_size=1, grad_accum_steps=3, num_workers=0, warmup_epochs=1,
        image_samples=1, runs_dir=tmp_path / "runs", grad_clip_norm=1.0,
    )
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": 2, "architecture": "unet", "activation": None}
    steps = []
    original_step = torch.optim.AdamW.step
    monkeypatch.setattr(
        torch.optim.AdamW, "step",
        lambda self, *a, **k: (steps.append(1), original_step(self, *a, **k))[1],
    )
    result = train("accum", data, model, train_config, run_final_evaluation=False)

    assert result.epochs_run == 2
    assert len(steps) == 2  # one optimizer step per epoch


def test_train_evaluate_and_compare(workspace, tmp_path):
    _, preprocess = workspace
    cache = build_cache(preprocess)
    samples = pd.read_parquet(cache / "samples.parquet")
    samples["split"] = ["train", "validation", "test"]
    samples.to_parquet(cache / "samples.parquet", index=False)

    data = DataConfig(cache=cache, image_size=64, channel_dropout=0.3)
    train_config = TrainConfig(
        max_epochs=2, batch_size=1, num_workers=0, warmup_epochs=1, image_every=1,
        image_samples=1, runs_dir=tmp_path / "runs",
        ablation_subsets={"all": [171, 193], "193_only": [193]},
    )
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": 2, "architecture": "unet", "activation": None}
    result = train("smoke", data, model, train_config)

    run = tmp_path / "runs/smoke"
    assert result.run_dir == run and result.epochs_run == 2
    for name in ("config.yaml", "history.csv", "best.pt", "last.pt", "metrics.json"):
        assert (run / name).exists(), name
    assert any(p.name.startswith("events.out") for p in run.rglob("*"))
    assert len(pd.read_csv(run / "history.csv")) == 2

    metrics = json.loads((run / "metrics.json").read_text())
    assert set(metrics["test_channel_ablation"]) == {"all", "193_only"}
    assert set(metrics["test"]["chosen"]) == {"disk", "central"}
    assert metrics["thresholds_chosen_on_validation"].keys() == {"coronal_hole", "active_region"}

    with pytest.raises(FileExistsError):
        train("smoke", data, model, train_config)

    out = subprocess.run(
        [sys.executable, str(REPO / "scripts/compare_runs.py"), "--runs-dir",
         str(tmp_path / "runs"), "--detail"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "smoke" in out and "channel ablation" in out


def test_a_run_selected_on_each_features_own_metric(workspace, tmp_path):
    import numpy as np

    _, preprocess = workspace
    cache = build_cache(preprocess)
    samples = pd.read_parquet(cache / "samples.parquet")
    samples["split"] = ["validation", "train", "test"]  # CH-only validation sample
    samples.to_parquet(cache / "samples.parquet", index=False)

    data = DataConfig(cache=cache, image_size=64)
    selection = {"coronal_hole": "relaxed_f1"}
    train_config = TrainConfig(
        max_epochs=2, batch_size=1, num_workers=0, warmup_epochs=1, image_samples=1,
        runs_dir=tmp_path / "runs", compile_model=False, relaxed_tolerance_px=1,
        selection_metric=selection, ablation_subsets={"all": [171, 193]},
    )
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": 2, "architecture": "unet", "activation": None}
    train("per_feature", data, model, train_config)

    run = tmp_path / "runs/per_feature"
    history = pd.read_csv(run / "history.csv")
    assert "val_mean_score" in history and "val_mean_iou" not in history
    # only the CH output is labelled in validation, so the score is its tolerant F1
    assert np.allclose(history["val_mean_score"], history["val_relaxed_f1_coronal_hole"])
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["selection_metric"] == selection
    sweep = metrics["validation_threshold_sweep"]["coronal_hole"]
    chosen = metrics["thresholds_chosen_on_validation"]["coronal_hole"]
    assert metrics["validation"]["chosen"]["disk"]["coronal_hole"]["relaxed_f1"] == \
        pytest.approx(sweep[str(chosen)])
    assert torch.load(run / "best.pt", weights_only=False)["selection_metric"] == selection


def test_a_run_with_per_output_losses_and_equal_weighting(workspace, tmp_path):
    import numpy as np
    import yaml

    _, preprocess = workspace
    cache = build_cache(preprocess)
    samples = pd.read_parquet(cache / "samples.parquet")
    samples["split"] = ["train", "validation", "test"]
    samples.to_parquet(cache / "samples.parquet", index=False)
    data = DataConfig(cache=cache, image_size=64)
    region = {"coronal_hole": "cldice", "active_region": "tolerant_dice"}
    train_config = TrainConfig(
        max_epochs=2, batch_size=2, num_workers=0, warmup_epochs=1, image_samples=1,
        runs_dir=tmp_path / "runs", compile_model=False, loss_weighting="outputs",
        region_loss=region, ablation_subsets={"all": [171, 193]},
    )
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": 2, "architecture": "unet", "activation": None}
    train("losses", data, model, train_config, run_final_evaluation=False)

    run = tmp_path / "runs/losses"
    history = pd.read_csv(run / "history.csv")
    assert np.isfinite(history[["loss", "loss_coronal_hole", "loss_active_region"]]).all().all()
    saved = yaml.safe_load((run / "config.yaml").read_text())["train"]
    assert saved["region_loss"] == region and saved["loss_weighting"] == "outputs"

    with pytest.raises(ValueError, match="filament"):
        train("bad", data, model, train_config.model_copy(
            update={"region_loss": {"filament": "cldice"}}), run_final_evaluation=False)


def test_plateau_stopper_smooths_and_stops_only_on_a_real_plateau():
    from solarsight.training.trainer import PlateauStopper

    stopper = PlateauStopper(smooth_epochs=3, window=5, min_delta=0.01)
    assert stopper.update(0.3) == pytest.approx(0.3)
    assert stopper.update(0.6) == pytest.approx(0.45)  # rolling mean
    # Steady improvement: never stops.
    for k in range(10):
        stopper.update(0.6 + 0.02 * k)
        assert not stopper.should_stop
    # Noisy plateau around the last level: stops once the window has no real gain.
    top = stopper.smoothed[-1]
    stops = []
    for k in range(12):
        stopper.update(top + (0.005 if k % 2 else -0.005))
        stops.append(stopper.should_stop)
    assert not any(stops[:4]) and stops[-1]


def test_plateau_stopper_waits_for_min_epochs():
    from solarsight.training.trainer import PlateauStopper

    stopper = PlateauStopper(smooth_epochs=1, window=2, min_delta=0.001, min_epochs=10)
    for _ in range(9):
        stopper.update(0.5)
        assert not stopper.should_stop
    stopper.update(0.5)
    stopper.update(0.5)
    assert stopper.should_stop


def test_gradient_clipping_bounds_the_update_norm():
    model = torch.nn.Linear(4, 1)
    loss = (model(torch.full((2, 4), 1e3)) ** 2).sum()
    loss.backward()
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert total > 1.0  # the raw gradient was large
    norm = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters()))
    assert norm <= 1.0 + 1e-5


def _three_split_cache(preprocess):
    cache = build_cache(preprocess)
    samples = pd.read_parquet(cache / "samples.parquet")
    samples["split"] = ["train", "validation", "test"]
    samples.to_parquet(cache / "samples.parquet", index=False)
    return cache


@pytest.fixture
def deterministic():
    """Single-threaded deterministic CPU kernels: multithreaded CPU training is not bitwise
    reproducible, so two identical runs would already differ."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)


def test_resumed_run_matches_an_uninterrupted_one(workspace, tmp_path, deterministic):
    _, preprocess = workspace
    data = DataConfig(cache=_three_split_cache(preprocess), image_size=64)
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": 2, "architecture": "unet", "activation": None}

    def config(epochs):
        return TrainConfig(max_epochs=epochs, batch_size=1, num_workers=0, warmup_epochs=1,
                           image_samples=1, image_every=1, runs_dir=tmp_path / "runs",
                           compile_model=False, stop_window=50)

    train("full", data, model, config(4), run_final_evaluation=False)
    train("split", data, model, config(2), run_final_evaluation=False)
    with pytest.raises(FileExistsError):
        train("split", data, model, config(4), run_final_evaluation=False)
    # a kill after writing epoch 3's history row but before its checkpoint
    history = tmp_path / "runs/split/history.csv"
    rows = history.read_text().splitlines()
    history.write_text("\n".join(rows + [rows[-1].replace("2,", "3,", 1)]) + "\n")
    result = train("split", data, model, config(4), run_final_evaluation=False, resume=True)

    assert result.epochs_run == 4
    full = pd.read_csv(tmp_path / "runs/full/history.csv")
    split = pd.read_csv(tmp_path / "runs/split/history.csv")
    assert split["epoch"].tolist() == [1, 2, 3, 4]
    cols = ["loss", "lr", "val_mean_iou", "val_mean_iou_smoothed"]
    pd.testing.assert_frame_equal(full[cols], split[cols], atol=1e-6, rtol=0)
    a = torch.load(tmp_path / "runs/full/last.pt", weights_only=False)
    b = torch.load(tmp_path / "runs/split/last.pt", weights_only=False)
    for k in a["model"]:
        assert torch.allclose(a["model"][k].float(), b["model"][k].float(), atol=1e-6), k
    assert a["step"] == b["step"] and a["stopper"] == b["stopper"]
    assert "resumed after epoch 2" in (tmp_path / "runs/split/resumes.log").read_text()
    assert not list((tmp_path / "runs/split").glob(".*.partial"))  # atomic writes
    # resuming a run that has nothing left to do trains no further epochs
    again = train("full", data, model, config(4), run_final_evaluation=False, resume=True)
    assert again.epochs_run == 4
    assert len(pd.read_csv(tmp_path / "runs/full/history.csv")) == 4


def test_resume_refuses_weights_only_checkpoints(workspace, tmp_path):
    _, preprocess = workspace
    data = DataConfig(cache=_three_split_cache(preprocess), image_size=64)
    run = tmp_path / "runs/old"
    run.mkdir(parents=True)
    torch.save({"model": {}, "epoch": 3}, run / "last.pt")
    cfg = TrainConfig(max_epochs=4, num_workers=0, runs_dir=tmp_path / "runs")
    with pytest.raises(ValueError, match="weights only"):
        train("old", data, {"encoder_name": "resnet18", "encoder_weights": None,
                            "in_channels": 5, "classes": 2}, cfg, resume=True)
    with pytest.raises(FileNotFoundError):
        train("missing", data, {}, cfg, resume=True)


def test_history_rows_keep_an_existing_header(tmp_path):
    from solarsight.training.trainer import _append_history

    path = tmp_path / "history.csv"
    path.write_text("epoch,seconds,loss\n1,2.0,0.5\n")  # written by an older version
    _append_history(path, {"epoch": 2, "seconds": 3.0, "loss": 0.4, "data_wait_seconds": 0.1})
    history = pd.read_csv(path)
    assert list(history.columns) == ["epoch", "seconds", "loss"]
    assert history.iloc[1].tolist() == [2, 3.0, 0.4]
    fresh = tmp_path / "fresh.csv"
    _append_history(fresh, {"epoch": 1, "data_wait_seconds": 0.1})
    assert list(pd.read_csv(fresh).columns) == ["epoch", "data_wait_seconds"]


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_channels_last_run_trains_logs_timing_and_reloads(workspace, tmp_path):
    from solarsight.analysis.diagnostics import load_run
    from solarsight.models.unet import input_memory_format

    _, preprocess = workspace
    data = DataConfig(cache=_three_split_cache(preprocess), image_size=64)
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": 2, "architecture": "unet", "activation": None}
    config = TrainConfig(max_epochs=2, batch_size=1, num_workers=0, warmup_epochs=1,
                         image_samples=1, runs_dir=tmp_path / "runs", compile_model=False,
                         channels_last=True, ablation_subsets={"all": [171, 193]})
    train("cl", data, model, config)
    history = pd.read_csv(tmp_path / "runs/cl/history.csv")
    for column in ("train_seconds", "data_wait_seconds", "val_seconds"):
        assert (history[column] >= 0).all(), column
    run = load_run(tmp_path / "runs/cl")
    assert run.train_config.channels_last
    assert input_memory_format(run.model) == torch.channels_last


def test_init_from_starts_from_another_runs_best_weights(workspace, tmp_path):
    _, preprocess = workspace
    data = DataConfig(cache=_three_split_cache(preprocess), image_size=64)
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": 2, "architecture": "unet", "activation": None}

    def config(learning_rate):
        return TrainConfig(max_epochs=1, batch_size=1, num_workers=0, warmup_epochs=1,
                           image_samples=1, runs_dir=tmp_path / "runs", compile_model=False,
                           seed=7).model_copy(update={"learning_rate": learning_rate})

    train("base", data, model, config(1e-3), run_final_evaluation=False)
    # learning rate 0: an epoch of "training" leaves the parameters where they started
    train("tuned", data, model, config(0.0), run_final_evaluation=False,
          init_from=tmp_path / "runs/base")
    base = torch.load(tmp_path / "runs/base/best.pt", weights_only=False)["model"]
    tuned = torch.load(tmp_path / "runs/tuned/last.pt", weights_only=False)["model"]
    parameters = [k for k in base if "running_" not in k and "num_batches" not in k]
    assert parameters
    for k in parameters:  # (batch-norm statistics still move in train mode)
        assert torch.equal(base[k], tuned[k]), k
    saved = yaml.safe_load((tmp_path / "runs/tuned/config.yaml").read_text())
    assert saved["init_from"]["run"] == str(tmp_path / "runs/base")
    assert saved["init_from"]["epoch"] == 1


@pytest.mark.parametrize("shared", [False, True], ids=["output_per_cache", "shared_output"])
def test_combined_run_trains_on_both_caches_and_reports_each(workspace, tmp_path, shared):
    import shutil

    from solarsight.analysis.diagnostics import load_run

    _, preprocess = workspace
    main = build_cache(preprocess)
    second = tmp_path / "second"
    shutil.copytree(main, second)
    for cache, suffix in ((main, ""), (second, "_b")):
        samples = pd.read_parquet(cache / "samples.parquet")
        samples["split"] = ["train", "test", "validation"]  # CH, AR, CH
        old_ids = samples["sample_id"].tolist()
        samples["sample_id"] = [i + suffix for i in old_ids]
        samples.to_parquet(cache / "samples.parquet", index=False)
        labels = json.loads((cache / "labels.json").read_text())
        (cache / "labels.json").write_text(json.dumps({k + suffix: v for k, v in labels.items()}))

    if shared:  # both caches' CH labels train one output
        features, extra = ["coronal_hole", "active_region"], {"cache": second}
    else:
        features = ["coronal_hole", "active_region", "coronal_hole_b"]
        extra = {"cache": second, "rename": {"coronal_hole": "coronal_hole_b"}}
    data = DataConfig(cache=main, image_size=64, features=features, extra_caches=[extra])
    train_config = TrainConfig(max_epochs=2, batch_size=2, num_workers=0, warmup_epochs=1,
                               image_every=1, image_samples=2, runs_dir=tmp_path / "runs",
                               compile_model=False, ablation_subsets={"all": [171, 193]})
    model = {"encoder_name": "resnet18", "encoder_weights": None, "in_channels": 5,
             "classes": len(features), "architecture": "unet", "activation": None}
    train("combined", data, model, train_config)

    run = tmp_path / "runs/combined"
    history = pd.read_csv(run / "history.csv").iloc[-1]
    # The validation score counts each cache once: the mean of its CH IoU on each cache.
    if shared:
        per_cache = [history[f"val_iou_coronal_hole_{main.name}"],
                     history["val_iou_coronal_hole_second"]]
    else:
        per_cache = [history["val_iou_coronal_hole"], history["val_iou_coronal_hole_b"]]
        assert not any(c.endswith("_second") for c in history.index)  # nothing repeated
    assert history["val_mean_iou"] == pytest.approx(sum(per_cache) / 2)

    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["thresholds_chosen_on_validation"].keys() == set(features)
    assert set(metrics["by_source"]["validation"]) == {main.name, "second"}
    for source in (main.name, "second"):
        assert metrics["by_source"]["validation"][source]["chosen"]["disk"]["coronal_hole"][
            "images"] == (1 if shared or source == main.name else 0)
        # the AR output is shared in both set-ups
        assert metrics["by_source"]["test"][source]["chosen"]["disk"]["active_region"][
            "images"] == 1
    assert "validation_balanced" in metrics

    loaded = load_run(run)
    assert loaded.data_config.extra_caches[0].cache == second
