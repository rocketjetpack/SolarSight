"""Training loop for the multi-channel, multi-feature segmentation model.

A run lives in ``{runs_dir}/{name}/``:

- config.yaml       resolved data, model and train settings, overrides, git revision
- events.out.*      TensorBoard logs (scalars and prediction overlays)
- history.csv       per-epoch losses and validation metrics
- best.pt          weights of the epoch with the best validation score
- last.pt          full training state after the latest epoch (weights, optimizer, scheduler,
                   stopping rule, step counter, RNG states): ``train(..., resume=True)`` or
                   ``scripts/train.py --name <run> --resume`` continues from it. Both files are
                   written atomically (temporary file, then rename), so an interrupted run
                   never leaves a half-written checkpoint.
- metrics.json      final evaluation of best.pt on validation and test

View with:  tensorboard --logdir runs   (VS Code forwards the port)
"""

import csv
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from solarsight.analysis.evaluate import (
    balanced_metric,
    by_source,
    evaluate,
    evaluation_report,
    mean_iou,
)
from solarsight.config import DataConfig, TrainConfig
from solarsight.data.dataset import (
    CombinedDataset,
    ScssNetDataset,
    build_dataset,
    limit_opencv_threads,
)
from solarsight.io import git_revision
from solarsight.models.unet import build_model, input_memory_format
from solarsight.preprocessing.geometry import radius_grid
from solarsight.training.losses import segmentation_loss

PREDICTION_COLOR = (255, 220, 0)  # yellow
DISPLAY_CHANNEL = {"coronal_hole": 193, "active_region": 171, "filament": 304}
FEATURE_COLOR = {"coronal_hole": (0, 230, 255), "active_region": (255, 60, 230),
                 "filament": (60, 255, 120)}


@dataclass
class RunResult:
    run_dir: Path
    best_epoch: int
    best_score: float
    epochs_run: int


CHECKPOINT_VERSION = 1


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _truncate_history(path: Path, last_epoch: int) -> None:
    """Drop history rows after ``last_epoch`` (written after the last checkpoint)."""
    if not path.exists():
        return
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    kept = [r for r in rows if int(r["epoch"]) <= last_epoch]
    with open(path, "w", newline="") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(kept)


def _append_history(path: Path, row: dict) -> None:
    """Append one epoch row. An existing file keeps its own header (columns this row lacks
    are left empty, new ones dropped), so resuming a run written by an older version never
    shifts values under the wrong column."""
    fieldnames = list(row)
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        with open(path, newline="") as file:
            fieldnames = next(csv.reader(file), fieldnames)
    with open(path, "a", newline="") as file:
        out = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            out.writeheader()
        out.writerow(row)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PlateauStopper:
    """Smoothed validation score and the sliding-window stopping rule.

    ``update`` takes the raw score of each epoch and returns the rolling mean
    over the last ``smooth_epochs`` epochs. ``should_stop`` is true once the
    best smoothed score within the last ``window`` epochs is not at least
    ``min_delta`` above the best smoothed score before that window.
    """

    def __init__(self, smooth_epochs: int, window: int, min_delta: float, min_epochs: int = 0):
        self.smooth_epochs = smooth_epochs
        self.window = window
        self.min_delta = min_delta
        self.min_epochs = min_epochs
        self.raw: list[float] = []
        self.smoothed: list[float] = []

    def update(self, score: float) -> float:
        self.raw.append(score)
        recent = self.raw[-self.smooth_epochs :]
        self.smoothed.append(float(np.mean(recent)))
        return self.smoothed[-1]

    def state_dict(self) -> dict:
        return {"raw": list(self.raw), "smoothed": list(self.smoothed)}

    def load_state_dict(self, state: dict) -> None:
        self.raw, self.smoothed = list(state["raw"]), list(state["smoothed"])

    @property
    def should_stop(self) -> bool:
        n = len(self.smoothed)
        if n <= max(self.window, self.min_epochs):
            return False
        before = max(self.smoothed[: n - self.window])
        within = max(self.smoothed[n - self.window :])
        return within < before + self.min_delta


def _display(channel: np.ndarray) -> np.ndarray:
    return (np.clip((channel + 3.0) / 6.0, 0, 1) * 255).astype(np.uint8)


def prediction_panel(
    item: dict, probabilities: np.ndarray, features: list[str], wavelengths: list[int],
    threshold: float = 0.5,
) -> np.ndarray:
    """RGB tiles, one per feature: the feature's display channel with the label
    outline (feature colour) and the predicted outline (yellow)."""
    tiles = []
    for f, feature in enumerate(features):
        base_feature = next((k for k in DISPLAY_CHANNEL if feature.startswith(k)), None)
        channel = wavelengths.index(DISPLAY_CHANNEL.get(base_feature, wavelengths[0]))
        base = _display(item["image"][channel].numpy())
        rgb = np.repeat(base[:, :, None], 3, axis=2)
        if item["loss_mask"][f].sum() > 0:
            label = (item["target"][f].numpy() >= 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(label, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = FEATURE_COLOR.get(base_feature, (255, 60, 230))
            cv2.drawContours(rgb, contours, -1, color, 1)
        # Only the disk is scored; predictions beyond it would just clutter the overlay.
        on_disk = radius_grid(probabilities.shape[-1]) <= 1.0
        predicted = ((probabilities[f] >= threshold) & on_disk).astype(np.uint8)
        contours, _ = cv2.findContours(predicted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, PREDICTION_COLOR, 1)
        tiles.append(rgb)
    return np.concatenate(tiles, axis=1)


def _pick_display_samples(dataset: ScssNetDataset | CombinedDataset, n: int) -> list[int]:
    """Validation samples covering CH-only, AR-only and both, spread over time; for a
    combined dataset, about n / (number of caches) from each cache."""
    if isinstance(dataset, CombinedDataset):
        picks, offset, parts = [], 0, dataset.parts
        for k, part in enumerate(parts):
            share = n // len(parts) + (1 if k < n % len(parts) else 0)
            if share:
                picks += [offset + i for i in _pick_display_samples(part, share)]
            offset += len(part)
        return picks
    samples = dataset.reader.samples.loc[dataset.indices]
    groups = [
        samples["has_coronal_hole"] & samples["has_active_region"],
        samples["has_coronal_hole"] & ~samples["has_active_region"],
        ~samples["has_coronal_hole"] & samples["has_active_region"],
    ]
    positions = {index: k for k, index in enumerate(dataset.indices)}
    picks: list[int] = []
    for group in groups:
        members = [positions[i] for i in samples.index[group]]
        if members:
            step = max(len(members) // max(n // 3, 1), 1)
            picks += members[::step][: max(n // 3, 1)]
    return picks[:n] or list(range(min(n, len(dataset))))


@torch.no_grad()
def _log_images(writer, model, dataset, picks, device, epoch, use_amp):
    model.eval()
    features = list(dataset.config.features)
    memory_format = input_memory_format(model)
    for k, index in enumerate(picks):
        item = dataset[index]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(item["image"][None].to(device, memory_format=memory_format))
        probabilities = torch.sigmoid(logits.float())[0].cpu().numpy()
        panel = prediction_panel(item, probabilities, features, dataset.wavelengths)
        writer.add_image(f"predictions/{k}_{item['sample_id']}", panel, epoch, dataformats="HWC")


def train(
    name: str,
    data_config: DataConfig,
    model_config: dict,
    train_config: TrainConfig,
    *,
    limit: int | None = None,
    run_final_evaluation: bool = True,
    overrides: dict | None = None,
    resume: bool = False,
    init_from: str | Path | None = None,
) -> RunResult:
    """Train, keep the best checkpoint by the validation score (mean IoU, or tolerant F1
    with ``selection_metric: relaxed_f1``, or each feature's own metric), then evaluate it.

    With ``resume=True`` the run continues from ``{run_dir}/last.pt``: the configs passed
    should be the run's own (``scripts/train.py --resume`` reads them from config.yaml).

    ``init_from`` (a run directory) starts the model from that run's best.pt weights instead
    of ``model_config["encoder_weights"]``, for fine-tuning. The architecture must match;
    the optimizer, schedule and stopping rule start fresh."""
    run_dir = Path(train_config.runs_dir) / name
    checkpoint = None
    if resume:
        if not (run_dir / "last.pt").exists():
            raise FileNotFoundError(f"{run_dir / 'last.pt'} not found: nothing to resume")
        checkpoint = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError(f"{run_dir / 'last.pt'} holds weights only (written before "
                             "resumable checkpoints); it cannot be resumed")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already exists; choose another --name")
    initial = None
    if init_from is not None and not resume:  # a resumed run's last.pt holds its weights
        initial = torch.load(Path(init_from) / "best.pt", map_location="cpu", weights_only=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(train_config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and train_config.mixed_precision
    features = list(data_config.features)
    keys = train_config.selection_keys(features)  # {feature: selection metric}
    metric = train_config.selection_name
    unknown = set(train_config.region_loss) - set(features)
    if unknown:
        raise ValueError(f"region_loss names outputs the model doesn't have: {sorted(unknown)}")
    region_losses = [train_config.region_loss.get(f, "dice") for f in features]
    loss_options = {"tolerance_px": train_config.loss_tolerance_px,
                    "cldice_iterations": train_config.cldice_iterations,
                    "cldice_weight": train_config.cldice_weight}

    model_config = {**model_config, "classes": len(features)}
    if resume:
        with open(run_dir / "resumes.log", "a") as log:
            log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} resumed after epoch "
                      f"{checkpoint['epoch']} (git {git_revision()})\n")
    else:
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "name": name,
                    "git_revision": git_revision(),
                    "device": device,
                    "overrides": overrides or {},
                    "limit": limit,  # training subset size, restored on resume
                    "init_from": None if initial is None else {
                        "run": str(init_from), "epoch": initial.get("epoch"),
                        "val_score": initial.get("val_score")},
                    "data": json.loads(data_config.model_dump_json()),
                    "model": model_config,
                    "train": json.loads(train_config.model_dump_json()),
                },
                sort_keys=False,
            )
        )

    train_set = build_dataset(data_config, "train", train=True)
    val_set = build_dataset(data_config, "validation")
    test_set = build_dataset(data_config, "test")
    if limit is not None:
        train_set = Subset(train_set, range(min(limit, len(train_set))))
    limit_opencv_threads()  # before any loader forks its workers
    loader = DataLoader(
        train_set,
        batch_size=train_config.batch_size,
        shuffle=True,
        drop_last=len(train_set) > train_config.batch_size,
        num_workers=train_config.num_workers,
        persistent_workers=train_config.num_workers > 0,
        pin_memory=device == "cuda",
        prefetch_factor=train_config.prefetch_factor if train_config.num_workers > 0 else None,
    )

    # Validation runs every epoch: keep its workers alive instead of forking new ones each time.
    val_loader = DataLoader(
        val_set,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        persistent_workers=train_config.num_workers > 0,
        pin_memory=device == "cuda",
        prefetch_factor=train_config.prefetch_factor if train_config.num_workers > 0 else None,
    )

    model = build_model(
        in_channels=model_config["in_channels"],
        classes=model_config["classes"],
        encoder_name=model_config["encoder_name"],
        encoder_weights=model_config["encoder_weights"],
    ).to(device)
    memory_format = torch.contiguous_format
    if train_config.channels_last:
        memory_format = torch.channels_last
        model = model.to(memory_format=memory_format)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    elif initial is not None:
        model.load_state_dict(initial["model"])  # strict: the architectures must match
    # Compiled for the training step only; `model` (same parameters) is used for
    # evaluation and checkpoints, so state_dict keys carry no "_orig_mod." prefix.
    train_forward = (
        torch.compile(model) if device == "cuda" and train_config.compile_model else model
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )
    # Linear warm-up per optimizer step, then halve the learning rate whenever the
    # smoothed validation score plateaus. With gradient accumulation, an optimizer step
    # covers `accum` batches; the last group of an epoch may be shorter.
    accum = train_config.grad_accum_steps
    batches_per_epoch = max(len(loader), 1)
    warmup_steps = train_config.warmup_epochs * math.ceil(batches_per_epoch / accum)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=train_config.lr_factor,
        patience=train_config.lr_patience, min_lr=train_config.min_lr,
    )
    stopper = PlateauStopper(
        train_config.smooth_epochs, train_config.stop_window, train_config.stop_min_delta,
        min_epochs=train_config.warmup_epochs,
    )
    step = 0
    history_path = run_dir / "history.csv"
    best_score, best_epoch = -1.0, 0
    start_epoch = 1
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        plateau.load_state_dict(checkpoint["plateau"])
        stopper.load_state_dict(checkpoint["stopper"])
        step = checkpoint["step"]
        best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
        start_epoch = checkpoint["epoch"] + 1
        _truncate_history(history_path, checkpoint["epoch"])
        _set_rng_state(checkpoint["rng"])  # last: everything above may draw random numbers
        print(f"resuming {name} at epoch {start_epoch} (best so far {best_score:.4f} at "
              f"epoch {best_epoch})", flush=True)

    # purge_step drops TensorBoard events logged after the checkpoint by an interrupted run
    writer = SummaryWriter(log_dir=str(run_dir), purge_step=start_epoch if resume else None)
    picks = _pick_display_samples(val_set, train_config.image_samples)
    epoch = start_epoch - 1
    finished = checkpoint is not None and checkpoint.get("finished", False)

    for epoch in range(start_epoch, (0 if finished else train_config.max_epochs) + 1):
        model.train()
        start = time.time()
        totals = {"loss": 0.0, **{f"loss_{f}": 0.0 for f in features}}
        batches = 0
        # Time blocked waiting for the next batch: high means the data workers, not the GPU,
        # set the pace (every step ends in a GPU sync, loss.item(), so this is pure waiting).
        data_wait = 0.0
        optimizer.zero_grad(set_to_none=True)
        fetch_start = time.perf_counter()
        for batch in loader:
            data_wait += time.perf_counter() - fetch_start
            image = batch["image"].to(device, non_blocking=True, memory_format=memory_format)
            target = batch["target"].to(device, non_blocking=True)
            mask = batch["loss_mask"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = train_forward(image)
            logits = logits.float()
            loss = segmentation_loss(logits, target, mask, region=region_losses,
                                     weighting=train_config.loss_weighting, **loss_options)
            group_start = batches - batches % accum
            group_size = min(accum, batches_per_epoch - group_start)
            (loss / group_size).backward()
            if batches + 1 == group_start + group_size:
                if step < warmup_steps:
                    for group in optimizer.param_groups:
                        group["lr"] = train_config.learning_rate * (step + 1) / warmup_steps
                if train_config.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
            totals["loss"] += loss.item()
            with torch.no_grad():
                for f, feature in enumerate(features):
                    totals[f"loss_{feature}"] += segmentation_loss(
                        logits[:, f : f + 1], target[:, f : f + 1], mask[:, f : f + 1],
                        region=region_losses[f], **loss_options,
                    ).item()
            batches += 1
            fetch_start = time.perf_counter()
        train_means = {k: v / max(batches, 1) for k, v in totals.items()}
        train_seconds = time.time() - start

        # Only the 0.5 threshold is read during training (the full threshold sweep is for the
        # final evaluation); each threshold is counted independently, so values are unchanged.
        val_start = time.time()
        val_metrics = evaluate(model, val_set, train_config, device, loader=val_loader,
                               thresholds=[0.5])
        disk = val_metrics.summary(0.5, region="disk")
        central = val_metrics.summary(0.5, region="central")
        # Mean over features; with several caches, over (cache, feature) pairs, so a small
        # cache counts as much as a large one in checkpoint selection and the plateau rules.
        score = balanced_metric(val_metrics, val_set.sources, 0.5, key=keys)
        # Val IoU (disk, 0.5) per cache of an output several caches train (an output only
        # one cache trains is already val_iou_<output>).
        per_source = {}
        if len(val_set.sources) > 1:
            parts = {source: sub.summary(0.5, region="disk")
                     for source, sub in by_source(val_metrics, val_set.sources).items()}
            for feature in features:
                scores = {source: summary[feature]["iou"] for source, summary in parts.items()
                          if np.isfinite(summary[feature]["iou"])}
                if len(scores) > 1:
                    per_source.update({f"{feature}_{s}": v for s, v in scores.items()})
        smoothed = stopper.update(score if np.isfinite(score) else 0.0)
        lr = optimizer.param_groups[0]["lr"]
        if epoch > train_config.warmup_epochs:
            plateau.step(smoothed)

        writer.add_scalar("train/loss", train_means["loss"], epoch)
        for feature in features:
            writer.add_scalar(f"train/loss_{feature}", train_means[f"loss_{feature}"], epoch)
            for region, summary in (("disk", disk), ("central", central)):
                for key in ("iou", "dice", "precision", "recall", "area_ratio",
                            "relaxed_precision", "relaxed_recall", "relaxed_f1"):
                    value = summary[feature].get(key, float("nan"))
                    if np.isfinite(value):
                        writer.add_scalar(f"val_{region}/{feature}_{key}", value, epoch)
        for key, value in per_source.items():
            writer.add_scalar(f"val_by_source/{key}_iou", value, epoch)
        writer.add_scalar(f"val/mean_{metric}", score, epoch)
        writer.add_scalar(f"val/mean_{metric}_smoothed", smoothed, epoch)
        writer.add_scalar("lr", lr, epoch)
        if epoch == 1 or epoch % train_config.image_every == 0:
            _log_images(writer, model, val_set, picks, device, epoch, use_amp)
        val_seconds = time.time() - val_start

        row = {"epoch": epoch, "seconds": round(time.time() - start, 1), **train_means,
               "lr": lr, f"val_mean_{metric}": score, f"val_mean_{metric}_smoothed": smoothed,
               **{f"val_iou_{f}": disk[f]["iou"] for f in features},
               **{f"val_iou_{key}": value for key, value in per_source.items()},
               **{f"val_relaxed_f1_{f}": disk[f]["relaxed_f1"] for f in features
                  if "relaxed_f1" in disk[f]},
               "train_seconds": round(train_seconds, 1),
               "data_wait_seconds": round(data_wait, 1),
               "val_seconds": round(val_seconds, 1)}
        _append_history(history_path, row)
        print(f"epoch {epoch:3d}  loss {train_means['loss']:.4f}  val mean {metric} {score:.4f} "
              f"(smoothed {smoothed:.4f})  lr {lr:.1e}  "
              + "  ".join(f"{f} {disk[f]['iou']:.3f}"
                          + (f" (F1 {disk[f][keys[f]]:.3f})" if keys[f] != "iou" else "")
                          for f in features)
              + "".join(f"  {key} {value:.3f}" for key, value in per_source.items())
              + f"  ({row['seconds']} s: train {row['train_seconds']}, data wait "
              f"{row['data_wait_seconds']}, val {row['val_seconds']})", flush=True)

        weights = {"model": model.state_dict(), "epoch": epoch, "val_score": score,
                   "selection_metric": train_config.selection_metric,
                   "val_mean_iou": mean_iou(disk),
                   "model_config": model_config}
        if score > best_score:
            best_score, best_epoch = score, epoch
            _atomic_save(weights, run_dir / "best.pt")
        stop = stopper.should_stop
        _atomic_save({
            **weights, "checkpoint_version": CHECKPOINT_VERSION,
            "optimizer": optimizer.state_dict(), "plateau": plateau.state_dict(),
            "stopper": stopper.state_dict(), "step": step, "best_score": best_score,
            "best_epoch": best_epoch, "rng": _rng_state(),
            "finished": stop,  # the stopping rule fired: resuming goes straight to evaluation
        }, run_dir / "last.pt")
        if stop:
            print(f"stopping: smoothed validation score improved by less than "
                  f"{train_config.stop_min_delta} over the last {train_config.stop_window} "
                  f"epochs (best epoch {best_epoch})", flush=True)
            break

    if run_final_evaluation:
        best = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        report = evaluation_report(model, val_set, test_set, train_config, device)
        report["best_epoch"] = best_epoch
        report["epochs_run"] = epoch
        (run_dir / "metrics.json").write_text(json.dumps(report, indent=2))
        chosen = report["test"]["chosen"]["disk"]
        writer.add_hparams(
            {
                "encoder": model_config["encoder_name"],
                "pretrained": str(model_config["encoder_weights"]),
                "wavelengths": ",".join(map(str, data_config.use_wavelengths or ["all"])),
                "features": ",".join(features),
                "image_size": data_config.image_size,
                "lr": train_config.learning_rate,
                "loss": f"{train_config.loss_weighting}:{','.join(region_losses)}",
            },
            {
                f"hparam/val_mean_{metric}": best_score,
                "hparam/test_mean_iou": mean_iou(chosen),
                **{f"hparam/test_iou_{f}": chosen[f]["iou"] for f in features},
            },
            run_name=".",
        )
    writer.close()
    return RunResult(run_dir=run_dir, best_epoch=best_epoch, best_score=best_score,
                     epochs_run=epoch)
