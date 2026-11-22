"""Evaluate a trained model on the cached validation/test splits.

``evaluation_report`` produces the content of a run's metrics.json:

- thresholds chosen per feature on validation (best mean per-image IoU, or tolerant F1
  with ``selection_metric: relaxed_f1``)
- validation and test metrics at 0.5 and at the chosen thresholds, for the full
  disk and the central disk
- test metrics by year (does performance hold up as the instrument ages?)
- a test-time channel ablation: other channels are treated as missing, which the
  model has learned to handle through channel dropout and availability planes
- the validation threshold sweep (mean IoU per threshold)
"""

from collections.abc import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from solarsight.config import DataConfig, TrainConfig
from solarsight.data.dataset import ScssNetDataset
from solarsight.training.metrics import REGIONS, SegmentationMetrics


def input_layout(n_wavelengths: int, config: DataConfig) -> dict[str, int | None]:
    """Index of the geometry channel and first availability plane in the model input."""
    mu = n_wavelengths if config.geometry_channel else None
    planes = None
    if config.availability_planes:
        planes = n_wavelengths + (1 if config.geometry_channel else 0)
    return {"mu": mu, "planes": planes}


def keep_only(
    image: torch.Tensor, keep: Iterable[int], wavelengths: list[int], config: DataConfig
) -> torch.Tensor:
    """Batch copy with channels outside ``keep`` marked missing (filled, plane 0)."""
    image = image.clone()
    layout = input_layout(len(wavelengths), config)
    keep = set(keep)
    for c, wavelength in enumerate(wavelengths):
        if wavelength not in keep:
            image[:, c] = config.fill_value
            if layout["planes"] is not None:
                image[:, layout["planes"] + c] = 0.0
    return image


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataset: ScssNetDataset,
    train_config: TrainConfig,
    device: str,
    *,
    keep_wavelengths: Iterable[int] | None = None,
    batch_size: int | None = None,
    loader: DataLoader | None = None,
) -> SegmentationMetrics:
    """Accumulate metrics for every sample of ``dataset`` (no augmentation). ``loader`` (over
    ``dataset``, unshuffled) can be passed to reuse persistent workers between calls."""
    config = dataset.config
    wavelengths = dataset.reader.wavelengths
    loader = loader or DataLoader(
        dataset,
        batch_size=batch_size or train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
    )
    metrics = SegmentationMetrics(list(config.features), list(train_config.thresholds),
                                  relaxed_tolerance_px=train_config.relaxed_tolerance_px)
    model.eval()
    for batch in loader:
        image = batch["image"]
        if keep_wavelengths is not None:
            image = keep_only(image, keep_wavelengths, wavelengths, config)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16,
            enabled=device.startswith("cuda") and train_config.mixed_precision,
        ):
            logits = model(image.to(device))
        probabilities = torch.sigmoid(logits.float())
        years = [int(s[:4]) for s in batch["sample_id"]]
        metrics.update(
            probabilities,
            batch["target"].to(device),
            batch["loss_mask"].to(device),
            list(batch["sample_id"]),
            years,
        )
    return metrics


def _by_region(metrics: SegmentationMetrics, thresholds: dict[str, float]) -> dict:
    out = {}
    for region in REGIONS:
        out[region] = {
            feature: metrics.summary(thresholds[feature], region=region)[feature]
            for feature in metrics.features
        }
    return out


def evaluation_report(
    model: torch.nn.Module,
    validation: ScssNetDataset,
    test: ScssNetDataset,
    train_config: TrainConfig,
    device: str,
) -> dict:
    features = list(validation.config.features)
    key = train_config.selection_metric
    val = evaluate(model, validation, train_config, device)
    chosen = val.best_thresholds(key=key)
    half = {feature: 0.5 for feature in features}
    tst = evaluate(model, test, train_config, device)

    report = {
        "features": features,
        "selection_metric": key,
        "thresholds_chosen_on_validation": chosen,
        "validation": {"t0.5": _by_region(val, half), "chosen": _by_region(val, chosen)},
        "test": {"t0.5": _by_region(tst, half), "chosen": _by_region(tst, chosen)},
        "test_by_year": {
            str(year): {
                feature: tst.summary(chosen[feature], year=year)[feature] for feature in features
            }
            for year in tst.years()
        },
        "validation_threshold_sweep": {
            feature: {
                str(t): val.summary(t)[feature][key] for t in train_config.thresholds
            }
            for feature in features
        },
        "test_channel_ablation": {},
    }
    restriction = validation.config.use_wavelengths
    for name, subset in train_config.ablation_subsets.items():
        if restriction is not None and not set(subset) & set(restriction):
            continue  # the model never sees these channels
        metrics = evaluate(model, test, train_config, device, keep_wavelengths=subset)
        report["test_channel_ablation"][name] = {
            "wavelengths": subset,
            **_by_region(metrics, chosen),
        }
    return report


def mean_metric(summary: dict[str, dict[str, float]], key: str = "iou") -> float:
    """Mean over features of ``key`` (NaN features ignored)."""
    values = [v[key] for v in summary.values() if np.isfinite(v.get(key, float("nan")))]
    return float(np.mean(values)) if values else float("nan")


def mean_iou(summary: dict[str, dict[str, float]]) -> float:
    """Mean over features of the per-image IoU (NaN features ignored)."""
    return mean_metric(summary, "iou")
