"""Evaluate a trained model on the cached validation/test splits.

``evaluation_report`` produces the content of a run's metrics.json:

- thresholds chosen per feature on validation (best mean per-image IoU, or tolerant F1
  for features selected on ``relaxed_f1``)
- validation and test metrics at 0.5 and at the chosen thresholds, for the full
  disk and the central disk
- test metrics by year (does performance hold up as the instrument ages?)
- a test-time channel ablation: other channels are treated as missing, which the
  model has learned to handle through channel dropout and availability planes
- the validation threshold sweep (mean IoU per threshold)
- for a combined dataset (several caches), validation and test metrics per cache
  (``by_source``); thresholds are then chosen on the mean over caches, each counting equally
"""

from collections.abc import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from solarsight.config import DataConfig, TrainConfig
from solarsight.data.dataset import CombinedDataset, ScssNetDataset, limit_opencv_threads
from solarsight.models.unet import input_memory_format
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
    thresholds: Iterable[float] | None = None,
) -> SegmentationMetrics:
    """Accumulate metrics for every sample of ``dataset`` (no augmentation). ``loader`` (over
    ``dataset``, unshuffled) can be passed to reuse persistent workers between calls.
    ``thresholds`` defaults to ``train_config.thresholds``; each is counted independently, so
    a shorter list gives the same values for the thresholds it keeps, faster."""
    config = dataset.config
    wavelengths = dataset.wavelengths
    if loader is None:
        limit_opencv_threads()  # before the loader forks its workers
        loader = DataLoader(
            dataset,
            batch_size=batch_size or train_config.batch_size,
            shuffle=False,
            num_workers=train_config.num_workers,
        )
    metrics = SegmentationMetrics(
        list(config.features),
        list(train_config.thresholds if thresholds is None else thresholds),
        relaxed_tolerance_px=train_config.relaxed_tolerance_px,
    )
    model.eval()
    memory_format = input_memory_format(model)
    for batch in loader:
        image = batch["image"]
        if keep_wavelengths is not None:
            image = keep_only(image, keep_wavelengths, wavelengths, config)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16,
            enabled=device.startswith("cuda") and train_config.mixed_precision,
        ):
            logits = model(image.to(device, memory_format=memory_format))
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
    validation: ScssNetDataset | CombinedDataset,
    test: ScssNetDataset | CombinedDataset,
    train_config: TrainConfig,
    device: str,
) -> dict:
    features = list(validation.config.features)
    key = train_config.selection_keys(features)  # {feature: metric}
    val = evaluate(model, validation, train_config, device)
    chosen = val.best_thresholds(key=key, groups=validation.sources)
    half = {feature: 0.5 for feature in features}
    tst = evaluate(model, test, train_config, device)

    report = {
        "features": features,
        "selection_metric": train_config.selection_metric,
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
                str(t): val.summary(t)[feature][key[feature]] for t in train_config.thresholds
            }
            for feature in features
        },
        "test_channel_ablation": {},
    }
    if len(validation.sources) > 1:
        report["by_source"] = {
            split: {
                name: {"t0.5": _by_region(sub, half), "chosen": _by_region(sub, chosen)}
                for name, sub in by_source(metrics, dataset.sources).items()
            }
            for split, metrics, dataset in (("validation", val, validation),
                                            ("test", tst, test))
        }
        report["validation_balanced"] = {
            label: balanced_metric(val, validation.sources, thresholds, key=key)
            for label, thresholds in (("t0.5", half), ("chosen", chosen))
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


def _value(summary: dict[str, float], feature: str, key: str | dict[str, str]) -> float:
    """A feature's ``key`` metric (``key`` per feature when a dict); NaN when absent."""
    return summary.get(key if isinstance(key, str) else key[feature], float("nan"))


def mean_metric(summary: dict[str, dict[str, float]], key: str | dict[str, str] = "iou"
                ) -> float:
    """Mean over features of ``key``, one metric for all or {feature: metric} (NaN features
    ignored)."""
    values = [_value(v, f, key) for f, v in summary.items()]
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def mean_iou(summary: dict[str, dict[str, float]]) -> float:
    """Mean over features of the per-image IoU (NaN features ignored)."""
    return mean_metric(summary, "iou")


def by_source(
    metrics: SegmentationMetrics, sources: dict[str, list[str]]
) -> dict[str, SegmentationMetrics]:
    """The metrics of each source's samples (``dataset.sources``: {cache name: sample ids})."""
    return {name: metrics.subset(ids) for name, ids in sources.items()}


def balanced_metric(
    metrics: SegmentationMetrics,
    sources: dict[str, list[str]],
    thresholds: float | dict[str, float] = 0.5,
    *,
    region: str = "disk",
    key: str | dict[str, str] = "iou",
) -> float:
    """Mean of ``key`` (one metric, or {feature: metric}) over the (source, feature) pairs
    that have labels: each cache of a combined dataset counts equally whatever its size, and
    a feature two caches label counts once per cache. With one source this is
    ``mean_metric`` (the mean over features)."""
    def summary(m: SegmentationMetrics) -> dict[str, dict[str, float]]:
        if isinstance(thresholds, dict):
            return {f: m.summary(thresholds[f], region=region)[f] for f in m.features}
        return m.summary(thresholds, region=region)

    if len(sources) <= 1:
        return mean_metric(summary(metrics), key)
    values = [_value(v, f, key) for m in by_source(metrics, sources).values()
              for f, v in summary(m).items()]
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")
