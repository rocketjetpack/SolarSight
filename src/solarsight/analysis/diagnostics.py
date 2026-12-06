"""Diagnostics for models trained on coarse, incomplete labels.

Plain pixel IoU against the SCSS-Net polygons mixes three different kinds of
disagreement, which call for different responses:

- boundary disagreement: the prediction and the polygon outline the same
  feature but draw its edge a few pixels apart. Polygon simplification and
  smoothing in the labels make some of this unavoidable.
- extra objects: predicted features with no labelled counterpart. They may
  be real features the labels miss (small or short-lived ones) or genuine
  false positives such as filament channels.
- missed objects: labelled features the model does not find. They may be
  model failures or label errors.

This module separates them:

- band-ignored IoU@tau: IoU after discarding pixels within tau of the label
  edge.
- surface Dice@tau (Nikolov et al. 2021) and boundary IoU@tau (Cheng et al.
  2021): agreement of the outlines themselves, within tolerance tau.
- error decomposition: every FP/FN pixel is assigned to whole-object,
  boundary band or other.
- object matching: connected components on each side, matched by any
  overlap, with recall and precision by size.
- an object inventory of every component with its size, position,
  probability and channel intensities, for review.

Plus statistics:

- bootstrap confidence intervals, resampling calendar weeks because
  consecutive daily images are not independent.
- paired run-to-run differences.
- the noise of the validation score on the training plateau.

Tolerances are given in "reference pixels" of the 512 px grid (about 4.8
arcsec), so 512 px and 1024 px runs are compared at the same physical
tolerance. Boundaries created by the scoring mask itself (the limb and
CH/AR overlaps) are not treated as feature edges.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from solarsight.config import DataConfig, TrainConfig
from solarsight.data.dataset import ScssNetDataset
from solarsight.models.unet import build_model, input_memory_format
from solarsight.preprocessing.geometry import canonical_radius, mu_grid, radius_grid

REFERENCE_SIZE = 512
R_SUN_ARCSEC = 960.0  # mean apparent solar radius from SDO; varies +-1.7% over a year
DEFAULT_TAUS = (1, 2, 3, 5)  # reference pixels
# Minimum areas SPoCA uses before a detection enters HEK (Verbeeck et al. 2014).
# SCSS-Net's custom labels were seeded from SPoCA, so smaller labelled objects are rare.
SPOCA_MIN_AREA_ARCSEC2 = {"coronal_hole": 3000.0, "active_region": 1500.0}
SIZE_BINS_ARCSEC2 = (0.0, 1500.0, 3000.0, 1.0e4, 3.0e4, 1.0e5, np.inf)
_KERNEL = np.ones((3, 3), np.uint8)


def arcsec_per_pixel(size: int) -> float:
    return R_SUN_ARCSEC / canonical_radius(size)


def tau_pixels(tau_reference: float, size: int) -> float:
    """Tolerance in pixels of a ``size`` grid for ``tau_reference`` 512-grid pixels."""
    return tau_reference * size / REFERENCE_SIZE


# ---------------------------------------------------------------------------
# Loading a run and predicting


@dataclass
class Run:
    name: str
    run_dir: Path
    model: torch.nn.Module
    data_config: DataConfig
    train_config: TrainConfig
    model_config: dict
    thresholds: dict[str, float]
    metrics: dict | None
    epoch: int


def _known_fields(values: dict, model: type) -> dict:
    return {k: v for k, v in values.items() if k in model.model_fields}


def load_run(run_dir: str | Path, device: str = "cpu", checkpoint: str = "best.pt") -> Run:
    """Model with its trained weights, plus the run's resolved configs and thresholds.

    Thresholds are the per-feature ones chosen on validation (metrics.json),
    or 0.5 when the run has no final evaluation.
    """
    run_dir = Path(run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    data_config = DataConfig(**_known_fields(config["data"], DataConfig))
    train_config = TrainConfig(**_known_fields(config["train"], TrainConfig))
    state = torch.load(run_dir / checkpoint, map_location=device, weights_only=False)
    model_config = state.get("model_config", config["model"])
    model = build_model(
        in_channels=model_config["in_channels"],
        classes=model_config["classes"],
        encoder_name=model_config["encoder_name"],
        encoder_weights=None,  # the checkpoint supplies every weight
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()
    if train_config.channels_last:  # evaluate in the layout the run was trained and scored in
        model.to(memory_format=torch.channels_last)
    metrics_path = run_dir / "metrics.json"
    metrics = None
    thresholds = {f: 0.5 for f in data_config.features}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        thresholds = {f: float(t) for f, t in metrics["thresholds_chosen_on_validation"].items()}
    return Run(
        name=run_dir.name, run_dir=run_dir, model=model, data_config=data_config,
        train_config=train_config, model_config=model_config, thresholds=thresholds,
        metrics=metrics, epoch=int(state.get("epoch", -1)),
    )


class MeanProbability(torch.nn.Module):
    """Ensemble of segmentation models: returns the logit of the mean of the members'
    probabilities, so ``torch.sigmoid`` of its output (as in ``predict``) is the ensemble mean.
    """

    def __init__(self, models: list[torch.nn.Module]):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.stack([torch.sigmoid(m(x).float()) for m in self.models]).mean(0)
        return torch.logit(p.clamp(1e-6, 1 - 1e-6))


def ensemble(runs: list["Run"]) -> tuple[torch.nn.Module, dict[str, float]]:
    """(model, thresholds) for one run or the mean-probability ensemble of several runs with
    the same features and image size; ensemble thresholds are the mean of the runs'."""
    first = runs[0]
    for other in runs[1:]:
        if (list(other.data_config.features) != list(first.data_config.features)
                or other.data_config.image_size != first.data_config.image_size):
            raise ValueError(f"{other.run_dir}: features or image size differ from "
                             f"{first.run_dir}")
    if len(runs) == 1:
        return first.model, dict(first.thresholds)
    thresholds = {f: float(np.mean([r.thresholds[f] for r in runs]))
                  for f in first.data_config.features}
    return MeanProbability([r.model for r in runs]), thresholds


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    dataset: ScssNetDataset,
    device: str,
    *,
    batch_size: int = 16,
    num_workers: int = 8,
    mixed_precision: bool = True,
) -> Iterator[dict]:
    """Per sample: probabilities, target, loss mask and image (numpy, no augmentation).

    Uses the same bf16 autocast as ``analysis.evaluate.evaluate`` so the
    probabilities, and therefore the plain IoU, match the run's metrics.json.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    memory_format = input_memory_format(model)
    position = 0
    for batch in loader:
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16,
            enabled=device.startswith("cuda") and mixed_precision,
        ):
            logits = model(batch["image"].to(device, memory_format=memory_format))
        probabilities = torch.sigmoid(logits.float()).cpu().numpy()
        for n, sample_id in enumerate(batch["sample_id"]):
            yield {
                "position": position,
                "sample_id": sample_id,
                "probabilities": probabilities[n],
                "target": batch["target"][n].numpy(),
                "loss_mask": batch["loss_mask"][n].numpy(),
                "image": batch["image"][n].numpy(),
                "available": batch["available"][n].numpy(),
            }
            position += 1


# ---------------------------------------------------------------------------
# Geometry of masks


def boundary(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Edge pixels of ``mask`` (8-neighbourhood), excluding edges of ``valid``.

    A label cut off by the limb or by the CH/AR overlap exclusion acquires an
    edge there that is not a feature boundary; such pixels are dropped.
    """
    m = mask.astype(np.uint8)
    edge = mask & (cv2.erode(m, _KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0)
    valid_interior = cv2.erode(valid.astype(np.uint8), _KERNEL, borderType=cv2.BORDER_CONSTANT,
                               borderValue=0) > 0
    return edge & valid_interior


def distance_to(points: np.ndarray) -> np.ndarray:
    """Euclidean distance (pixels) from every pixel to the nearest ``True`` pixel."""
    if not points.any():
        return np.full(points.shape, np.inf, dtype=np.float32)
    return cv2.distanceTransform(
        (~points).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )


def components(mask: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """8-connected components: count (excluding background), label image, stats, centroids."""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    return n - 1, labels, stats, centroids


# ---------------------------------------------------------------------------
# Per-image scoring


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def score_image(
    probability: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    taus: tuple[float, ...] = DEFAULT_TAUS,
    *,
    channels: dict[int, np.ndarray] | None = None,
) -> tuple[dict, list[dict]]:
    """Scores for one image and feature, and one record per connected component.

    ``probability``, ``target`` and ``valid`` are (H, W); ``valid`` is the loss
    mask (labelled feature, on the disk, no CH/AR overlap). ``taus`` are in
    reference (512-grid) pixels. ``channels`` maps wavelength to its normalised
    (z-scored) image and is only used to describe components.
    """
    size = probability.shape[-1]
    valid = valid > 0
    label = (target >= 0.5) & valid  # soft targets: at least half the annotators
    pred = (probability >= threshold) & valid

    tp = int((label & pred).sum())
    fp = int((~label & pred).sum())
    fn = int((label & ~pred).sum())
    record: dict = {
        "label_px": int(label.sum()), "pred_px": int(pred.sum()),
        "tp": tp, "fp": fp, "fn": fn,
        "iou": _ratio(tp, tp + fp + fn),
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
    }

    label_edge = boundary(label, valid)
    pred_edge = boundary(pred, valid)
    d_label_edge = distance_to(label_edge)
    d_pred_edge = distance_to(pred_edge)

    # Components and matching (any overlap).
    n_lab, lab_ids, lab_stats, lab_centroids = components(label)
    n_pred, pred_ids, pred_stats, pred_centroids = components(pred)
    matched_lab = set(np.unique(lab_ids[label & pred]).tolist()) - {0}
    matched_pred = set(np.unique(pred_ids[label & pred]).tolist()) - {0}
    missed_object = np.isin(lab_ids, [k for k in range(1, n_lab + 1) if k not in matched_lab])
    extra_object = np.isin(pred_ids, [k for k in range(1, n_pred + 1) if k not in matched_pred])
    fp_mask = ~label & pred
    fn_mask = label & ~pred
    record.update({
        "label_objects": n_lab, "pred_objects": n_pred,
        "missed_objects": n_lab - len(matched_lab), "extra_objects": n_pred - len(matched_pred),
    })

    boundary_points_label = d_pred_edge[label_edge]  # label edge -> nearest predicted edge
    boundary_points_pred = d_label_edge[pred_edge]
    for tau in taus:
        t = tau_pixels(tau, size)
        key = f"{tau:g}"
        # IoU with the uncertain band around the label edge removed from scoring.
        keep = valid & (d_label_edge > t)
        ktp = int((label & pred & keep).sum())
        kfp = int((~label & pred & keep).sum())
        kfn = int((label & ~pred & keep).sum())
        record[f"band_iou@{key}"] = _ratio(ktp, ktp + kfp + kfn)
        # Surface Dice: fraction of both outlines lying within t of the other.
        both = len(boundary_points_label) + len(boundary_points_pred)
        if label_edge.any() or pred_edge.any():
            record[f"surface_dice@{key}"] = _ratio(
                (boundary_points_label <= t).sum() + (boundary_points_pred <= t).sum(), both
            )
        else:
            record[f"surface_dice@{key}"] = float("nan")
        # Boundary IoU: IoU of the inner bands of width t of each mask.
        g_band = label & (d_label_edge <= t)
        p_band = pred & (d_pred_edge <= t)
        record[f"boundary_iou@{key}"] = _ratio((g_band & p_band).sum(), (g_band | p_band).sum())
        # Error decomposition: whole objects first, then the boundary band.
        near = d_label_edge <= t
        record[f"fp_object@{key}"] = int((fp_mask & extra_object).sum())
        record[f"fp_boundary@{key}"] = int((fp_mask & ~extra_object & near).sum())
        record[f"fp_other@{key}"] = int((fp_mask & ~extra_object & ~near).sum())
        record[f"fn_object@{key}"] = int((fn_mask & missed_object).sum())
        record[f"fn_boundary@{key}"] = int((fn_mask & ~missed_object & near).sum())
        record[f"fn_other@{key}"] = int((fn_mask & ~missed_object & ~near).sum())

    if len(boundary_points_label) and len(boundary_points_pred):
        distances = np.concatenate([boundary_points_label, boundary_points_pred])
        record["hd95_px"] = float(np.percentile(distances, 95))
        record["assd_px"] = float(distances.mean())
    else:
        record["hd95_px"] = record["assd_px"] = float("nan")

    # Component records.
    r = radius_grid(size)
    mu = mu_grid(size)
    pixel_area = arcsec_per_pixel(size) ** 2
    d_label = distance_to(label)
    d_pred = distance_to(pred)
    objects = []
    for kind, n, ids, stats, centroids, matched, d_other in (
        ("label", n_lab, lab_ids, lab_stats, lab_centroids, matched_lab, d_pred),
        ("pred", n_pred, pred_ids, pred_stats, pred_centroids, matched_pred, d_label),
    ):
        for k in range(1, n + 1):
            region = ids == k
            x, y, w, h, area = (int(v) for v in stats[k])
            cx, cy = (float(v) for v in centroids[k])
            obj = {
                "kind": kind, "component": k, "matched": k in matched,
                "area_px": area, "area_arcsec2": area * pixel_area,
                "x": cx, "y": cy, "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
                "r": float(r[int(round(cy)), int(round(cx))]),
                "mu": float(mu[region].mean()),
                "prob_max": float(probability[region].max()),
                "prob_mean": float(probability[region].mean()),
                "overlap_px": int((region & (label if kind == "pred" else pred)).sum()),
                "distance_to_other_px": float(d_other[region].min()),
            }
            if channels:
                for wavelength, values in channels.items():
                    obj[f"z_{wavelength}"] = float(values[region].mean())
            objects.append(obj)
    return record, objects


# ---------------------------------------------------------------------------
# Aggregation and statistics


def week_of(sample_id: str) -> str:
    """Calendar week of a sample id 'YYYY_MM_DD__...' (bootstrap cluster)."""
    year, week, _ = pd.Timestamp(sample_id[:10].replace("_", "-")).isocalendar()
    return f"{year}-W{week:02d}"


def bootstrap_mean(
    values: np.ndarray, groups: np.ndarray | None = None, n: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap interval.

    Without ``groups``, images are resampled independently. With ``groups``
    (e.g. calendar weeks), whole groups are resampled: consecutive daily
    images show the same features rotating across the disk, so treating them
    as independent would make the interval too narrow.
    """
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    values = values[finite]
    if len(values) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    if groups is None:
        means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    else:
        codes, _ = pd.factorize(np.asarray(groups)[finite])
        sums = np.bincount(codes, weights=values)
        counts = np.bincount(codes).astype(np.float64)
        picks = rng.integers(0, len(sums), (n, len(sums)))
        means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: pd.Series, b: pd.Series, n: int = 1000, seed: int = 0, by_week: bool = True
) -> dict[str, float]:
    """Mean of a - b over shared sample ids, with a 95% (week-cluster) bootstrap interval.

    Pairing on the same images removes the image-to-image variance that
    dominates unpaired intervals, so smaller real differences become visible.
    """
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    groups = np.array([week_of(s) for s in joined.index]) if by_week and len(joined) else None
    mean, lo, hi = bootstrap_mean((joined["a"] - joined["b"]).to_numpy(), groups, n=n,
                                  seed=seed)
    return {"n": len(joined), "mean_diff": mean, "lo": lo, "hi": hi,
            "fraction_a_better": float((joined["a"] > joined["b"]).mean()) if len(joined) else
            float("nan")}


def size_bin_label(area_arcsec2: float) -> str:
    edges = SIZE_BINS_ARCSEC2
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= area_arcsec2 < hi:
            return f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}"
    return "nan"


def object_tables(objects: pd.DataFrame) -> dict:
    """Object recall (label side) and precision (prediction side) by size bin."""
    out: dict = {}
    for kind, name in (("label", "recall"), ("pred", "precision")):
        rows = objects[objects["kind"] == kind]
        bins = {}
        for key, group in rows.groupby(rows["area_arcsec2"].map(size_bin_label), sort=False):
            bins[key] = {"n": int(len(group)), "matched": int(group["matched"].sum()),
                         name: float(group["matched"].mean())}
        order = [size_bin_label(e) for e in SIZE_BINS_ARCSEC2[:-1]]
        out[name] = {k: bins[k] for k in order if k in bins}
    return out


def object_summary(objects: pd.DataFrame, feature: str) -> dict:
    """Object recall and precision overall and above the SPoCA minimum size."""
    minimum = SPOCA_MIN_AREA_ARCSEC2.get(feature, 0.0)
    out = {}
    for label, subset in (("all", objects),
                          ("above_spoca_min", objects[objects["area_arcsec2"] >= minimum])):
        lab = subset[subset["kind"] == "label"]
        pred = subset[subset["kind"] == "pred"]
        out[label] = {
            "label_objects": int(len(lab)), "pred_objects": int(len(pred)),
            "recall": float(lab["matched"].mean()) if len(lab) else float("nan"),
            "precision": float(pred["matched"].mean()) if len(pred) else float("nan"),
        }
    return out


def error_decomposition(per_image: pd.DataFrame, taus: tuple[float, ...]) -> dict:
    """Share of all FP+FN pixels in each category, pooled over images, per tau."""
    out = {}
    for tau in taus:
        key = f"{tau:g}"
        columns = [f"{side}_{kind}@{key}" for side in ("fp", "fn")
                   for kind in ("object", "boundary", "other")]
        totals = per_image[columns].sum()
        total = totals.sum()
        out[key] = {c.split("@")[0]: float(totals[c] / total) if total else float("nan")
                    for c in columns}
    return out


def summarize_feature(per_image: pd.DataFrame, objects: pd.DataFrame, feature: str,
                      taus: tuple[float, ...] = DEFAULT_TAUS) -> dict:
    """Aggregate per-image records (images with an empty union skipped, as in metrics.py)."""
    scored = per_image[(per_image["tp"] + per_image["fp"] + per_image["fn"]) > 0]
    groups = (np.array([week_of(s) for s in scored["sample_id"]])
              if "sample_id" in scored else None)
    mean, lo, hi = bootstrap_mean(scored["iou"].to_numpy(), groups)
    _, ilo, ihi = bootstrap_mean(scored["iou"].to_numpy())
    out = {
        "images": int(len(scored)),
        "weeks": int(len(set(groups))) if groups is not None else None,
        "iou": mean, "iou_ci95": [lo, hi], "iou_ci95_independent_images": [ilo, ihi],
        "dice": float(scored["dice"].mean()),
        "precision_px": _ratio(scored["tp"].sum(), scored["tp"].sum() + scored["fp"].sum()),
        "recall_px": _ratio(scored["tp"].sum(), scored["tp"].sum() + scored["fn"].sum()),
        "hd95_px_median": float(scored["hd95_px"].median()),
        "assd_px_median": float(scored["assd_px"].median()),
    }
    for metric in ("band_iou", "surface_dice", "boundary_iou"):
        out[metric] = {}
        for tau in taus:
            values = scored[f"{metric}@{tau:g}"].to_numpy()
            m, low, high = bootstrap_mean(values, groups)
            out[metric][f"{tau:g}"] = {"mean": m, "ci95": [low, high]}
    out["error_decomposition"] = error_decomposition(scored, taus)
    out["objects"] = object_summary(objects, feature)
    out["objects_by_size"] = object_tables(objects)
    return out


def plateau_noise(history_csv: str | Path, features: list[str], window: int = 30) -> dict:
    """How noisy the validation score is once training has plateaued.

    - std over the last ``window`` epochs of the raw per-epoch validation IoU:
      differences between runs smaller than this are within training noise.
    - selection optimism: the raw score at the best epoch minus the smoothed
      score there; best.pt is chosen as a maximum of a noisy series, so its
      validation score is biased upwards by about this much.
    """
    history = pd.read_csv(history_csv)
    # the selection score: val_mean_iou, val_mean_relaxed_f1 for runs selected on it, or
    # val_mean_score for runs selected on each feature's own metric
    score = next(c for c in ("val_mean_iou", "val_mean_relaxed_f1", "val_mean_score")
                 if c in history)
    out: dict = {"epochs": int(len(history)), "selection_score": score}
    tail = history.tail(window)
    best = int(history[score].idxmax())
    out[f"{score}_std_last"] = float(tail[score].std())
    out["best_epoch"] = int(history.loc[best, "epoch"])
    out["best_raw"] = float(history.loc[best, score])
    out["smoothed_at_best"] = float(history.loc[best, f"{score}_smoothed"])
    out["selection_optimism"] = out["best_raw"] - out["smoothed_at_best"]
    for feature in features:
        column = f"val_iou_{feature}"
        if column in history:
            out[f"val_iou_std_last_{feature}"] = float(tail[column].std())
    return out
