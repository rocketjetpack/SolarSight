"""Segmentation metrics for partially labelled, multi-feature solar masks.

Per image and feature, true-positive, false-positive and false-negative pixel
counts are accumulated at several probability thresholds, inside the pixels
where the loss applies (the feature is labelled, on the disk, not an overlap of
two labels). Two regions are evaluated:

- ``disk``:    the whole solar disk (r <= 1 R_sun)
- ``central``: mu > 0.4, i.e. within ~0.92 R_sun of disk centre, where features
               aren't foreshortened by the limb (cf. Caplan et al. 2016)

Reported per feature and region:

- iou / dice:      mean over images (each labelled image counts equally)
- iou_pooled:      over all pixels of all images (large features weigh more)
- precision / recall (pooled): too much painted vs parts missed
- area_ratio:      median over images of predicted area / labelled area

Targets may be soft (fraction of annotators marking a pixel); a pixel counts as labelled
when at least half the annotators marked it (``target >= 0.5``).

With ``relaxed_tolerance_px`` set, boundary-tolerant scores are added (for thin features
whose outlines annotators disagree on by a pixel or two): a predicted pixel is correct if a
labelled pixel lies within the tolerance (square neighbourhood), a labelled pixel is found if
a predicted one does.

- relaxed_precision / relaxed_recall (pooled), relaxed_f1_pooled
- relaxed_f1:      mean over images of the per-image tolerant F1
"""

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from solarsight.preprocessing.geometry import mu_grid

REGIONS = ("disk", "central")
CENTRAL_MU = 0.4


@dataclass
class SegmentationMetrics:
    features: list[str]
    thresholds: list[float]
    relaxed_tolerance_px: int | None = None
    # One row per (image, feature, region): counts with shape (n_thresholds, 3) = tp, fp, fn,
    # and with a tolerance, "relaxed" (n_thresholds, 4) = predicted pixels near a label,
    # predicted pixels, labelled pixels near a prediction, labelled pixels.
    rows: list[dict] = field(default_factory=list)

    @torch.no_grad()
    def update(
        self,
        probabilities: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        sample_ids: list[str],
        years: list[int] | None = None,
    ) -> None:
        """Add a batch: (N, F, H, W) probabilities, targets (0/1 or soft) and loss mask."""
        size = probabilities.shape[-1]
        central = torch.from_numpy(mu_grid(size) > CENTRAL_MU).to(probabilities.device)
        thresholds = torch.tensor(self.thresholds, device=probabilities.device)
        predicted = probabilities[:, :, None] >= thresholds[None, None, :, None, None]
        target = targets[:, :, None] >= 0.5
        if self.relaxed_tolerance_px is not None:
            near_target = _dilate(target, self.relaxed_tolerance_px)
            near_predicted = _dilate(predicted, self.relaxed_tolerance_px)

        for region in REGIONS:
            mask = loss_mask > 0
            if region == "central":
                mask = mask & central
            m = mask[:, :, None]
            tp = (predicted & target & m).sum(dim=(-2, -1))
            fp = (predicted & ~target & m).sum(dim=(-2, -1))
            fn = (~predicted & target & m).sum(dim=(-2, -1))
            labelled = mask.sum(dim=(-2, -1)) > 0
            counts = torch.stack([tp, fp, fn], dim=-1).cpu().numpy()  # (N, F, T, 3)
            relaxed = None
            if self.relaxed_tolerance_px is not None:
                pm, tm = predicted & m, target & m  # (N, F, T, H, W), (N, F, 1, H, W)
                relaxed = torch.stack([
                    (pm & near_target).sum(dim=(-2, -1)), pm.sum(dim=(-2, -1)),
                    (tm & near_predicted).sum(dim=(-2, -1)),
                    tm.sum(dim=(-2, -1)).expand_as(tp),
                ], dim=-1).cpu().numpy()  # (N, F, T, 4)
            labelled = labelled.cpu().numpy()
            for n, sample_id in enumerate(sample_ids):
                for f, feature in enumerate(self.features):
                    if labelled[n, f]:
                        row = {
                            "sample_id": sample_id,
                            "year": None if years is None else int(years[n]),
                            "feature": feature,
                            "region": region,
                            "counts": counts[n, f].astype(np.int64),
                        }
                        if relaxed is not None:
                            row["relaxed"] = relaxed[n, f].astype(np.int64)
                        self.rows.append(row)

    def summary(
        self, threshold: float = 0.5, *, region: str = "disk", year: int | None = None
    ) -> dict[str, dict[str, float]]:
        """Metrics per feature at one threshold."""
        k = self._threshold_index(threshold)
        result = {}
        for feature in self.features:
            rows = [
                r for r in self.rows
                if r["feature"] == feature and r["region"] == region
                and (year is None or r["year"] == year)
            ]
            relaxed = None
            if self.relaxed_tolerance_px is not None:
                relaxed = np.array([r["relaxed"][k] for r in rows]).reshape(-1, 4)
            result[feature] = summarize_counts(
                np.array([r["counts"][k] for r in rows]).reshape(-1, 3), relaxed
            )
        return result

    def best_thresholds(
        self, region: str = "disk", key: str | dict[str, str] = "iou",
        groups: dict | None = None,
    ) -> dict[str, float]:
        """Per feature, the threshold with the highest ``key`` (default mean per-image IoU;
        a dict gives each feature its own metric).

        With several ``groups`` ({name: sample ids}, e.g. one per cache of a combined
        dataset), the score is the mean over the groups that label the feature, so each group
        counts equally whatever its size."""
        parts = [self]
        if groups is not None and len(groups) > 1:
            parts = [self.subset(ids) for ids in groups.values()]
        best = {}
        for feature in self.features:
            metric = key if isinstance(key, str) else key[feature]
            scores = []
            for t in self.thresholds:
                values = [p.summary(t, region=region)[feature][metric] for p in parts]
                values = [v for v in values if np.isfinite(v)]
                scores.append(float(np.mean(values)) if values else -1.0)
            best[feature] = float(self.thresholds[int(np.argmax(scores))])
        return best

    def years(self) -> list[int]:
        return sorted({r["year"] for r in self.rows if r["year"] is not None})

    def subset(self, sample_ids) -> "SegmentationMetrics":
        """The same metrics restricted to ``sample_ids`` (rows shared, not copied)."""
        keep = set(sample_ids)
        return SegmentationMetrics(self.features, self.thresholds, self.relaxed_tolerance_px,
                                   [r for r in self.rows if r["sample_id"] in keep])

    def _threshold_index(self, threshold: float) -> int:
        matches = [i for i, t in enumerate(self.thresholds) if abs(t - threshold) < 1e-9]
        if not matches:
            raise ValueError(f"threshold {threshold} was not evaluated ({self.thresholds})")
        return matches[0]


def tolerant_counts(pred: np.ndarray, label: np.ndarray, tolerance: int,
                    region: np.ndarray | None = None) -> np.ndarray:
    """Boundary-tolerant counts for two boolean masks (numpy, one image): predicted pixels
    within ``tolerance`` px (square neighbourhood) of a labelled one, predicted pixels,
    labelled pixels near a predicted one, labelled pixels; float64.

    Both masks are first restricted to ``region``, so only pixels inside it can be "near".
    (``SegmentationMetrics`` dilates the unrestricted masks instead: a prediction next to a
    label just outside the loss mask counts there.)"""
    import cv2

    p, t = (pred, label) if region is None else (pred & region, label & region)
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    near_t = cv2.dilate(t.astype(np.uint8), kernel).astype(bool)
    near_p = cv2.dilate(p.astype(np.uint8), kernel).astype(bool)
    return np.array([(p & near_t).sum(), p.sum(), (t & near_p).sum(), t.sum()], np.float64)


def tolerant_f1(counts: np.ndarray) -> dict[str, float]:
    """Precision, recall (NaN when that side is empty) and F1 (0 unless both are positive)
    from ``tolerant_counts`` (or their sum over images, for pooled scores)."""
    precision = counts[0] / counts[1] if counts[1] else np.nan
    recall = counts[2] / counts[3] if counts[3] else np.nan
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Binary dilation over the last two axes with a (2r+1)^2 square."""
    shape = mask.shape
    flat = mask.reshape(-1, 1, *shape[-2:]).float()
    out = F.max_pool2d(flat, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return out.reshape(shape) > 0


def _relaxed(relaxed: np.ndarray) -> dict[str, float]:
    nan = float("nan")
    if len(relaxed) == 0:
        return {"relaxed_precision": nan, "relaxed_recall": nan, "relaxed_f1": nan,
                "relaxed_f1_pooled": nan}
    r = relaxed.astype(np.float64)
    p_hit, p_all, t_hit, t_all = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec, rec = p_hit / p_all, t_hit / t_all
        f1 = np.where(p_all + t_all == 0, nan,
                      np.where(p_hit + t_hit == 0, 0.0, 2 * prec * rec / (prec + rec)))
    f1 = np.where(np.isnan(f1) & (p_all + t_all > 0), 0.0, f1)  # one side empty: F1 = 0
    P, R = p_hit.sum() / max(p_all.sum(), 1), t_hit.sum() / max(t_all.sum(), 1)
    return {
        "relaxed_precision": float(P) if p_all.sum() else nan,
        "relaxed_recall": float(R) if t_all.sum() else nan,
        "relaxed_f1": float(np.nanmean(f1)) if np.isfinite(f1).any() else nan,
        "relaxed_f1_pooled": float(2 * P * R / (P + R)) if P + R > 0 else nan,
    }


def summarize_counts(counts: np.ndarray, relaxed: np.ndarray | None = None) -> dict[str, float]:
    """Metrics from an (n_images, 3) array of tp, fp, fn counts, plus tolerant scores from
    an (n_images, 4) array when given."""
    nan = float("nan")
    extra = _relaxed(relaxed) if relaxed is not None else {}
    if len(counts) == 0:
        return {"images": 0, "iou": nan, "dice": nan, "iou_pooled": nan, "precision": nan,
                "recall": nan, "area_ratio": nan, **extra}
    counts = counts.astype(np.float64)
    tp, fp, fn = counts[:, 0], counts[:, 1], counts[:, 2]
    union = tp + fp + fn
    has_any = union > 0  # images with neither a label nor a prediction here are skipped
    iou = np.where(has_any, tp / np.where(has_any, union, 1), nan)
    dice = np.where(has_any, 2 * tp / np.where(has_any, 2 * tp + fp + fn, 1), nan)
    labelled_area = tp + fn
    ratio = np.where(labelled_area > 0, (tp + fp) / np.where(labelled_area > 0, labelled_area, 1),
                     nan)
    T, P, N = tp.sum(), fp.sum(), fn.sum()
    return {
        "images": int(has_any.sum()),
        "iou": float(np.nanmean(iou)) if has_any.any() else nan,
        "dice": float(np.nanmean(dice)) if has_any.any() else nan,
        "iou_pooled": float(T / (T + P + N)) if T + P + N > 0 else nan,
        "precision": float(T / (T + P)) if T + P > 0 else nan,
        "recall": float(T / (T + N)) if T + N > 0 else nan,
        "area_ratio": float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else nan,
        **extra,
    }
