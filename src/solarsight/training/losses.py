"""Segmentation loss functions."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from solarsight.config import LossWeighting, RegionLoss


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    *,
    region: RegionLoss | Sequence[RegionLoss] = "dice",
    weighting: LossWeighting = "pixels",
    tolerance_px: int = 1,
    cldice_iterations: int = 5,
    cldice_weight: float = 0.5,
    smooth: float = 1.0,
) -> torch.Tensor:
    """BCE + a region term over (N, F, H, W) logits, optionally masked.

    ``loss_mask`` (same shape, 0/1) selects the pixels that count. A feature whose mask is
    empty for a sample (no label for that feature) contributes nothing. Without a mask every
    pixel counts.

    ``region``, one kind for all outputs or one per output:

    - ``"dice"``: the Dice semimetric loss DML1 of Wang et al. (2023, "Dice Semimetric Losses:
      Optimizing the Dice Score with Soft Labels", MICCAI), with additive smoothing:
      1 - (|p| + |t| - |p - t| + s) / (|p| + |t| + s), L1 norms. For 0/1 targets it equals
      the usual soft Dice 1 - (2<p, t> + s) / (|p| + |t| + s) exactly (their Theorem 2.2), so
      hard-label training is unchanged. Unlike soft Dice, it is minimised at p = t for soft
      targets (e.g. the fraction of annotators marking a pixel); soft Dice instead drives
      predictions toward 0/1 (for t = 0.5 its minimum is at p = 1).
    - ``"tolerant_dice"``: a soft version of the boundary-tolerant F1 (``relaxed_f1``) for
      thin features. Precision is the share of predicted mass within ``tolerance_px`` (a square
      (2k+1)^2 neighbourhood, as in ``metrics._dilate``) of the target, recall the share of
      target mass within that distance of the prediction:
      P = (<p, D(t)> + s) / (|p| + s), R = (<t, D(p)> + s) / (|t| + s), loss 1 - 2PR / (P + R),
      with D a max-pool dilation. A prediction one pixel to the side of a thin label costs
      nothing, where Dice counts it as a complete miss.
    - ``"cldice"``: (1 - w) x DML1 + w x clDice (Shit et al. 2021, "clDice - a Novel Topology-
      Preserving Loss Function for Tubular Structure Segmentation", CVPR), w =
      ``cldice_weight``. clDice is an F1 between the soft skeleton of each mask and the other
      mask: it rewards getting each structure's centreline and continuity right rather than
      its exact width. ``cldice_iterations`` soft erosions must strip the widest structure to
      its centreline: at least its half-width in pixels.

    ``weighting``, how the outputs of a multi-output model share the loss:

    - ``"pixels"``: BCE averaged over all labelled pixels and the region term over all labelled
      (sample, output) pairs, so each output weighs as much as its share of the labels.
    - ``"outputs"``: each output's BCE and region term averaged on its own, then the outputs
      with labels in the batch averaged, so each counts equally however few labels it has.

    The two are the same for one output.
    """
    if loss_mask is None:
        loss_mask = torch.ones_like(targets)
    loss_mask = loss_mask.to(logits.dtype)
    targets = targets.to(logits.dtype)
    n_features = logits.shape[1]
    kinds = [region] * n_features if isinstance(region, str) else list(region)
    if len(kinds) != n_features:
        raise ValueError(f"{len(kinds)} region losses for {n_features} outputs")

    labelled = loss_mask.sum(dim=(0, 2, 3))  # per output
    if labelled.sum() == 0:
        return logits.sum() * 0.0  # keeps the graph; no labelled pixels in this batch
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * loss_mask

    probabilities = torch.sigmoid(logits) * loss_mask
    masked_targets = targets * loss_mask
    terms = torch.zeros(logits.shape[:2], dtype=logits.dtype, device=logits.device)
    for kind in dict.fromkeys(kinds):
        index = [f for f, k in enumerate(kinds) if k == kind]
        p, t = probabilities[:, index], masked_targets[:, index]
        if kind == "dice":
            term = _dice_loss(p, t, smooth)
        elif kind == "tolerant_dice":
            term = _tolerant_dice_loss(p, t, tolerance_px, smooth)
        elif kind == "cldice":
            term = ((1 - cldice_weight) * _dice_loss(p, t, smooth)
                    + cldice_weight * _cldice_loss(p, t, cldice_iterations, smooth))
        else:
            raise ValueError(f"unknown region loss {kind!r}")
        terms[:, index] = term
    present = loss_mask.sum(dim=(2, 3)) > 0  # (N, F)

    if weighting == "pixels":
        return bce.sum() / labelled.sum() + terms[present].mean()
    if weighting == "outputs":
        has_labels = labelled > 0
        per_output_bce = bce.sum(dim=(0, 2, 3))[has_labels] / labelled[has_labels]
        per_output_region = ((terms * present).sum(dim=0)[has_labels]
                             / present.sum(dim=0)[has_labels])
        return (per_output_bce + per_output_region).mean()
    raise ValueError(f"unknown loss weighting {weighting!r}")


def bce_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    smooth: float = 1.0,
) -> torch.Tensor:
    """BCE + DML1 Dice, weighted by labelled pixels: ``segmentation_loss``'s defaults, the loss
    of every run trained before 2026-12-04."""
    return segmentation_loss(logits, targets, loss_mask, smooth=smooth)


def _dice_loss(p: torch.Tensor, t: torch.Tensor, smooth: float) -> torch.Tensor:
    """DML1 per (sample, output): (N, F)."""
    total = p.sum(dim=(2, 3)) + t.sum(dim=(2, 3))
    difference = (p - t).abs().sum(dim=(2, 3))
    return 1 - (total - difference + smooth) / (total + smooth)


def _dilate(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Grey-level dilation with a (2r+1)^2 square, per (sample, output)."""
    return F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)


def _f1_loss(precision: torch.Tensor, recall: torch.Tensor) -> torch.Tensor:
    return 1 - 2 * precision * recall / (precision + recall)


def _tolerant_dice_loss(p: torch.Tensor, t: torch.Tensor, radius: int,
                        smooth: float) -> torch.Tensor:
    precision = (((p * _dilate(t, radius)).sum(dim=(2, 3)) + smooth)
                 / (p.sum(dim=(2, 3)) + smooth))
    recall = (((t * _dilate(p, radius)).sum(dim=(2, 3)) + smooth)
              / (t.sum(dim=(2, 3)) + smooth))
    return _f1_loss(precision, recall)


def _soft_erode(x: torch.Tensor) -> torch.Tensor:
    # Min over a plus-shaped neighbourhood, as in Shit et al.'s reference code.
    vertical = -F.max_pool2d(-x, kernel_size=(3, 1), stride=1, padding=(1, 0))
    horizontal = -F.max_pool2d(-x, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.minimum(vertical, horizontal)


def _soft_open(x: torch.Tensor) -> torch.Tensor:
    return _dilate(_soft_erode(x), 1)


def soft_skeleton(x: torch.Tensor, iterations: int) -> torch.Tensor:
    """Soft morphological skeleton (Shit et al. 2021, Algorithm 1): what each successive
    erosion removes that an opening would not restore."""
    skeleton = F.relu(x - _soft_open(x))
    for _ in range(iterations):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_open(x))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def _cldice_loss(p: torch.Tensor, t: torch.Tensor, iterations: int,
                 smooth: float) -> torch.Tensor:
    skeleton_p, skeleton_t = soft_skeleton(p, iterations), soft_skeleton(t, iterations)
    # Topology precision: how much of the predicted centreline lies on the target; topology
    # sensitivity: how much of the target centreline the prediction covers.
    precision = (((skeleton_p * t).sum(dim=(2, 3)) + smooth)
                 / (skeleton_p.sum(dim=(2, 3)) + smooth))
    sensitivity = (((skeleton_t * p).sum(dim=(2, 3)) + smooth)
                   / (skeleton_t.sum(dim=(2, 3)) + smooth))
    return _f1_loss(precision, sensitivity)
