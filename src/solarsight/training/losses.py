"""Segmentation loss functions."""

import torch
import torch.nn.functional as F


def bce_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    smooth: float = 1.0,
) -> torch.Tensor:
    """BCE + Dice over (N, F, H, W) logits, optionally masked.

    ``loss_mask`` (same shape, 0/1) selects the pixels that count. A feature
    whose mask is empty for a sample (no label for that feature) contributes
    nothing: BCE is averaged over masked pixels, and Dice is averaged over the
    (sample, feature) pairs that have any masked pixel. Without a mask this is
    plain BCE + Dice over all pixels.

    The Dice term is the Dice semimetric loss DML1 of Wang et al. (2023, "Dice Semimetric
    Losses: Optimizing the Dice Score with Soft Labels", MICCAI), with additive smoothing:
    1 - (|p| + |t| - |p - t| + s) / (|p| + |t| + s), L1 norms. For 0/1 targets it equals
    the usual soft Dice 1 - (2<p, t> + s) / (|p| + |t| + s) exactly (their Theorem 2.2), so
    hard-label training is unchanged. Unlike soft Dice, it is minimised at p = t for soft
    targets (e.g. the fraction of annotators marking a pixel); soft Dice instead drives
    predictions toward 0/1 (for t = 0.5 its minimum is at p = 1).
    """
    if loss_mask is None:
        loss_mask = torch.ones_like(targets)
    loss_mask = loss_mask.to(logits.dtype)
    targets = targets.to(logits.dtype)

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    labelled = loss_mask.sum()
    if labelled == 0:
        return logits.sum() * 0.0  # keeps the graph; no labelled pixels in this batch
    bce = (bce * loss_mask).sum() / labelled

    probabilities = torch.sigmoid(logits) * loss_mask
    masked_targets = targets * loss_mask
    total = probabilities.sum(dim=(2, 3)) + masked_targets.sum(dim=(2, 3))
    difference = (probabilities - masked_targets).abs().sum(dim=(2, 3))
    dice = (total - difference + smooth) / (total + smooth)
    present = loss_mask.sum(dim=(2, 3)) > 0
    dice_loss = (1 - dice)[present].mean()
    return bce + dice_loss
