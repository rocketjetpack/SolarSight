"""Segmentation loss functions."""

import torch
import torch.nn.functional as F


def bce_dice_loss(logits, targets, smooth=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets)

    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * targets).sum(dim=(2, 3))
    denominator = probabilities.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))

    dice = (2 * intersection + smooth) / (denominator + smooth)
    return bce + (1 - dice.mean())
