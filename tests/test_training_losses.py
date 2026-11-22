import pytest
import torch

from solarsight.training.losses import bce_dice_loss


def test_unmasked_loss_matches_plain_definition():
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 8, 8)
    targets = (torch.rand(2, 2, 8, 8) > 0.5).float()
    assert torch.isclose(bce_dice_loss(logits, targets),
                         bce_dice_loss(logits, targets, torch.ones_like(targets)))


def test_masked_feature_does_not_contribute():
    torch.manual_seed(0)
    targets = (torch.rand(1, 2, 8, 8) > 0.5).float()
    mask = torch.zeros_like(targets)
    mask[:, 0] = 1  # only feature 0 is labelled
    logits = torch.randn(1, 2, 8, 8, requires_grad=True)
    loss = bce_dice_loss(logits, targets, mask)
    loss.backward()
    assert torch.all(logits.grad[:, 1] == 0) and logits.grad[:, 0].abs().sum() > 0
    # Changing predictions for the unlabelled feature leaves the loss unchanged.
    other = logits.detach().clone()
    other[:, 1] += 5
    assert torch.isclose(loss, bce_dice_loss(other, targets, mask))


def test_empty_mask_gives_zero_loss_with_gradient_graph():
    logits = torch.randn(1, 2, 4, 4, requires_grad=True)
    loss = bce_dice_loss(logits, torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 4))
    assert loss.item() == 0.0
    loss.backward()


def _old_soft_dice_term(logits, targets, smooth=1.0):
    p = torch.sigmoid(logits)
    inter = (p * targets).sum(dim=(2, 3))
    denom = p.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    return (1 - (2 * inter + smooth) / (denom + smooth)).mean()


def test_dice_term_equals_soft_dice_for_hard_targets():
    torch.manual_seed(0)
    logits = torch.randn(3, 2, 16, 16)
    targets = (torch.rand(3, 2, 16, 16) > 0.6).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    dice = bce_dice_loss(logits, targets) - bce
    assert torch.allclose(dice, _old_soft_dice_term(logits, targets), atol=1e-6)


def test_dice_term_is_minimised_at_a_soft_target():
    # Wang et al. 2023: soft Dice has its minimum at p = 1 for t = 0.5; DML1 at p = t.
    targets = torch.full((1, 1, 8, 8), 0.5)

    def dice_term(p):
        logits = torch.logit(torch.full_like(targets, p))
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        return float(bce_dice_loss(logits, targets, smooth=0.0) - bce)

    assert dice_term(0.5) < dice_term(0.8) and dice_term(0.5) < dice_term(0.2)
    assert dice_term(0.5) == pytest.approx(0.0, abs=1e-6)
    old = [float(_old_soft_dice_term(torch.logit(torch.full_like(targets, p)), targets, 0.0))
           for p in (0.5, 0.99)]
    assert old[1] < old[0]  # the old soft Dice prefers the confident prediction
