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


# segmentation_loss: weighting and the tolerant-Dice and clDice region terms.

from solarsight.training.losses import segmentation_loss, soft_skeleton  # noqa: E402

HARD = 30.0  # logit of a confident prediction: sigmoid(30) = 1 - 1e-13


def _region_term(logits, targets, mask=None, **options):
    mask = torch.ones_like(targets) if mask is None else mask
    bce = (torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
           * mask).sum() / mask.sum()
    return float(segmentation_loss(logits, targets, mask, **options) - bce)


def _line(width=64, row=32, thickness=1, shift=0):
    image = torch.zeros(1, 1, width, width)
    image[..., row + shift : row + shift + thickness, 8:56] = 1
    return image


def test_defaults_are_the_loss_every_earlier_run_trained_with():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 16, 16)
    targets = torch.rand(2, 3, 16, 16)
    mask = (torch.rand(2, 3, 16, 16) > 0.3).float()
    mask[1, 2] = 0
    expected = bce_dice_loss(logits, targets, mask)
    assert torch.isclose(segmentation_loss(logits, targets, mask), expected)
    assert torch.isclose(segmentation_loss(logits, targets, mask, region=["dice"] * 3), expected)


def test_output_weighting_counts_each_output_equally():
    torch.manual_seed(0)
    logits = torch.randn(4, 2, 16, 16)
    targets = (torch.rand(4, 2, 16, 16) > 0.7).float()
    mask = torch.ones_like(targets)
    mask[1:, 1] = 0  # output 1 is labelled on one sample of four
    per_output = [segmentation_loss(logits[:, f : f + 1], targets[:, f : f + 1],
                                    mask[:, f : f + 1]) for f in range(2)]
    equal = segmentation_loss(logits, targets, mask, weighting="outputs")
    assert torch.isclose(equal, (per_output[0] + per_output[1]) / 2)
    # by labels, output 0 has 4 of the 5 labelled (sample, output) pairs and pixels
    assert not torch.isclose(equal, segmentation_loss(logits, targets, mask))


def test_output_weighting_skips_outputs_without_labels_in_the_batch():
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 8, 8)
    targets = (torch.rand(2, 2, 8, 8) > 0.5).float()
    mask = torch.ones_like(targets)
    mask[:, 1] = 0
    assert torch.isclose(segmentation_loss(logits, targets, mask, weighting="outputs"),
                         segmentation_loss(logits[:, :1], targets[:, :1], mask[:, :1]))


def test_weightings_agree_for_a_single_output():
    torch.manual_seed(0)
    logits = torch.randn(3, 1, 16, 16)
    targets = (torch.rand(3, 1, 16, 16) > 0.7).float()
    mask = (torch.rand(3, 1, 16, 16) > 0.2).float()
    for region in ("dice", "tolerant_dice", "cldice"):
        assert torch.isclose(
            segmentation_loss(logits, targets, mask, region=region),
            segmentation_loss(logits, targets, mask, region=region, weighting="outputs"))


def test_tolerant_dice_forgives_a_one_pixel_offset_but_not_two():
    target = _line()
    one_off = (_line(shift=1) * 2 - 1) * HARD
    two_off = (_line(shift=2) * 2 - 1) * HARD
    assert _region_term(one_off, target, region="dice") == pytest.approx(1.0, abs=0.03)
    assert _region_term(one_off, target, region="tolerant_dice") == pytest.approx(0.0, abs=0.03)
    assert _region_term(two_off, target, region="tolerant_dice") == pytest.approx(1.0, abs=0.03)
    assert _region_term(two_off, target, region="tolerant_dice",
                        tolerance_px=2) == pytest.approx(0.0, abs=0.03)


def test_tolerant_dice_still_penalises_missing_and_spurious_structures():
    target = _line()
    nothing = torch.full_like(target, -HARD)
    assert _region_term(nothing, target, region="tolerant_dice") > 0.95
    spurious = (_line(row=10) * 2 - 1) * HARD
    assert _region_term(spurious, torch.zeros_like(target), region="tolerant_dice") > 0.95
    # empty prediction of an empty target: nothing to lose
    assert _region_term(nothing, torch.zeros_like(target),
                        region="tolerant_dice") == pytest.approx(0.0, abs=1e-6)


def test_soft_skeleton_of_a_bar_is_its_centreline():
    bar = _line(row=30, thickness=5)  # rows 30-34
    skeleton = soft_skeleton(bar, iterations=5)[0, 0]
    assert skeleton[32, 12:52].min() > 0.99  # the centre row, away from the bar's ends
    assert skeleton[30].max() < 0.01 and skeleton[34].max() < 0.01
    assert skeleton[:28].max() == 0 and skeleton[37:].max() == 0


def test_cldice_ignores_width_errors_and_penalises_breaks():
    target = _line(row=30, thickness=3)
    exact = (target * 2 - 1) * HARD
    wide = (_line(row=29, thickness=5) * 2 - 1) * HARD  # one pixel too wide on each side
    broken = target.clone()
    broken[..., :, 28:36] = 0  # a gap in the middle
    broken = (broken * 2 - 1) * HARD

    def cl(logits):
        dice = _region_term(logits, target, region="dice")
        mixed = _region_term(logits, target, region="cldice", cldice_weight=0.5)
        return 2 * mixed - dice  # the clDice term alone

    assert cl(exact) == pytest.approx(0.0, abs=0.01)
    assert cl(wide) == pytest.approx(0.0, abs=0.01)
    assert _region_term(wide, target, region="dice") > 0.2  # Dice charges the extra width
    assert cl(broken) > 0.05


@pytest.mark.parametrize("region", ["tolerant_dice", "cldice"])
@pytest.mark.parametrize("weighting", ["pixels", "outputs"])
def test_unlabelled_outputs_get_no_gradient(region, weighting):
    torch.manual_seed(0)
    targets = (torch.rand(2, 2, 16, 16) > 0.7).float()
    mask = torch.zeros_like(targets)
    mask[:, 0] = 1
    logits = torch.randn(2, 2, 16, 16, requires_grad=True)
    loss = segmentation_loss(logits, targets, mask, region=region, weighting=weighting)
    loss.backward()
    assert torch.all(logits.grad[:, 1] == 0) and logits.grad[:, 0].abs().sum() > 0
    empty = segmentation_loss(logits, targets, torch.zeros_like(mask), region=region,
                              weighting=weighting)
    assert empty.item() == 0.0


def test_region_loss_per_output():
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 16, 16)
    targets = (torch.rand(2, 2, 16, 16) > 0.7).float()
    mixed = segmentation_loss(logits, targets, region=["dice", "cldice"], weighting="outputs")
    parts = [segmentation_loss(logits[:, :1], targets[:, :1], region="dice"),
             segmentation_loss(logits[:, 1:], targets[:, 1:], region="cldice")]
    assert torch.isclose(mixed, (parts[0] + parts[1]) / 2)
    with pytest.raises(ValueError, match="region losses"):
        segmentation_loss(logits, targets, region=["dice"])
