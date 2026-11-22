"""Look inside a trained U-Net: activations, filters, attributions, receptive fields.

Used by scripts/export_unet_explainer.py to build the interactive explainer, and
usable directly in a notebook:

    run = load_run("runs/unet_7ch_scratch", device="cuda")
    trace = capture(run.model, item["image"])
    trace.encoder[2].shape          # (1, 64, 128, 128): layer1 output
    trace.logits                    # identical to run.model(image[None])

The model is smp's U-Net. ``model.encoder(x)`` returns the input followed by
the five encoder stages (stem, layer1-4). ``model.decoder(features)`` drops the
input, starts from the deepest stage, and in each of its five blocks upsamples,
concatenates the encoder stage of the same size (the skip connection), and
applies two 3x3 conv-BN-ReLU layers. ``model.segmentation_head`` is one 3x3 conv
to the logits.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from solarsight.preprocessing.geometry import radius_grid

ENCODER_STAGE_NAMES = ("stem", "layer1", "layer2", "layer3", "layer4")


@dataclass
class Trace:
    encoder: list[torch.Tensor]  # [input, stem, layer1, layer2, layer3, layer4]
    decoder: list[torch.Tensor]  # outputs of decoder blocks 1-5 (deep to shallow)
    logits: torch.Tensor  # (1, F, H, W)


@torch.no_grad()
def capture(model: nn.Module, image: torch.Tensor) -> Trace:
    """Run ``model`` on one (C, H, W) image in float32, keeping every stage output."""
    model.eval()
    device = next(model.parameters()).device
    x = image[None].to(device, torch.float32)
    decoder_outputs: list[torch.Tensor] = []
    hooks = [block.register_forward_hook(lambda _m, _i, out: decoder_outputs.append(out))
             for block in model.decoder.blocks]
    try:
        features = model.encoder(x)
        logits = model.segmentation_head(model.decoder(features))
    finally:
        for hook in hooks:
            hook.remove()
    return Trace(encoder=list(features), decoder=decoder_outputs, logits=logits)


@torch.no_grad()
def logits_with_coarse_skips(model: nn.Module, trace: Trace) -> torch.Tensor:
    """Logits when every skip connection is blurred to the bottleneck's resolution.

    Each skip feature map is average-pooled to the size of the deepest stage
    (16 x 16 at 512 px) and bilinearly upsampled back. Channel means and the
    large-scale pattern survive; only the fine spatial detail the skips carry is
    removed. (Zeroing the skips instead would hand the decoder's BatchNorm
    inputs it never saw and collapse the output, which says nothing about
    skips.) Still an intervention the network wasn't trained for, so read it as
    "how much boundary detail arrives through the skips", not as what a
    skip-less network would learn.
    """
    coarse = trace.encoder[-1].shape[-2:]
    features = [trace.encoder[0]]
    for f in trace.encoder[1:-1]:
        pooled = nn.functional.adaptive_avg_pool2d(f, coarse)
        features.append(nn.functional.interpolate(pooled, size=f.shape[-2:], mode="bilinear",
                                                  align_corners=False))
    features.append(trace.encoder[-1])
    return model.segmentation_head(model.decoder(features))


def top_channels(activation: torch.Tensor, k: int = 16, max_radius: float = 1.0) -> list[int]:
    """Indices of the ``k`` channels with the largest spatial std over the disk.

    ``activation`` is (C, h, w) on the canonical grid; ranking by variation over
    the disk favours maps that respond to features rather than constant ones.
    """
    size = activation.shape[-1]
    disk = torch.from_numpy(radius_grid(size) <= max_radius).to(activation.device)
    std = activation[:, disk].float().std(dim=1)
    return torch.argsort(std, descending=True)[:k].tolist()


def stage_stats(activation: torch.Tensor, max_radius: float = 1.0) -> dict[str, float]:
    """Sparsity and scale of a (C, h, w) post-ReLU activation over the disk."""
    size = activation.shape[-1]
    disk = torch.from_numpy(radius_grid(size) <= max_radius).to(activation.device)
    values = activation[:, disk].float()
    per_channel_max = values.amax(dim=1)
    return {
        "channels": int(activation.shape[0]),
        "size": int(size),
        "zero_fraction": float((values == 0).float().mean()),
        "dead_channels": int((per_channel_max == 0).sum()),
        "mean": float(values.mean()),
    }


def first_layer_filters(model: nn.Module) -> np.ndarray:
    """Weights of the first convolution, (64, in_channels, 7, 7)."""
    return model.encoder.conv1.weight.detach().float().cpu().numpy()


def receptive_fields(encoder: nn.Module) -> list[dict[str, int]]:
    """Theoretical receptive field (input pixels) and stride of each ResNet stage.

    Follows the main path only (conv1, maxpool, then the two 3x3 convs of each
    BasicBlock); the 1x1 shortcut convs don't widen it.
    """
    rf, jump = 1, 1

    def add(kernel: int, stride: int):
        nonlocal rf, jump
        rf += (kernel - 1) * jump
        jump *= stride

    out = []
    add(encoder.conv1.kernel_size[0], encoder.conv1.stride[0])
    out.append({"stage": "stem", "receptive_field_px": rf, "stride_px": jump})
    pool = encoder.maxpool
    add(pool.kernel_size if isinstance(pool.kernel_size, int) else pool.kernel_size[0],
        pool.stride if isinstance(pool.stride, int) else pool.stride[0])
    for i in range(1, 5):
        for block in getattr(encoder, f"layer{i}"):
            for conv in (block.conv1, block.conv2):
                add(conv.kernel_size[0], conv.stride[0])
        out.append({"stage": f"layer{i}", "receptive_field_px": rf, "stride_px": jump})
    return out


def input_attribution(model: nn.Module, image: torch.Tensor, feature: int,
                      region: torch.Tensor) -> np.ndarray:
    """Gradient x input of the summed ``feature`` logit over ``region`` (H, W bool).

    Returns (C, H, W): how much each input pixel of each channel pushes the
    model's score for this feature up (positive) or down (negative), to first
    order. ``region`` is usually the predicted mask, so the map answers "what
    made the model call these pixels a coronal hole".
    """
    model.eval()
    device = next(model.parameters()).device
    x = image[None].to(device, torch.float32).requires_grad_(True)
    logits = model(x)
    objective = (logits[0, feature] * region.to(device).float()).sum()
    (grad,) = torch.autograd.grad(objective, x)
    return (grad * x)[0].detach().cpu().numpy()


def effective_receptive_field(model: nn.Module, image: torch.Tensor, feature: int,
                              point: tuple[int, int]) -> np.ndarray:
    """|d logit(point) / d input| summed over channels, (H, W).

    The theoretical receptive field of a deep U-Net covers the whole image; the
    effective one (Luo et al. 2016) shows which pixels actually influence a
    given output pixel, and it is usually far more concentrated.
    """
    model.eval()
    device = next(model.parameters()).device
    x = image[None].to(device, torch.float32).requires_grad_(True)
    logits = model(x)
    row, col = point
    (grad,) = torch.autograd.grad(logits[0, feature, row, col], x)
    return grad[0].abs().sum(dim=0).cpu().numpy()


def parameter_counts(model: nn.Module) -> dict[str, int]:
    """Parameters per stage, keyed like the explainer's stages."""
    enc = model.encoder
    counts = {
        "stem": sum(p.numel() for m in (enc.conv1, enc.bn1) for p in m.parameters()),
        **{f"layer{i}": sum(p.numel() for p in getattr(enc, f"layer{i}").parameters())
           for i in range(1, 5)},
        **{f"decoder{i + 1}": sum(p.numel() for p in block.parameters())
           for i, block in enumerate(model.decoder.blocks)},
        "head": sum(p.numel() for p in model.segmentation_head.parameters()),
    }
    return counts
