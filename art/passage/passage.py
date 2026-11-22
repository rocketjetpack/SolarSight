"""The Narrows: one day's passage through the U-Net, one activation to one pixel.

Shared by the sketches and the film renderer. The rule (brief.md): at each of the twelve
stages, lay out every map the network holds in a near-square grid, one activation to one
pixel, brighter is more active; the canvas is only as large as what the network holds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from solarsight.art import tone
from solarsight.preprocessing.geometry import disk_mask

ENCODER = ["input", "stem", "layer1", "layer2", "layer3", "layer4"]
DECODER = ["decoder1", "decoder2", "decoder3", "decoder4", "decoder5"]
STAGES = ENCODER + DECODER + ["logits"]


@dataclass
class Stage:
    name: str
    act: np.ndarray  # (C, h, w) float32, exactly as the network computed it

    @property
    def signed(self) -> bool:
        return bool(self.act.min() < 0)


def stages_from_trace(trace) -> list[Stage]:
    out = [Stage(n, t[0].float().cpu().numpy()) for n, t in zip(ENCODER, trace.encoder)]
    out += [Stage(n, t[0].float().cpu().numpy()) for n, t in zip(DECODER, trace.decoder)]
    out.append(Stage("logits", trace.logits[0].float().cpu().numpy()))
    return out


# --- channel order ----------------------------------------------------------------------

def spectral_order(act: np.ndarray, region: np.ndarray | None = None) -> np.ndarray:
    """Order channels so that similar maps sit next to each other.

    Fiedler vector of the graph whose edge weights are the positive correlations between
    channel maps (spectral seriation), computed over ``region`` (e.g. the disk) if given.
    Flat maps (no variance) go to the end in index order.
    """
    c = act.shape[0]
    x = act.reshape(c, -1).astype(np.float64)
    if region is not None:
        x = x[:, np.asarray(region, bool).ravel()]
    std = x.std(1)
    live = np.flatnonzero(std > 1e-9)
    flat = np.flatnonzero(std <= 1e-9)
    if len(live) < 3:
        return np.arange(c)
    z = (x[live] - x[live].mean(1, keepdims=True)) / std[live, None]
    r = (z @ z.T) / z.shape[1]
    w = np.clip(r, 0.0, None)
    np.fill_diagonal(w, 0.0)
    lap = np.diag(w.sum(1)) - w
    _, vecs = np.linalg.eigh(lap)
    fiedler = vecs[:, 1]
    # Deterministic sign: the most active channel comes first.
    if fiedler[np.argmax(x[live].mean(1))] > 0:
        fiedler = -fiedler
    return np.concatenate([live[np.argsort(fiedler, kind="stable")], flat])


def grid_shape(c: int, aspect: float = 1.0) -> tuple[int, int]:
    """(rows, cols) of a near-square grid holding c tiles."""
    cols = int(np.ceil(np.sqrt(c * aspect)))
    rows = int(np.ceil(c / cols))
    return rows, cols


def serpentine(rows: int, cols: int) -> list[tuple[int, int]]:
    """Grid cells in boustrophedon order, so consecutive tiles stay adjacent across rows."""
    cells = []
    for r in range(rows):
        cs = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        cells += [(r, q) for q in cs]
    return cells


def disk_order(act: np.ndarray, max_radius: float = 0.98) -> np.ndarray:
    """``spectral_order`` over on-disk pixels: neighbours share what they see in the Sun."""
    return spectral_order(act, disk_mask(act.shape[-1], max_radius))


# --- tone -----------------------------------------------------------------------------------

def tone_stage(stage: Stage, softening: float = 0.05, high: float = 99.7,
               per_channel: bool = False) -> tuple[np.ndarray, dict]:
    """(C, h, w) in [0, 1] plus the parameters used.

    ReLU stages (no negatives): asinh with 0 kept at 0, one limit for the whole stage, so
    sparsity and relative strength within the stage stay true. Signed stages (input z-scores,
    logits): linear percentile clip over the stage.
    """
    a = stage.act
    if per_channel:
        out = np.empty_like(a)
        for k in range(a.shape[0]):
            ch = a[k]
            if ch.max() - ch.min() < 1e-9:
                out[k] = 0.5
                continue
            if stage.signed:
                out[k] = tone.percentile_clip(ch, 0.5, 99.5).image
            else:
                out[k] = tone.asinh_stretch(ch, softening=softening, low=0, high=high).image
        return out, {"step": "per_channel", "softening": softening, "high": high}
    if stage.signed:
        t = tone.percentile_clip(a, 0.5, 99.5)
    else:
        t = tone.asinh_stretch(a, softening=softening, low=0, high=high)
    return t.image.reshape(a.shape), t.params[0]


# --- layout -----------------------------------------------------------------------------------

@dataclass
class Mosaic:
    image: np.ndarray  # (H, W) in [0, 1]; gutters and empty cells hold `gutter`
    rows: int
    cols: int
    tile: tuple[int, int]
    gap: int
    order: np.ndarray


def mosaic(toned: np.ndarray, order: np.ndarray | None = None, gap: int = 1,
           gutter: float = 0.0, aspect: float = 1.0) -> Mosaic:
    """Tile every map at 1:1 in a near-square serpentine grid."""
    c, h, w = toned.shape
    order = np.arange(c) if order is None else np.asarray(order)
    rows, cols = grid_shape(c, aspect)
    H, W = rows * (h + gap) - gap, cols * (w + gap) - gap
    img = np.full((H, W), gutter, np.float32)
    for k, (r, q) in zip(range(c), serpentine(rows, cols)):
        y, x = r * (h + gap), q * (w + gap)
        img[y:y + h, x:x + w] = toned[order[k]]
    return Mosaic(img, rows, cols, (h, w), gap, order)


def centre_on(canvas_hw: tuple[int, int], img: np.ndarray, background: float = 0.0) -> np.ndarray:
    """Place an (H, W[, 3]) image at the centre of a canvas at 1:1 (integer offsets)."""
    H, W = canvas_hw
    out = np.full((H, W) + img.shape[2:], background, np.float32)
    h, w = img.shape[:2]
    if h > H or w > W:
        raise ValueError(f"{img.shape[:2]} does not fit {canvas_hw} at 1:1")
    y0, x0 = (H - h) // 2, (W - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out
