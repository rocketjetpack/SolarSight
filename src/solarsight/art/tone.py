"""Tone curves: float data -> float32 in [0, 1], each reporting the parameters it used.

Every function returns a ``Toned`` (image + params) so the honesty ledger can record the
exact transform (``studio.Ledger.record_toned``). Chain them with ``chain``.

Which curve for which unit (``sources``):

- ``relative_log`` data is already logarithmic: ``percentile_clip`` is a log stretch of
  the intensity. Add ``gamma`` to shape it.
- ``dn_per_s`` data is linear and heavy-tailed: use ``asinh_stretch`` (Lupton et al.
  2004), ``log_stretch`` or ``mgn``.

All curves here are tone *choices*. Their parameters change the look as much as a palette
does; record them, and never present one as "the true brightness".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Toned:
    image: np.ndarray  # float32 in [0, 1]
    params: list[dict] = field(default_factory=list)  # one entry per step, in order

    def then(self, step: Callable[..., Toned], **kwargs) -> Toned:
        """Apply another step to this image, keeping the parameter history."""
        nxt = step(self.image, **kwargs)
        return Toned(nxt.image, self.params + nxt.params)


def _mask(data: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    finite = np.isfinite(data)
    return finite if mask is None else (finite & mask)


def _limits(data, low, high, mask) -> tuple[float, float]:
    values = data[_mask(data, mask)]
    if values.size == 0:
        raise ValueError("no finite pixels inside the mask")
    lo, hi = np.percentile(values, [low, high])
    if not hi > lo:
        hi = lo + 1e-12
    return float(lo), float(hi)


def _unit(data, lo, hi) -> np.ndarray:
    x = (np.asarray(data, dtype=np.float64) - lo) / (hi - lo)
    return np.nan_to_num(np.clip(x, 0.0, 1.0), nan=0.0)


def percentile_clip(
    data: np.ndarray, low: float = 0.5, high: float = 99.5, mask: np.ndarray | None = None,
    *, limits: tuple[float, float] | None = None,
) -> Toned:
    """Linear map of [p_low, p_high] (percentiles over ``mask``) onto [0, 1], clipped.

    Pass ``limits`` (value_low, value_high) to use fixed limits instead, e.g. the same
    limits for every frame of a sequence so brightness doesn't pump.
    """
    lo, hi = limits if limits is not None else _limits(data, low, high, mask)
    params = {"step": "percentile_clip", "low_value": lo, "high_value": hi}
    if limits is None:
        params.update(low_percentile=low, high_percentile=high, masked=mask is not None)
    return Toned(_unit(data, lo, hi).astype(np.float32), [params])


def gamma(x01: np.ndarray, g: float = 1.0) -> Toned:
    """x ** (1 / g): g > 1 lifts shadows, g < 1 deepens them."""
    if g <= 0:
        raise ValueError("gamma must be positive")
    y = np.clip(x01, 0.0, 1.0) ** (1.0 / g)
    return Toned(y.astype(np.float32), [{"step": "gamma", "g": g}])


def invert(x01: np.ndarray) -> Toned:
    """1 - x. Inverted EUV reads as relief (Alan Friedman's chromosphere)."""
    return Toned((1.0 - np.clip(x01, 0, 1)).astype(np.float32), [{"step": "invert"}])


def log_stretch(
    data: np.ndarray, a: float = 1000.0, low: float = 0.5, high: float = 99.5,
    mask: np.ndarray | None = None,
) -> Toned:
    """log(1 + a x) / log(1 + a) after a percentile clip. For linear (dn_per_s) data."""
    lo, hi = _limits(data, low, high, mask)
    x = _unit(data, lo, hi)
    y = np.log1p(a * x) / np.log1p(a)
    return Toned(y.astype(np.float32), [{"step": "log_stretch", "a": a, "low_value": lo,
                                         "high_value": hi, "low_percentile": low,
                                         "high_percentile": high}])


def asinh_stretch(
    data: np.ndarray, softening: float = 0.05, low: float = 0.5, high: float = 99.5,
    mask: np.ndarray | None = None,
) -> Toned:
    """asinh(x / b) / asinh(1 / b) after a percentile clip (Lupton et al. 2004).

    Linear near zero, logarithmic for bright values: faint corona and bright loops both
    survive. Smaller ``softening`` (b) behaves more like a log; larger, more linear.
    """
    if softening <= 0:
        raise ValueError("softening must be positive")
    lo, hi = _limits(data, low, high, mask)
    x = _unit(data, lo, hi)
    y = np.arcsinh(x / softening) / np.arcsinh(1.0 / softening)
    return Toned(y.astype(np.float32), [{"step": "asinh_stretch", "softening": softening,
                                         "low_value": lo, "high_value": hi,
                                         "low_percentile": low, "high_percentile": high}])


def clahe(x01: np.ndarray, clip_limit: float = 0.01, kernel_size: int | None = None) -> Toned:
    """Contrast-limited adaptive histogram equalisation (scikit-image).

    Strong local contrast; it can invent texture in flat regions (coronal holes) and
    flatten the disk's real brightness differences. Log it.
    """
    from skimage.exposure import equalize_adapthist

    y = equalize_adapthist(np.clip(x01, 0, 1), kernel_size=kernel_size, clip_limit=clip_limit)
    return Toned(y.astype(np.float32), [{"step": "clahe", "clip_limit": clip_limit,
                                         "kernel_size": kernel_size}])


def unsharp(x01: np.ndarray, radius: float = 2.0, amount: float = 1.0) -> Toned:
    """Unsharp mask. Halos around bright loops can read as real structure: log it."""
    blurred = cv2.GaussianBlur(np.asarray(x01, np.float32), (0, 0), radius,
                               borderType=cv2.BORDER_REFLECT)
    y = np.clip(x01 + amount * (x01 - blurred), 0.0, 1.0)
    return Toned(y.astype(np.float32), [{"step": "unsharp", "radius": radius, "amount": amount}])


def mgn_local(
    data: np.ndarray, sigmas: tuple[float, ...], k: float = 0.7,
    weights: tuple[float, ...] | None = None,
) -> np.ndarray:
    """MGN's local term: the (weighted) mean over scales of arctan(k * local z-score), float32
    in (-pi/2, pi/2). At each scale s (Gaussian window, px) the z-score is the pixel's
    difference from the local mean over the local standard deviation (0 where that is 0).
    ``data``: linear intensity, finite."""
    b = np.asarray(data, dtype=np.float32)
    weights = tuple(1.0 for _ in sigmas) if weights is None else tuple(weights)
    if len(weights) != len(sigmas):
        raise ValueError("weights and sigmas must have the same length")
    local = np.zeros_like(b, dtype=np.float32)
    blur = dict(ksize=(0, 0), borderType=cv2.BORDER_REFLECT)
    for s, w in zip(sigmas, weights, strict=True):
        mean = cv2.GaussianBlur(b, sigmaX=s, **blur)
        diff = b - mean
        std = np.sqrt(np.maximum(cv2.GaussianBlur(diff * diff, sigmaX=s, **blur), 0.0))
        c = np.divide(diff, std, out=np.zeros_like(diff), where=std > 0)
        local += w * np.arctan(k * c)
    local /= len(sigmas)
    return local


def mgn(
    data: np.ndarray,
    sigmas: tuple[float, ...] = (1.25, 2.5, 5.0, 10.0, 20.0, 40.0),
    k: float = 0.7,
    gamma: float = 3.2,
    h: float = 0.7,
    weights: tuple[float, ...] | None = None,
    gamma_limits: tuple[float, float] | None = None,
) -> Toned:
    """Multi-scale Gaussian normalisation (Morgan & Druckmüller 2014, Sol. Phys. 289, 2945).

    For linear intensity (``dn_per_s``). At each scale s the image is normalised by its
    local mean and local standard deviation (Gaussian windows of width s), compressed with
    arctan(k * C), and the scales are averaged. The result is blended with a global gamma
    image: out = h * Cg + (1 - h) * mean(arctan(k C_s)), clipped to [0, 1]. Defaults match
    sunkit-image's ``enhance.mgn``. ``sigmas`` are in pixels: scale them with resolution
    (the defaults suit ~1024-4096 px frames).

    MGN amplifies noise where the signal is low, so the 8-bit staircase inside coronal holes
    becomes visible texture. That can be the point; either way, log it.
    """
    b = np.asarray(data, dtype=np.float32)
    b = np.where(np.isfinite(b), b, 0.0).astype(np.float32)
    b = np.maximum(b, 1e-15)
    weights = tuple(1.0 for _ in sigmas) if weights is None else tuple(weights)
    local = mgn_local(b, sigmas, k, weights)
    g_lo, g_hi = gamma_limits if gamma_limits is not None else (float(b.min()), float(b.max()))
    span = g_hi - g_lo if g_hi > g_lo else 1.0
    global_ = np.clip((b - g_lo) / span, 0.0, 1.0) ** (1.0 / gamma)
    out = np.clip(h * global_ + (1.0 - h) * local, 0.0, 1.0)
    return Toned(out.astype(np.float32), [{
        "step": "mgn", "reference": "Morgan & Druckmüller 2014", "sigmas": list(sigmas),
        "k": k, "gamma": gamma, "h": h, "weights": list(weights),
        "gamma_limits": [g_lo, g_hi],
    }])


def chain(data: np.ndarray, *steps: tuple[Callable[..., Toned], dict]) -> Toned:
    """Apply steps in order.

    ``chain(x, (asinh_stretch, {"softening": 0.02}), (gamma, {"g": 1.2}))``
    """
    if not steps:
        raise ValueError("chain needs at least one step")
    first, kwargs = steps[0]
    result = first(data, **kwargs)
    for step, kwargs in steps[1:]:
        result = result.then(step, **kwargs)
    return result
