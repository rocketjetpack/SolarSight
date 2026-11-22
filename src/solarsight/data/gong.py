"""GONG H-alpha frames: disk geometry measured from the image itself.

The GONG JPEG products MAGFiLO was drawn on (``HA/hag``) show a centred, limb-darkening
corrected disk with a bright limb rim and text overlays in the corners. Their headers carry
the solar P-angle, B0 and apparent radius (arcsec) but zeros for the limb fit, so the disk
centre and radius in pixels are measured here: rays are cast from the approximate centre,
the limb is taken as the steepest drop in brightness along each ray, and a circle is fitted
to those edge points with iterative outlier rejection (prominences, text and the logo give
outliers).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class LimbFit:
    cx: float  # pixel column of disk centre (0-based, x right)
    cy: float  # pixel row of disk centre (0-based, y down)
    radius: float  # pixels
    rms: float  # pixels, rms radial residual of the kept edge points
    n_points: int  # edge points kept after rejection
    n_rays: int

    def to_disk(self, xy: np.ndarray) -> np.ndarray:
        """Pixel (x, y) -> disk-normalised (x, y): solar radii from centre, y down."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return (xy - [self.cx, self.cy]) / self.radius

    def to_pixels(self, disk_xy: np.ndarray) -> np.ndarray:
        d = np.asarray(disk_xy, dtype=np.float64).reshape(-1, 2)
        return d * self.radius + [self.cx, self.cy]


def load_gray(path: str | Path) -> np.ndarray:
    """A GONG JPEG as float32 greyscale in [0, 1]."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def _fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle (Kasa): x^2 + y^2 + D x + E y + F = 0."""
    a = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)
    (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = -d / 2, -e / 2
    return float(cx), float(cy), float(np.sqrt(max(cx * cx + cy * cy - f, 0.0)))


def fit_limb(gray: np.ndarray, **options) -> LimbFit:
    """Fit the solar limb of a full-disk image (see ``limb_fit_details`` for the method and
    options)."""
    return limb_fit_details(gray, **options)[0]


def limb_fit_details(gray: np.ndarray, *, n_rays: int = 720, r_min_frac: float = 0.30,
                     r_max_frac: float = 0.49, smooth: float = 2.0, reject_px: float = 3.0,
                     iterations: int = 5) -> tuple[LimbFit, np.ndarray, np.ndarray, np.ndarray]:
    """Fit the solar limb; also return the edge points (x, y) and which ones were kept.

    Along each ray from the frame centre, the limb is the radius with the most negative
    radial derivative (bright disk to dark sky) between ``r_min_frac`` and ``r_max_frac``
    of the frame width. A circle is fitted to the edge points; points farther than
    ``reject_px`` (or 3 sigma) from it are dropped and the fit repeated.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates

    h, w = gray.shape
    g = gaussian_filter(gray.astype(np.float64), smooth)
    c0x, c0y = (w - 1) / 2, (h - 1) / 2
    radii = np.arange(r_min_frac * w, r_max_frac * w, 0.5)
    angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    xs = c0x + np.cos(angles)[:, None] * radii[None, :]
    ys = c0y + np.sin(angles)[:, None] * radii[None, :]
    profiles = map_coordinates(g, [ys.ravel(), xs.ravel()], order=1, mode="nearest")
    profiles = profiles.reshape(n_rays, len(radii))
    deriv = np.gradient(profiles, axis=1)
    k = np.argmin(deriv, axis=1)
    ex = xs[np.arange(n_rays), k]
    ey = ys[np.arange(n_rays), k]
    keep = np.ones(n_rays, dtype=bool)
    cx, cy, r = _fit_circle(ex, ey)
    for _ in range(iterations):
        resid = np.hypot(ex - cx, ey - cy) - r
        sigma = float(np.std(resid[keep])) if keep.sum() > 3 else reject_px
        new_keep = np.abs(resid) < max(reject_px, 3 * sigma) if _ == 0 else \
            np.abs(resid) < min(reject_px, 3 * sigma + 0.5)
        if new_keep.sum() < 0.2 * n_rays:
            break
        keep = new_keep
        cx, cy, r = _fit_circle(ex[keep], ey[keep])
    resid = np.hypot(ex[keep] - cx, ey[keep] - cy) - r
    fit = LimbFit(cx=cx, cy=cy, radius=r, rms=float(np.sqrt(np.mean(resid ** 2))),
                  n_points=int(keep.sum()), n_rays=n_rays)
    return fit, ex, ey, keep


def read_header(path: str | Path) -> dict:
    """A GONG ``.hdr`` file (newline-separated FITS cards) as a dict."""
    from astropy.io import fits

    return dict(fits.Header.fromstring(Path(path).read_text(), sep="\n"))
