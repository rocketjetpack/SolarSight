"""Measure where external label polygons sit on an image: the darkness scan.

For labels of dark features (filaments), the polygons should enclose the darkest pixels when
they are placed correctly. The scan transforms the polygons (scale or rotation about disk
centre), rasterises them on the canonical grid, and records the mean of a flattened image
inside them; the transform with the lowest mean is where the labels fit the image best.

On the image the labels were drawn on (MAGFiLO polygons on their GONG frame) the optimum is
scale 1.000, rotation 0: the scan finds the truth when it is known. On AIA it measures the
GONG -> AIA correction the labels need. Curves are summed over many observations; the
optimum is refined by a parabola through the minimum and its neighbours, and a bootstrap
over observations gives the uncertainty.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

from solarsight.preprocessing.geometry import radius_grid
from solarsight.preprocessing.labels import rasterize

FLAT_SIGMA_FRACTION = 25 / 1024  # background smoothing, as a fraction of the grid size
DISK_RADIUS = 0.97


def flatten(image: np.ndarray, disk_radius: float = DISK_RADIUS) -> np.ndarray:
    """Divide a canonical-grid image by its smoothed background (removes limb darkening or
    brightening and large-scale structure). Off-disk pixels are filled with the disk median
    before smoothing so the limb does not bleed in."""
    size = image.shape[0]
    disk = radius_grid(size) < disk_radius
    img = image.astype(np.float32)
    fill = img.copy()
    fill[~disk] = np.median(img[disk])
    return img / (gaussian_filter(fill, FLAT_SIGMA_FRACTION * size) + 1e-3)


def transformed(polygons: Sequence[np.ndarray], matrix: np.ndarray) -> list[list]:
    """Apply a 2x3 disk-normalised affine to each polygon."""
    return [(np.asarray(p, dtype=np.float64) @ matrix[:, :2].T + matrix[:, 2]).tolist()
            for p in polygons]


def enclosed_mean(flat: np.ndarray, polygons: Sequence[np.ndarray], matrix: np.ndarray,
                  disk_radius: float = DISK_RADIUS) -> float:
    """Mean of ``flat`` inside the union of the transformed polygons (NaN if empty)."""
    size = flat.shape[0]
    mask = rasterize(transformed(polygons, matrix), size).astype(bool)
    mask &= radius_grid(size) < disk_radius
    return float(flat[mask].mean()) if mask.any() else float("nan")


def scale_matrix(scale: float) -> np.ndarray:
    return np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0]])


def rotation_matrix(rotation_deg: float, scale: float = 1.0) -> np.ndarray:
    t = np.radians(rotation_deg)
    c, s = scale * np.cos(t), scale * np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0]])


def scan(flat: np.ndarray, polygons: Sequence[np.ndarray],
         matrices: Sequence[np.ndarray]) -> np.ndarray:
    """Enclosed mean for each transform, divided by its mean over the scan (so observations
    with different contrast weigh equally when curves are summed). NaN where the transformed
    polygons miss the disk."""
    values = np.array([enclosed_mean(flat, polygons, m) for m in matrices])
    if not np.isfinite(values).any():
        return values  # every transform put the polygons off the disk
    return values / np.nanmean(values)


def parabolic_minimum(grid: Sequence[float], values: Sequence[float]) -> float:
    """Grid position of the minimum, refined by a parabola through its neighbours."""
    grid, values = np.asarray(grid, float), np.asarray(values, float)
    i = int(np.nanargmin(values))
    if 0 < i < len(values) - 1:
        a, b, c = values[i - 1], values[i], values[i + 1]
        den = a - 2 * b + c
        if den > 0:
            return float(grid[i] + 0.5 * (a - c) / den * (grid[i + 1] - grid[i]))
    return float(grid[i])


def summed_minimum(grid: Sequence[float], curves: np.ndarray, n_boot: int = 1000,
                   seed: int = 0) -> dict:
    """Optimum of the summed curves (rows: observations) with a bootstrap 95% interval.
    ``at_edge`` is True if the optimum is at the end of the grid (widen the scan)."""
    curves = np.asarray(curves, float)
    total = np.nansum(curves, axis=0)
    best = parabolic_minimum(grid, total)
    rng = np.random.default_rng(seed)
    n = len(curves)
    boots = [parabolic_minimum(grid, np.nansum(curves[rng.integers(0, n, n)], axis=0))
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    i = int(np.nanargmin(total))
    return {"optimum": best, "ci95": [float(lo), float(hi)], "observations": n,
            "at_edge": i in (0, len(grid) - 1)}


__all__ = ["enclosed_mean", "flatten", "parabolic_minimum", "rotation_matrix", "scale_matrix",
           "scan", "summed_minimum", "transformed"]
