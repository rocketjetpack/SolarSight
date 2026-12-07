"""Outlines of predicted regions as polygons on the solar disk, and the map from the disk to a
Helioviewer frame's pixels, so a web page can draw them over that frame.

Coordinates are disk coordinates: x west, y north, in solar radii from the disk centre (as
``preprocessing.geometry.disk_coordinates``). A ring is a flat list ``[x0, y0, x1, y1, ...]``
of integers, the coordinates × ``SCALE``; an outline is a list of rings, filled even-odd
(a hole inside a region is a ring of its own).
"""

import cv2
import numpy as np

from solarsight.preprocessing.geometry import canonical_center, canonical_radius, disk_mask

SCALE = 10_000


def rings(mask: np.ndarray, *, epsilon_px: float = 0.75) -> list[list[int]]:
    """The outline of a boolean mask on the canonical grid: its boundary rings, simplified to
    within ``epsilon_px`` pixels, in disk coordinates × ``SCALE``."""
    contours, _ = cv2.findContours(np.ascontiguousarray(mask, np.uint8), cv2.RETR_CCOMP,
                                   cv2.CHAIN_APPROX_SIMPLE)
    size = mask.shape[-1]
    c0, r0 = canonical_center(size), canonical_radius(size)
    out = []
    for contour in contours:
        points = cv2.approxPolyDP(contour, epsilon_px, True).reshape(-1, 2).astype(float)
        if len(points) < 3:
            continue
        x, y = (points[:, 0] - c0) / r0, (c0 - points[:, 1]) / r0
        out.append(np.round(np.column_stack([x, y]).ravel() * SCALE).astype(int).tolist())
    return out


def rasterize(outline: list[list[int]], size: int) -> np.ndarray:
    """An outline back on the canonical grid (boolean, even-odd fill): for checks."""
    c0, r0 = canonical_center(size), canonical_radius(size)
    canvas = np.zeros((size, size), np.uint8)
    for ring in outline:
        xy = np.asarray(ring, float).reshape(-1, 2) / SCALE
        points = np.column_stack([c0 + xy[:, 0] * r0, c0 - xy[:, 1] * r0])
        layer = np.zeros_like(canvas)
        cv2.fillPoly(layer, [np.round(points).astype(np.int32)], 1)
        cv2.polylines(layer, [np.round(points).astype(np.int32)], True, 1)
        canvas ^= layer
    return canvas.astype(bool)


def feature_outlines(probabilities: np.ndarray, features, thresholds) -> dict[str, list]:
    """Each convention's predicted region (probability >= its threshold, on the disk)."""
    disk = disk_mask(probabilities.shape[-1])
    return {f: rings((probabilities[k] >= thresholds[f]) & disk)
            for k, f in enumerate(features)}


def object_outlines(labels: np.ndarray) -> dict[int, list]:
    """The outline of each labelled object (``HoleMap.labels``)."""
    return {int(obj): rings(labels == obj) for obj in np.unique(labels) if obj}


def disk_to_frame(width: int, height: int, crpix1: float, crpix2: float, crota2: float,
                  r_sun: float) -> list[float]:
    """The affine map from disk coordinates (x west, y north, solar radii) to positions in a
    frame of ``width`` × ``height`` pixels shown top row first, with pixel k spanning [k, k+1]:
    ``[a, b, c, d, e, f]`` as in SVG's ``matrix(a b c d e f)``, i.e. ``X = a x + c y + e``,
    ``Y = b x + d y + f``. The inverse of ``registration_affine`` for that frame's header."""
    theta = np.radians(crota2)
    cx, cy = crpix1 - 1.0, height - crpix2
    cos, sin = r_sun * np.cos(theta), r_sun * np.sin(theta)
    return [float(cos), float(sin), float(sin), float(-cos), cx + 0.5, cy + 0.5]
