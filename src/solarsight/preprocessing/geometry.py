"""Disk geometry from Helioviewer headers and registration to a common grid.

Array convention used throughout: a decoded JP2 (Pillow) has row 0 at the top
(solar north up for a level-1.5 image) and column 0 at the left (east). The
SCSS-Net polygons use the same convention: origin upper-left, no flip
(validated on every label by feature contrast).

FITS headers use 1-based pixel indices with row 1 at the bottom, so for a
full-resolution array:

    cx = CRPIX1 - 1                (0-based column of disk centre)
    cy = NAXIS2 - CRPIX2           (0-based row of disk centre, top-down)

A JPEG2000 decode at reduction level k (Pillow ``image.reduce = k``) keeps the
wavelet low-pass samples, so reduced pixel n sits at full-resolution pixel
2**k * n (measured; it is not the centre of a 2**k block).

The canonical grid is square, with the disk centred, solar north up and a fixed
radius of CANONICAL_RADIUS_FRACTION * size pixels (400 px at 1024).
"""

from dataclasses import dataclass
from functools import lru_cache
from math import cos, radians, sin

import cv2
import numpy as np

from solarsight.models.helioviewer import HelioviewerJP2Header

# 400 px at 1024: the frame spans +-1.28 R_sun, which holds the off-limb parts of
# AR polygons (99th percentile 1.14 R_sun) and matches Helioviewer's 2.4"/px framing.
CANONICAL_RADIUS_FRACTION = 400 / 1024


@dataclass(frozen=True)
class DiskGeometry:
    """Disk centre and radius of a full-resolution frame, 0-based, rows top-down."""

    cx: float
    cy: float
    radius: float  # pixels
    crota2: float  # degrees, as in the FITS header
    width: int
    height: int

    @classmethod
    def from_header(cls, header: HelioviewerJP2Header) -> "DiskGeometry":
        if abs(header.cdelt1 - header.cdelt2) > 1e-4 * header.cdelt1:
            raise ValueError(f"Non-square pixels: CDELT1={header.cdelt1}, CDELT2={header.cdelt2}")
        return cls(
            cx=header.crpix1 - 1.0,
            cy=header.height - header.crpix2,
            radius=header.r_sun_pixels,
            crota2=header.crota2,
            width=header.width,
            height=header.height,
        )


def canonical_center(size: int) -> float:
    return (size - 1) / 2


def canonical_radius(size: int) -> float:
    return CANONICAL_RADIUS_FRACTION * size


def registration_affine(geometry: DiskGeometry, size: int, reduce: int = 0) -> np.ndarray:
    """2x3 matrix mapping (column, row) of the source array to the canonical grid.

    ``reduce`` is the JPEG2000 reduction level the source array was decoded at
    (0 for full resolution, as used for polygon vertices).

    Derivation: the FITS world offset of a pixel is
    CDELT * [[cos t, -sin t], [sin t, cos t]] @ (dx, dy_up), t = CROTA2. The
    canonical position is centre + m * (x_world, -y_world) in pixels, with
    m = canonical radius / R_SUN and dy_up = cy - row.
    """
    theta = radians(geometry.crota2)
    m = canonical_radius(size) / geometry.radius
    c0 = canonical_center(size)
    a, b = m * cos(theta), m * sin(theta)

    # Full-resolution source (c, r) -> canonical (u, v).
    full = np.array(
        [
            [a, b, c0 - a * geometry.cx - b * geometry.cy],
            [-b, a, c0 + b * geometry.cx - a * geometry.cy],
        ]
    )
    if reduce == 0:
        return full

    # Reduced pixel n is full-resolution pixel 2**reduce * n.
    f = 2**reduce
    to_full = np.array([[f, 0.0, 0.0], [0.0, f, 0.0], [0.0, 0.0, 1.0]])
    return full @ to_full


def transform_points(affine: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine to an (N, 2) array of (x, y) points."""
    points = np.asarray(points, dtype=np.float64)
    return points @ affine[:, :2].T + affine[:, 2]


def fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle (Kasa): x^2 + y^2 + D x + E y + F = 0 -> (cx, cy, r)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    a = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)
    (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = -d / 2, -e / 2
    return float(cx), float(cy), float(np.sqrt(max(cx * cx + cy * cy - f, 0.0)))


def warp_to_canonical(image: np.ndarray, affine: np.ndarray, size: int) -> np.ndarray:
    """Resample an image onto the canonical grid (bilinear; outside the source is 0)."""
    return cv2.warpAffine(
        image,
        affine,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


@lru_cache(maxsize=8)
def radius_grid(size: int) -> np.ndarray:
    """Distance from disk centre in solar radii for every pixel of the canonical grid."""
    c0 = canonical_center(size)
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - c0, yy - c0) / canonical_radius(size)
    r = r.astype(np.float32)
    r.setflags(write=False)
    return r


@lru_cache(maxsize=8)
def mu_grid(size: int) -> np.ndarray:
    """cos(angle from disk centre): 1 at centre, 0 at the limb and off-disk."""
    r = radius_grid(size)
    mu = np.sqrt(np.clip(1.0 - r.astype(np.float64) ** 2, 0.0, None)).astype(np.float32)
    mu.setflags(write=False)
    return mu


@lru_cache(maxsize=8)
def pixel_area_msh(size: int, mu_min: float = 0.1) -> np.ndarray:
    """Area of the solar surface under each pixel of the canonical grid, in millionths of the
    solar hemisphere (MSH): projected area / max(mu, mu_min); zero off the disk. The floor
    keeps limb pixels finite, so areas near the limb are lower bounds of the inflation."""
    side = 1 / canonical_radius(size)  # solar radii
    area = side**2 / np.maximum(mu_grid(size).astype(np.float64), mu_min) * 1e6 / (2 * np.pi)
    area = np.where(radius_grid(size) <= 1.0, area, 0.0)
    area.setflags(write=False)
    return area


def disk_mask(size: int, max_radius: float = 1.0) -> np.ndarray:
    return radius_grid(size) <= max_radius


@lru_cache(maxsize=8)
def disk_coordinates(size: int) -> tuple[np.ndarray, np.ndarray]:
    """(x west, y north) of every pixel of the canonical grid, in solar radii (float64)."""
    c0, r0 = canonical_center(size), canonical_radius(size)
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx - c0) / r0
    y = -(yy - c0) / r0  # rows grow southward
    for a in (x, y):
        a.setflags(write=False)
    return x, y


def to_heliographic(x, y, b0_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Disk-normalised points (x west, y NORTH, solar radii) -> heliographic (latitude,
    longitude from the central meridian), in radians; NaN beyond the limb.

    Orthographic projection (observer at infinity; at 1 AU the error is ~0.3% of a radius).
    With X west, Y north and Z toward the observer (unit sphere), and B0 the heliographic
    latitude of disk centre: sin(lat) = Y cos B0 + Z sin B0 and
    lon = atan2(X, Z cos B0 - Y sin B0). Disk-normalised label coordinates have y south:
    pass ``-y``.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    z2 = 1.0 - x**2 - y**2
    z = np.sqrt(np.clip(z2, 0.0, None))
    b0 = np.radians(b0_deg)
    lat = np.arcsin(np.clip(y * np.cos(b0) + z * np.sin(b0), -1.0, 1.0))
    lon = np.arctan2(x, z * np.cos(b0) - y * np.sin(b0))
    behind = z2 < 0
    return np.where(behind, np.nan, lat), np.where(behind, np.nan, lon)


def to_disk(lat, lon, b0_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of ``to_heliographic``: (x west, y north, z toward the observer) on the unit
    sphere; z <= 0 is behind the limb."""
    b0 = np.radians(b0_deg)
    x = np.cos(lat) * np.sin(lon)
    y = np.sin(lat) * np.cos(b0) - np.cos(lat) * np.cos(lon) * np.sin(b0)
    z = np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(lon) * np.cos(b0)
    return x, y, z


def central_meridian_distance(size: int, b0_deg: float) -> np.ndarray:
    """|Heliographic longitude from the central meridian| (degrees) for every pixel of the
    canonical grid; NaN off the disk (``to_heliographic``)."""
    _, lon = to_heliographic(*disk_coordinates(size), b0_deg)
    return np.abs(np.degrees(lon)).astype(np.float32)
