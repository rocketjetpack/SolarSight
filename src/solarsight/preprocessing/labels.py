"""SCSS-Net polygons on the canonical grid.

Polygons are drawn in the pixel frame of their annotated JP2 (4096 x 4096,
origin upper-left, no flip). They are moved to the canonical grid with that
frame's own registration and stored in disk-normalised coordinates:

    (x, y) = ((u - c0) / R, (v - c0) / R)     y points down (south)

so they can be rasterised at any training resolution without resampling masks.

Only annotations that passed ingest are used. Files rejected at ingest (no
polygons, or a polygon with fewer than 3 vertices) are excluded on purpose: a
true but unrecognisable annotation cannot be told apart from a corrupted one.
"""

import cv2
import numpy as np

from solarsight.models.annotations import SolarAnnotation
from solarsight.preprocessing.geometry import (
    DiskGeometry,
    canonical_center,
    canonical_radius,
    radius_grid,
    registration_affine,
    transform_points,
)

# Reference size for the affine; normalised coordinates do not depend on it.
_REFERENCE_SIZE = 1024
_SUBPIXEL_BITS = 4

NormalizedPolygon = list[tuple[float, float]]


def clean_vertices(vertices: list[tuple[float, float]]) -> np.ndarray:
    """Drop consecutive duplicate vertices (and a closing duplicate of the first)."""
    v = np.asarray(vertices, dtype=np.float64)
    keep = np.ones(len(v), dtype=bool)
    keep[1:] = np.any(np.diff(v, axis=0) != 0, axis=1)
    v = v[keep]
    if len(v) > 1 and np.all(v[0] == v[-1]):
        v = v[:-1]
    return v


def normalize_polygons(
    annotation: SolarAnnotation,
    geometry: DiskGeometry,
    offset_px: tuple[float, float] = (0.0, 0.0),
) -> list[NormalizedPolygon]:
    """Annotation polygons in disk-normalised canonical coordinates.

    ``geometry`` must be that of the annotated frame (full resolution).
    ``offset_px`` (x, y) is added to every vertex in that frame's pixels before
    registration; it corrects a global label offset (default: none).
    Polygons left with fewer than 3 distinct vertices after cleaning are
    dropped; ingest already guarantees >= 3 vertices, so this only removes
    exact duplicates.
    """
    if (annotation.image_geometry.width, annotation.image_geometry.height) != (
        geometry.width,
        geometry.height,
    ):
        raise ValueError(
            f"{annotation.source.original_file}: annotation image size "
            f"{annotation.image_geometry.width}x{annotation.image_geometry.height} does not "
            f"match the frame {geometry.width}x{geometry.height}"
        )
    if annotation.coordinate_system.origin != "upper_left":
        raise ValueError(
            f"{annotation.source.original_file}: unsupported origin "
            f"{annotation.coordinate_system.origin!r}"
        )

    affine = registration_affine(geometry, _REFERENCE_SIZE, reduce=0)
    c0, radius = canonical_center(_REFERENCE_SIZE), canonical_radius(_REFERENCE_SIZE)

    polygons = []
    for polygon in annotation.polygons:
        vertices = clean_vertices(polygon.vertices)
        if len(vertices) < 3:
            continue
        canonical = transform_points(affine, vertices + np.asarray(offset_px, dtype=np.float64))
        normalized = (canonical - c0) / radius
        polygons.append([(float(x), float(y)) for x, y in normalized])
    return polygons


def rasterize(polygons: list[NormalizedPolygon], size: int) -> np.ndarray:
    """uint8 mask (1 inside any polygon) on a size x size canonical grid.

    Each polygon is filled on its own: one fillPoly call with several polygons fills by
    parity, which leaves holes where polygons overlap (e.g. a union of annotators' polygons).
    """
    mask = np.zeros((size, size), dtype=np.uint8)
    c0, radius = canonical_center(size), canonical_radius(size)
    scale = 1 << _SUBPIXEL_BITS
    points = [
        np.round((c0 + np.asarray(polygon) * radius) * scale).astype(np.int32)
        for polygon in polygons
        if len(polygon) >= 3
    ]
    for pts in points:
        cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8, shift=_SUBPIXEL_BITS)
    return mask


def polygon_max_radius(polygon: NormalizedPolygon) -> float:
    return float(np.max(np.hypot(*np.asarray(polygon).T)))


def contrast_ratio(
    image: np.ndarray, polygons: list[NormalizedPolygon], max_radius: float = 0.95
) -> float | None:
    """Median of the registered image inside the polygons / median over the disk.

    Computed within ``max_radius`` solar radii. Coronal holes should come out
    well below 1 on their 193 frame and active regions well above 1 on 171.
    Returns None when fewer than 20 labelled pixels fall inside the region.
    """
    size = image.shape[0]
    region = radius_grid(size) < max_radius
    inside = (rasterize(polygons, size) > 0) & region
    if inside.sum() < 20:
        return None
    disk_median = float(np.median(image[region]))
    if disk_median <= 0:
        return None
    return float(np.median(image[inside])) / disk_median


def is_self_intersecting(polygon: NormalizedPolygon) -> bool:
    """True if any two non-adjacent edges of the closed polygon cross."""
    p = np.asarray(polygon, dtype=np.float64)
    n = len(p)

    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the closing edge
            c, d = p[j], p[(j + 1) % n]
            if ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d):
                return True
    return False


def polygon_qc(
    image: np.ndarray, polygons: list[NormalizedPolygon], max_radius: float = 0.98
) -> list[dict]:
    """Per-polygon checks on the registered annotated frame.

    Returns, per polygon: contrast ratio (median inside / median over the disk
    within 0.95 R; None if fewer than 30 on-disk pixels), on-disk pixel count,
    maximum vertex radius and whether it self-intersects.
    """
    size = image.shape[0]
    r = radius_grid(size)
    disk_median = float(np.median(image[r < 0.95]))
    rows = []
    for polygon in polygons:
        inside = (rasterize([polygon], size) > 0) & (r < max_radius)
        n = int(inside.sum())
        ratio = (
            float(np.median(image[inside])) / disk_median if n >= 30 and disk_median > 0 else None
        )
        rows.append(
            {
                "contrast_ratio": ratio,
                "on_disk_pixels": n,
                "max_vertex_radius": polygon_max_radius(polygon),
                "self_intersecting": is_self_intersecting(polygon),
            }
        )
    return rows


def contrast_surface(
    image: np.ndarray, polygons: list[NormalizedPolygon], max_shift: int, sign: float
) -> np.ndarray:
    """Contrast of the labelled region against shifts of the label.

    Returns a (2 * max_shift + 1)^2 array: entry [dy + s, dx + s] is
    sign * (mean of the image inside the label shifted by (dx, dy) pixels, over
    the disk within 0.95 R) / (disk mean), minus the same at zero shift.
    ``sign`` is +1 for features brighter than the disk (AR), -1 for darker (CH).
    Computed for all shifts at once by FFT cross-correlation.
    """
    from scipy.signal import fftconvolve

    size = image.shape[0]
    disk = (radius_grid(size) < 0.95).astype(np.float64)
    img = image.astype(np.float64) * disk
    mask = rasterize(polygons, size).astype(np.float64)
    # Shifting the mask by s and summing image * mask = correlation at lag s.
    flipped = mask[::-1, ::-1]
    numerator = fftconvolve(img, flipped, mode="full")
    count = fftconvolve(disk, flipped, mode="full")
    centre = size - 1  # zero lag in 'full' mode
    s = max_shift
    num = numerator[centre - s : centre + s + 1, centre - s : centre + s + 1]
    den = count[centre - s : centre + s + 1, centre - s : centre + s + 1]
    disk_mean = img.sum() / disk.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        surface = sign * (num / np.where(den > 10, den, np.nan)) / disk_mean
    return surface - surface[s, s]


def surface_peak(surface: np.ndarray) -> tuple[float, float]:
    """Sub-pixel (dx, dy) of a surface's maximum, relative to its centre.

    Parabolic refinement along each axis; the integer peak is used where the
    neighbours are missing.
    """
    s = surface.shape[0] // 2
    iy, ix = np.unravel_index(np.nanargmax(surface), surface.shape)

    def refine(minus, centre, plus):
        denom = minus - 2 * centre + plus
        if not np.isfinite(denom) or denom >= 0:
            return 0.0
        return float(np.clip(0.5 * (minus - plus) / denom, -0.5, 0.5))

    dx = ix - s
    dy = iy - s
    if 0 < ix < surface.shape[1] - 1:
        dx += refine(surface[iy, ix - 1], surface[iy, ix], surface[iy, ix + 1])
    if 0 < iy < surface.shape[0] - 1:
        dy += refine(surface[iy - 1, ix], surface[iy, ix], surface[iy + 1, ix])
    return float(dx), float(dy)


def estimate_offset(
    surfaces: np.ndarray, n_bootstrap: int = 200, seed: int = 0
) -> dict[str, float]:
    """Global label offset from per-frame contrast surfaces (canonical pixels).

    The surfaces are averaged (frames weighted equally) and the peak of the
    mean is the estimate; a bootstrap over frames gives a 95 % interval.
    """
    surfaces = np.asarray(surfaces, dtype=np.float64)
    dx, dy = surface_peak(np.nanmean(surfaces, axis=0))
    rng = np.random.default_rng(seed)
    n = len(surfaces)
    boot = np.array(
        [
            surface_peak(np.nanmean(surfaces[rng.integers(0, n, n)], axis=0))
            for _ in range(n_bootstrap)
        ]
    )
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {
        "dx": dx,
        "dy": dy,
        "dx_ci": [float(lo[0]), float(hi[0])],
        "dy_ci": [float(lo[1]), float(hi[1])],
        "frames": int(len(surfaces)),
    }
