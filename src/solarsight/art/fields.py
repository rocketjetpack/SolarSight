"""Fields from data: orientation along structures, streamlines, isolines, distance rings.

Use real fields from the data, not noise (the skill's hard rule). Sources:

- ``orientation_field(image)``: local direction of structures from the structure tensor;
  in 171 Å it follows coronal loops. Orientation is defined modulo 180 degrees.
- ``gradient_field(image)``: direction of steepest brightness increase (directional).
- ``mask_rings`` / ``isolines``: contour families around masks or of any scalar field.

``streamlines`` traces lines through either kind of field with a minimum separation
(after Jobard & Lefer 1997), so lines don't clump: the Hobbs flow-field method, driven by
the Sun's own geometry.

Coordinates: arrays are (row, col); returned polylines are (x, y) = (col, row) pixels, ready
for ``vector.fit_to_page`` or ``disk_to_page`` (via ``Frame``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def orientation_field(image: np.ndarray, sigma: float = 2.0,
                      mode: str = "along") -> tuple[np.ndarray, np.ndarray]:
    """(angle, coherence) per pixel from the structure tensor.

    ``angle`` in radians in the image's (x right, y down) frame: ``mode="along"`` gives the
    direction along elongated structures (loops), ``"across"`` the gradient direction.
    ``coherence`` in [0, 1]: ~1 where one direction dominates, ~0 where it's isotropic.
    Use it to stop streamlines in structureless regions.
    """
    from skimage.feature import structure_tensor

    if mode not in ("along", "across"):
        raise ValueError("mode must be 'along' or 'across'")
    a_rr, a_rc, a_cc = structure_tensor(np.asarray(image, dtype=np.float64), sigma=sigma,
                                        order="rc", mode="reflect")
    jxx, jyy, jxy = a_cc, a_rr, a_rc
    across = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    root = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2)
    total = jxx + jyy
    coherence = np.divide(root, total, out=np.zeros_like(total), where=total > 0) ** 2
    angle = across + np.pi / 2 if mode == "along" else across
    return angle.astype(np.float32), coherence.astype(np.float32)


def gradient_field(image: np.ndarray, sigma: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """(angle, magnitude) of the smoothed brightness gradient (directional, not modulo pi)."""
    from scipy.ndimage import gaussian_filter

    smooth = gaussian_filter(np.asarray(image, dtype=np.float64), sigma)
    gy, gx = np.gradient(smooth)
    return np.arctan2(gy, gx).astype(np.float32), np.hypot(gx, gy).astype(np.float32)


def _sampler(angle: np.ndarray, orientation: bool):
    """Bilinear sampler returning a unit vector at (x, y)."""
    k = 2.0 if orientation else 1.0
    c, s = np.cos(k * angle), np.sin(k * angle)
    h, w = angle.shape

    def sample(x: float, y: float) -> tuple[float, float] | None:
        if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
            return None
        x0, y0 = int(x), int(y)
        x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
        fx, fy = x - x0, y - y0
        cc = (c[y0, x0] * (1 - fx) * (1 - fy) + c[y0, x1] * fx * (1 - fy)
              + c[y1, x0] * (1 - fx) * fy + c[y1, x1] * fx * fy)
        ss = (s[y0, x0] * (1 - fx) * (1 - fy) + s[y0, x1] * fx * (1 - fy)
              + s[y1, x0] * (1 - fx) * fy + s[y1, x1] * fx * fy)
        a = np.arctan2(ss, cc) / k
        return float(np.cos(a)), float(np.sin(a))

    return sample


def seed_grid(shape: tuple[int, int], spacing: float, mask: np.ndarray | None = None
              ) -> np.ndarray:
    """(N, 2) seed points (x, y) on a regular grid, optionally inside ``mask``."""
    h, w = shape
    ys, xs = np.mgrid[spacing / 2:h:spacing, spacing / 2:w:spacing]
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
    if mask is not None:
        keep = mask[pts[:, 1].astype(int), pts[:, 0].astype(int)]
        pts = pts[keep]
    return pts


def seed_random(shape: tuple[int, int], n: int, rng: np.random.Generator,
                mask: np.ndarray | None = None, weights: np.ndarray | None = None) -> np.ndarray:
    """(n, 2) random seeds (x, y), optionally inside ``mask`` and weighted by ``weights``
    (e.g. brightness, so lines concentrate where the Sun is active)."""
    h, w = shape
    p = np.ones(h * w) if weights is None else np.clip(np.asarray(weights, float).ravel(), 0, None)
    if mask is not None:
        p = p * np.asarray(mask, bool).ravel()
    if p.sum() <= 0:
        raise ValueError("no admissible seed locations")
    idx = rng.choice(h * w, size=n, p=p / p.sum())
    ys, xs = np.divmod(idx, w)
    return np.stack([xs + rng.random(n), ys + rng.random(n)], axis=1)


def streamlines(
    angle: np.ndarray, seeds: np.ndarray, *, step: float = 1.0, max_length: float = 400.0,
    separation: float = 6.0, orientation: bool = True, mask: np.ndarray | None = None,
    min_length: float = 10.0,
) -> list[np.ndarray]:
    """Trace lines through an angle field from ``seeds`` (x, y), both directions, RK2.

    A line stops when it leaves the image or ``mask``, reaches ``max_length`` pixels, or
    comes within ``separation`` pixels of an earlier line. Seeds that fall too close to an
    existing line are skipped. Lines shorter than ``min_length`` are dropped.
    ``orientation=True`` treats angles modulo pi (structure-tensor fields).
    """
    h, w = angle.shape
    sample = _sampler(angle, orientation)
    cell = max(separation / np.sqrt(2), 1e-6)
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    sep2 = separation * separation

    def near(x, y, own: set[tuple[int, int]] | None = None) -> bool:
        gx, gy = int(x / cell), int(y / cell)
        for i in range(gx - 2, gx + 3):
            for j in range(gy - 2, gy + 3):
                if own is not None and (i, j) in own:
                    continue
                for px, py in grid.get((i, j), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < sep2:
                        return True
        return False

    def allowed(x, y) -> bool:
        if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
            return False
        return mask is None or bool(mask[int(y), int(x)])

    def trace(x, y, direction: float, own: set) -> list[tuple[float, float]]:
        pts, length = [], 0.0
        prev = None
        while length < max_length:
            v = sample(x, y)
            if v is None:
                break
            vx, vy = v[0] * direction, v[1] * direction
            if prev is not None and orientation and vx * prev[0] + vy * prev[1] < 0:
                vx, vy = -vx, -vy
            mx, my = x + 0.5 * step * vx, y + 0.5 * step * vy
            v2 = sample(mx, my)
            if v2 is None:
                break
            ux, uy = v2
            if orientation and ux * vx + uy * vy < 0:
                ux, uy = -ux, -uy
            nx, ny = x + step * ux, y + step * uy
            if not allowed(nx, ny) or near(nx, ny, own):
                break
            pts.append((nx, ny))
            own.add((int(nx / cell), int(ny / cell)))
            prev = (ux, uy)
            x, y = nx, ny
            length += step
        return pts

    lines = []
    for sx, sy in np.asarray(seeds, dtype=np.float64):
        if not allowed(sx, sy) or near(sx, sy):
            continue
        own = {(int(sx / cell), int(sy / cell))}
        forward = trace(sx, sy, 1.0, own)
        backward = trace(sx, sy, -1.0, own)
        pts = backward[::-1] + [(sx, sy)] + forward
        if len(pts) < 2 or (len(pts) - 1) * step < min_length:
            continue
        for px, py in pts:
            grid.setdefault((int(px / cell), int(py / cell)), []).append((px, py))
        lines.append(np.asarray(pts))
    return lines


def isolines(field: np.ndarray, levels: Sequence[float]) -> dict[float, list[np.ndarray]]:
    """Contours of a scalar field at each level, as (x, y) polylines (sub-pixel)."""
    from skimage.measure import find_contours

    f = np.asarray(field, dtype=np.float64)
    return {float(lv): [c[:, ::-1] for c in find_contours(f, lv)] for lv in levels}


def mask_rings(mask: np.ndarray, spacing: float, count: int,
               inside: bool = False) -> list[np.ndarray]:
    """Concentric contour lines ``spacing`` px apart around (or inside) a mask, like
    isobars around a coronal hole. Returns (x, y) polylines, nearest ring first."""
    from scipy.ndimage import distance_transform_edt

    m = np.asarray(mask, dtype=bool)
    d = distance_transform_edt(m if inside else ~m)
    rings = []
    for k in range(1, count + 1):
        rings += isolines(d, [k * spacing])[float(k * spacing)]
    return rings
