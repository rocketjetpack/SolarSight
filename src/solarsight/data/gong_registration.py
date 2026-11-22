"""Register a GONG H-alpha frame to a co-temporal AIA frame (AIA 304 A) on the canonical grid.

DIAGNOSTIC ONLY: do not use this to correct MAGFiLO labels (see notes/GeneralNotes.md,
2026-11-22). Whole-disk image registration says GONG needs a scale of ~1.03 (1.02-1.04 per
frame, ~1.05 if only the inner disk is used) to match AIA 304 or 1600, but the filament
polygons themselves enclose the darkest AIA 304/193 pixels at a scale of ~1.01 at every
radius (and at exactly 1.000 on their own GONG image). The documented geometry predicts the
label-based value, not this one: NSO remaps GONG images to a constant radius of 900 px set by
a maximum-gradient fit of the H-alpha limb (NSO NISP H-alpha product page), our limb fit on
the wavelet-processed JPEGs gives 904 px (factor 1.0044), and the H-alpha limb lies ~1-4.4 Mm
above the photosphere that AIA's radius refers to (Johannesson & Zirin 1996 give 4.4 Mm at
the equator; others less), a further 1.0015-1.0063: 1.006-1.011 in all. A 3% scale would
need ~20 Mm and is not physical, so this registration is biased for GONG vs AIA (cause not
identified). Rotations are small either way (mostly within +-0.6 deg here, 0 to +0.5 deg
from the labels; NSO quotes ~0.1 deg pole accuracy).

Method: both frames are put on the canonical grid (disk centred, radius fixed) and
band-passed (difference of Gaussians). A similarity transform about disk centre (rotation,
scale, shift) is found by maximising the normalised cross-correlation inside 0.9 R: a coarse
grid over rotation and scale, then Powell refinement. Uncertainties are jackknife estimates
from refits with each of 8 disk sectors left out. This is done in two bands; the result is
accepted only if each band's uncertainties are small and the two bands agree (H-alpha and
304 A are different images of the same structures, so a fit can lock onto a wrong optimum
that every sector agrees with; the bands rarely make the same mistake). Tested by injecting
known rotations into real GONG frames (recovered to ~0.05 deg).

Convention: the transform maps GONG disk-normalised coordinates (x right, y down, solar
radii) to AIA disk-normalised coordinates,

    p_aia = scale * R(rotation) @ p_gong + (shift_x, shift_y),
    R(t) = [[cos t, -sin t], [sin t, cos t]],

so with y down a positive rotation turns the GONG frame clockwise on screen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from solarsight.data.gong import LimbFit
from solarsight.preprocessing.geometry import canonical_center, canonical_radius, radius_grid


@dataclass(frozen=True)
class RegistrationParams:
    size: int = 1024  # canonical grid the fit runs on
    bands: tuple[tuple[float, float], ...] = ((3.0, 16.0), (5.0, 30.0))  # DoG sigmas, px
    disk_radius: float = 0.97  # band-pass input: pixels beyond this are set to the disk median
    score_radius: float = 0.9  # correlation measured inside this radius (solar radii)
    sectors: int = 8  # jackknife: refits with one angular sector left out
    grid_rotation_deg: tuple[float, ...] = tuple(np.arange(-3.0, 3.01, 0.5))
    grid_scale: tuple[float, ...] = (0.99, 1.0, 1.01, 1.02, 1.03, 1.04, 1.05)
    # acceptance
    max_rotation_se_deg: float = 0.5
    max_scale_se: float = 0.006
    max_shift_se: float = 0.005  # solar radii (2 px at 1024)
    max_band_rotation_diff_deg: float = 0.75
    max_band_scale_diff: float = 0.006


@dataclass(frozen=True)
class BandFit:
    band: tuple[float, float]
    rotation_deg: float
    scale: float
    shift_x: float  # solar radii
    shift_y: float
    rotation_se_deg: float
    scale_se: float
    shift_se: float  # solar radii, larger of the two axes
    ncc: float  # correlation at the fitted transform
    ncc_identity: float  # correlation with no correction


@dataclass(frozen=True)
class Registration:
    rotation_deg: float
    scale: float
    shift_x: float
    shift_y: float
    rotation_se_deg: float
    scale_se: float
    shift_se: float
    accepted: bool
    reasons: tuple[str, ...] = ()  # why not accepted
    bands: tuple[BandFit, ...] = field(default_factory=tuple)

    def matrix(self) -> np.ndarray:
        """2x3 affine on disk-normalised coordinates, GONG -> AIA."""
        return similarity_matrix(self.rotation_deg, self.scale, self.shift_x, self.shift_y)

    def apply(self, disk_xy: np.ndarray) -> np.ndarray:
        return apply_matrix(self.matrix(), disk_xy)

    def to_dict(self) -> dict:
        return asdict(self)


def similarity_matrix(rotation_deg: float, scale: float, shift_x: float = 0.0,
                      shift_y: float = 0.0) -> np.ndarray:
    t = np.radians(rotation_deg)
    c, s = scale * np.cos(t), scale * np.sin(t)
    return np.array([[c, -s, shift_x], [s, c, shift_y]])


def apply_matrix(matrix: np.ndarray, disk_xy: np.ndarray) -> np.ndarray:
    p = np.asarray(disk_xy, dtype=np.float64).reshape(-1, 2)
    return p @ matrix[:, :2].T + matrix[:, 2]


def _pixel_affine(matrix: np.ndarray, size: int) -> np.ndarray:
    """A disk-normalised affine as a canonical-pixel affine (for cv2.warpAffine)."""
    c0, r0 = canonical_center(size), canonical_radius(size)
    m = matrix[:, :2]
    offset = np.array([c0, c0]) - m @ [c0, c0] + r0 * matrix[:, 2]
    return np.hstack([m, offset[:, None]])


def gong_to_canonical(gray: np.ndarray, fit: LimbFit, size: int,
                      matrix: np.ndarray | None = None) -> np.ndarray:
    """Resample a GONG frame onto the canonical grid (centre and radius from the limb fit),
    optionally applying a GONG -> AIA disk-normalised affine (``Registration.matrix()``)."""
    c0, r0 = canonical_center(size), canonical_radius(size)
    m = np.eye(2) / fit.radius  # pixel -> disk: (p - c) / R
    t = -np.array([fit.cx, fit.cy]) / fit.radius
    if matrix is not None:
        m, t = matrix[:, :2] @ m, matrix[:, :2] @ t + matrix[:, 2]
    affine = np.hstack([r0 * m, (r0 * t + c0)[:, None]])  # disk -> canonical
    return cv2.warpAffine(gray.astype(np.float32), affine, (size, size),
                          flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def bandpass(image: np.ndarray, disk: np.ndarray, sigma_fine: float,
             sigma_coarse: float) -> np.ndarray:
    """Difference of Gaussians inside the disk, normalised to zero mean and unit variance.
    Off-disk pixels are set to the disk median first so the limb does not ring inward."""
    img = image.astype(np.float32).copy()
    img[~disk] = np.median(img[disk])
    out = gaussian_filter(img, sigma_fine) - gaussian_filter(img, sigma_coarse)
    out[~disk] = 0
    return (out - out[disk].mean()) / (out[disk].std() + 1e-9)


class _Scorer:
    """Negative NCC of a warped source against a fixed target, inside a mask."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, size: int):
        self.src, self.dst, self.size = src, dst, size
        self.r0 = canonical_radius(size)

    def matrix(self, v) -> np.ndarray:  # v = (rotation deg, scale - 1 in %, tx px, ty px)
        return similarity_matrix(v[0], 1 + v[1] / 100, v[2] / self.r0, v[3] / self.r0)

    def __call__(self, v, mask) -> float:
        w = cv2.warpAffine(self.src, _pixel_affine(self.matrix(v), self.size),
                           (self.size, self.size), flags=cv2.INTER_LINEAR)
        x, y = w[mask], self.dst[mask]
        x, y = x - x.mean(), y - y.mean()
        return -float(x @ y / (np.sqrt((x @ x) * (y @ y)) + 1e-12))


def _refine(scorer: _Scorer, mask: np.ndarray, x0) -> np.ndarray:
    res = minimize(scorer, x0, args=(mask,), method="Powell",
                   options={"xtol": 1e-3, "ftol": 1e-6, "maxfev": 800})
    return np.asarray(res.x)


def fit_band(src: np.ndarray, dst: np.ndarray, band: tuple[float, float],
             params: RegistrationParams = RegistrationParams()) -> BandFit:
    """Fit the similarity mapping ``src`` onto ``dst`` (both canonical, size x size) in one
    band, with jackknife uncertainties."""
    size = params.size
    r = radius_grid(size)
    disk = r < params.disk_radius
    score_mask = r < params.score_radius
    c0 = canonical_center(size)
    yy, xx = np.mgrid[0:size, 0:size]
    sector = ((np.arctan2(yy - c0, xx - c0) + np.pi) / (2 * np.pi) * params.sectors).astype(int)
    scorer = _Scorer(bandpass(src, disk, *band), bandpass(dst, disk, *band), size)
    x0 = min(([rot, (s - 1) * 100, 0.0, 0.0] for rot in params.grid_rotation_deg
              for s in params.grid_scale), key=lambda v: scorer(v, score_mask))
    v = _refine(scorer, score_mask, x0)
    jk = np.array([_refine(scorer, score_mask & (sector % params.sectors != k), v)
                   for k in range(params.sectors)])
    n = params.sectors
    se = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
    r0 = canonical_radius(size)
    return BandFit(
        band=tuple(band), rotation_deg=float(v[0]), scale=float(1 + v[1] / 100),
        shift_x=float(v[2] / r0), shift_y=float(v[3] / r0),
        rotation_se_deg=float(se[0]), scale_se=float(se[1] / 100),
        shift_se=float(max(se[2], se[3]) / r0),
        ncc=-scorer(v, score_mask), ncc_identity=-scorer([0, 0, 0, 0], score_mask),
    )


def combine(fits: list[BandFit], params: RegistrationParams = RegistrationParams()
            ) -> Registration:
    """Mean of the band fits; accepted if every band is well constrained and they agree.
    Uncertainties are the largest of the bands' (conservative)."""
    reasons = []
    for f in fits:
        tag = f"band {f.band[0]:g}-{f.band[1]:g}"
        if f.rotation_se_deg > params.max_rotation_se_deg:
            reasons.append(f"{tag}: rotation se {f.rotation_se_deg:.2f} deg")
        if f.scale_se > params.max_scale_se:
            reasons.append(f"{tag}: scale se {f.scale_se:.4f}")
        if f.shift_se > params.max_shift_se:
            reasons.append(f"{tag}: shift se {f.shift_se:.4f} R")
    rot = [f.rotation_deg for f in fits]
    scale = [f.scale for f in fits]
    if max(rot) - min(rot) > params.max_band_rotation_diff_deg:
        reasons.append(f"bands disagree on rotation by {max(rot) - min(rot):.2f} deg")
    if max(scale) - min(scale) > params.max_band_scale_diff:
        reasons.append(f"bands disagree on scale by {max(scale) - min(scale):.4f}")
    return Registration(
        rotation_deg=float(np.mean(rot)), scale=float(np.mean(scale)),
        shift_x=float(np.mean([f.shift_x for f in fits])),
        shift_y=float(np.mean([f.shift_y for f in fits])),
        rotation_se_deg=max(f.rotation_se_deg for f in fits),
        scale_se=max(f.scale_se for f in fits), shift_se=max(f.shift_se for f in fits),
        accepted=not reasons, reasons=tuple(reasons), bands=tuple(fits),
    )


def register(gong_gray: np.ndarray, fit: LimbFit, aia: np.ndarray,
             params: RegistrationParams = RegistrationParams()) -> Registration:
    """Register a GONG frame (with its limb fit) to an AIA frame already on the canonical grid
    at ``params.size`` (e.g. ``load_registered_frame(...).image``)."""
    size = params.size
    if aia.shape != (size, size):
        raise ValueError(f"AIA frame must be {size}x{size} on the canonical grid")
    gong = gong_to_canonical(gong_gray, fit, size)
    aia = aia.astype(np.float32)
    return combine([fit_band(gong, aia, band, params) for band in params.bands], params)


__all__ = ["BandFit", "Registration", "RegistrationParams", "apply_matrix", "bandpass",
           "combine", "fit_band", "gong_to_canonical", "register", "similarity_matrix"]
