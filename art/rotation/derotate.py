"""Differential rotation of disk images (orthographic, north up, solar west to the right).

A pixel at disk-normalised (x, y) seen at time t lies at Stonyhurst latitude/longitude
(lat, lon) given the observer's B0. Going back to an earlier or later source time, the surface
has turned by the Howard et al. (1990) synodic rate at that latitude (sunpy
``sun.models.differential_rotation``, ``model="howard"``, ``frame_time="synodic"``); the point
is projected again with the source's B0. Points that were behind the limb at the source time
are flagged (z <= 0).

Orthographic projection: at 1 AU the error is ~0.3% of a radius (as in
solarsight.preprocessing.geometry). Used for (1) carrying the model's daily outlines to each
film frame and (2) filling film frames that fall in data gaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache(maxsize=4096)
def b0_deg(time: pd.Timestamp) -> float:
    from sunpy.coordinates import sun

    return float(sun.B0(time.to_pydatetime()).to_value("deg"))


@lru_cache(maxsize=1)
def _rate_table() -> tuple[np.ndarray, np.ndarray]:
    """Synodic Howard rate (deg/day) on a latitude table, from sunpy, for interpolation."""
    import astropy.units as u
    from sunpy.sun.models import differential_rotation

    lat = np.linspace(-90, 90, 721)
    rate = differential_rotation(1 * u.day, lat * u.deg, model="howard", frame_time="synodic")
    return lat, rate.to_value("deg")


def rotation_deg(lat_deg: np.ndarray, days: float) -> np.ndarray:
    lat, rate = _rate_table()
    return np.interp(lat_deg, lat, rate) * days


@dataclass(frozen=True)
class Disk:
    """Where the disk sits in a pixel grid: centre (column, row; rows top-down), radius px."""
    size: int
    cx: float
    cy: float
    radius: float

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        yy, xx = np.mgrid[0:self.size, 0:self.size].astype(np.float64)
        return (xx - self.cx) / self.radius, (self.cy - yy) / self.radius


def to_heliographic(x, y, b0):
    """Disk (x west, y north) -> (lat, lon) deg; NaN off the disk."""
    r2 = x * x + y * y
    z = np.sqrt(np.where(r2 < 1, 1 - r2, np.nan))
    b = np.deg2rad(b0)
    lat = np.arcsin(np.clip(y * np.cos(b) + z * np.sin(b), -1, 1))
    lon = np.arctan2(x, z * np.cos(b) - y * np.sin(b))
    return np.rad2deg(lat), np.rad2deg(lon)


def to_disk(lat, lon, b0):
    """(lat, lon) deg -> disk (x, y, z); z <= 0 is behind the limb."""
    la, lo, b = np.deg2rad(lat), np.deg2rad(lon), np.deg2rad(b0)
    x = np.cos(la) * np.sin(lo)
    y = np.sin(la) * np.cos(b) - np.cos(la) * np.cos(lo) * np.sin(b)
    z = np.sin(la) * np.sin(b) + np.cos(la) * np.cos(lo) * np.cos(b)
    return x, y, z


@dataclass
class Warp:
    """Source pixel coordinates for every output pixel, plus visibility at the source time."""
    rows: np.ndarray
    cols: np.ndarray
    z: np.ndarray  # source-time z (NaN off the output disk); <= 0 means behind the limb
    lon: np.ndarray  # output-time Stonyhurst longitude (central-meridian distance), deg


def warp(out: Disk, t_out: pd.Timestamp, src: Disk, t_src: pd.Timestamp,
         grid: tuple[np.ndarray, np.ndarray] | None = None) -> Warp:
    x, y = grid if grid is not None else out.coords()
    lat, lon = to_heliographic(x, y, b0_deg(t_out))
    days = (t_out - t_src).total_seconds() / 86400
    xs, ys, zs = to_disk(lat, lon - rotation_deg(lat, days), b0_deg(t_src))
    return Warp(rows=src.cy - ys * src.radius, cols=src.cx + xs * src.radius, z=zs, lon=lon)


def sample(image: np.ndarray, w: Warp, fill: float = np.nan) -> np.ndarray:
    """Bilinear sample of ``image`` (scipy, float64 coordinates) where the warp saw the point;
    ``fill`` elsewhere. Used for the gap fills (images)."""
    from scipy.ndimage import map_coordinates

    v = map_coordinates(image, [np.nan_to_num(w.rows, nan=-10), np.nan_to_num(w.cols, nan=-10)],
                        order=1, mode="constant", cval=fill)
    return np.where(np.isfinite(w.z) & (w.z > 0), v, fill)


# --- the fast path for carrying many sources onto one grid (the outlines) ----------------------
# The output grid's heliographic coordinates depend only on the grid and the output time, so
# they are computed once (``view``) and shared by every source carried onto it (``carry``):
# per source only the longitude shift and the projection remain. float32 throughout (errors
# ~1e-4 px on a 2048 px field), sampled with cv2.remap.


@dataclass
class View:
    """An output grid at time ``t``: radius (R_sun, float64, as ``np.hypot`` of the grid) and,
    float32, sin/cos latitude, Stonyhurst longitude (rad) and the synodic rate (rad/day);
    NaN off the disk."""
    t: pd.Timestamp
    r: np.ndarray
    slat: np.ndarray
    clat: np.ndarray
    lon: np.ndarray
    rate: np.ndarray

    @property
    def lon_deg(self) -> np.ndarray:
        return np.rad2deg(self.lon)


def view(grid: tuple[np.ndarray, np.ndarray], t: pd.Timestamp) -> View:
    x, y = (np.asarray(g, np.float64) for g in grid)
    r2 = x * x + y * y
    z = np.sqrt(np.where(r2 < 1, 1 - r2, np.nan)).astype(np.float32)
    x, y = x.astype(np.float32), y.astype(np.float32)
    b = np.deg2rad(b0_deg(t))
    cb, sb = np.float32(np.cos(b)), np.float32(np.sin(b))
    slat = np.clip(y * cb + z * sb, -1, 1)
    lat, rate = _rate_table()
    rate = np.deg2rad(np.interp(np.rad2deg(np.arcsin(slat)), lat, rate)).astype(np.float32)
    return View(t, np.hypot(*grid), slat, np.sqrt(1 - slat * slat),
                np.arctan2(x, z * cb - y * sb), rate)


def carry(v: View, src: Disk, t_src: pd.Timestamp) -> Warp:
    """``warp`` from a shared ``view``: source pixel coordinates (float32) for every output
    pixel; ``lon`` is the output-time longitude in degrees."""
    days = np.float32((v.t - t_src).total_seconds() / 86400)
    b = np.deg2rad(b0_deg(t_src))
    cb, sb = np.float32(np.cos(b)), np.float32(np.sin(b))
    lon = v.lon - v.rate * days
    clo = v.clat * np.cos(lon)
    xs = v.clat * np.sin(lon)
    ys = v.slat * cb - clo * sb
    zs = v.slat * sb + clo * cb
    return Warp(rows=np.float32(src.cy) - ys * np.float32(src.radius),
                cols=np.float32(src.cx) + xs * np.float32(src.radius), z=zs, lon=v.lon_deg)


def remap(image: np.ndarray, w: Warp, fill: float) -> np.ndarray:
    """``sample`` for a float32 image with float32 coordinates (cv2.remap, bilinear)."""
    import cv2

    v = cv2.remap(image, np.nan_to_num(w.cols, nan=-10), np.nan_to_num(w.rows, nan=-10),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float(fill))
    return np.where(np.isfinite(w.z) & (w.z > 0), v, np.float32(fill))
