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


def sample(image: np.ndarray, w: Warp, fill: float = np.nan, order: int = 1) -> np.ndarray:
    from scipy.ndimage import map_coordinates

    v = map_coordinates(image, [np.nan_to_num(w.rows, nan=-10), np.nan_to_num(w.cols, nan=-10)],
                        order=order, mode="constant", cval=fill)
    return np.where(np.isfinite(w.z) & (w.z > 0), v, fill)
