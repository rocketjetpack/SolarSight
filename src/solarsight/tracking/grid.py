"""A fixed heliographic grid in Carrington coordinates, for comparing outlines across days.

A cell is ``step`` degrees of latitude by ``step`` of Carrington longitude, indexed
``row * n_lon + column`` from (-90°, 0°). A feature that rotates at the Carrington rate stays
on the same cells, so matching yesterday's outline to today's needs no image warping, only
the visibility of each cell on each day: mu = cos(angle from disk centre), from the
observer's B0 (heliographic latitude of disk centre) and L0 (its Carrington longitude).
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from solarsight.preprocessing.geometry import canonical_center, canonical_radius

CARRINGTON_SIDEREAL_DEG_PER_DAY = 360 / 25.38
# Howard, Harvey & Forgach (1990), sidereal photospheric rate, degrees per day.
HOWARD_DEG_PER_DAY = (14.713, -2.396, -1.787)


@dataclass(frozen=True)
class CarringtonGrid:
    step: float = 0.5

    @property
    def n_lat(self) -> int:
        return round(180 / self.step)

    @property
    def n_lon(self) -> int:
        return round(360 / self.step)

    @property
    def size(self) -> int:
        return self.n_lat * self.n_lon

    @cached_property
    def lat(self) -> np.ndarray:
        """Latitude of each cell's centre (degrees), flat."""
        rows = (np.arange(self.n_lat) + 0.5) * self.step - 90
        return np.repeat(rows, self.n_lon)

    @cached_property
    def lon(self) -> np.ndarray:
        """Carrington longitude of each cell's centre (degrees), flat."""
        return np.tile((np.arange(self.n_lon) + 0.5) * self.step, self.n_lat)

    @cached_property
    def area(self) -> np.ndarray:
        """Surface area of each cell in MSH (a hemisphere is 1e6), flat."""
        edges = np.radians(np.arange(self.n_lat + 1) * self.step - 90)
        band = np.diff(np.sin(edges)) * np.radians(self.step) / (2 * np.pi) * 1e6
        return np.repeat(band, self.n_lon)

    @cached_property
    def _trig(self) -> tuple[np.ndarray, ...]:
        lat, lon = np.radians(self.lat), np.radians(self.lon)
        return np.sin(lat), np.cos(lat), lon

    def mu(self, b0_deg: float, l0_deg: float, cells: np.ndarray | None = None) -> np.ndarray:
        """cos(angle from disk centre) of each cell (or of ``cells``); <= 0 behind the limb."""
        sin_lat, cos_lat, lon = self._trig
        if cells is not None:
            sin_lat, cos_lat, lon = sin_lat[cells], cos_lat[cells], lon[cells]
        b0, l0 = np.radians(b0_deg), np.radians(l0_deg)
        return sin_lat * np.sin(b0) + cos_lat * np.cos(b0) * np.cos(lon - l0)

    def pixels(self, b0_deg: float, l0_deg: float, size: int,
               cells: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest canonical-grid (row, column) of each cell (or of ``cells``) and its mu;
        row and column are -1 behind the limb."""
        sin_lat, cos_lat, lon = self._trig
        if cells is not None:
            sin_lat, cos_lat, lon = sin_lat[cells], cos_lat[cells], lon[cells]
        b0, dlon = np.radians(b0_deg), lon - np.radians(l0_deg)
        x = cos_lat * np.sin(dlon)  # west
        y = sin_lat * np.cos(b0) - cos_lat * np.cos(dlon) * np.sin(b0)  # north
        mu = sin_lat * np.sin(b0) + cos_lat * np.cos(b0) * np.cos(dlon)
        c, r = canonical_center(size), canonical_radius(size)
        col = np.clip(np.rint(c + x * r), 0, size - 1).astype(np.int32)
        row = np.clip(np.rint(c - y * r), 0, size - 1).astype(np.int32)
        behind = mu <= 0
        col[behind], row[behind] = -1, -1
        return row, col, mu

    def sample(self, image: np.ndarray, b0_deg: float, l0_deg: float
               ) -> tuple[np.ndarray, np.ndarray]:
        """``image`` (canonical grid) at every cell, nearest pixel, 0 behind the limb; and
        each cell's mu."""
        row, col, mu = self.pixels(b0_deg, l0_deg, image.shape[-1])
        values = np.zeros(self.size, image.dtype)
        seen = row >= 0
        values[seen] = image[row[seen], col[seen]]
        return values, mu

    def rotate(self, cells: np.ndarray, days: float, rotation: str = "carrington") -> np.ndarray:
        """Where ``cells`` are after ``days``: unchanged for rigid Carrington rotation; for
        "howard", each latitude row shifts by its differential rate minus Carrington's."""
        if rotation == "carrington" or days == 0 or len(cells) == 0:
            return cells
        if rotation != "howard":
            raise ValueError(f"unknown rotation {rotation!r}")
        a, b, c = HOWARD_DEG_PER_DAY
        s2 = np.sin(np.radians(self.lat[cells])) ** 2
        drift = (a + b * s2 + c * s2**2 - CARRINGTON_SIDEREAL_DEG_PER_DAY) * days
        row, col = np.divmod(cells, self.n_lon)
        col = (col + np.rint(drift / self.step).astype(np.int64)) % self.n_lon
        return np.unique(row * self.n_lon + col).astype(np.int32)
