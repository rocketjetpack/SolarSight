"""Art material from SolarSight: frames, label polygons, model outputs.

Every frame comes back as float32 in a stated unit, with masks saying which pixels are
backed by data and which were censored by Helioviewer's byte scaling:

- ``relative_log`` (default): log10 of DN/s over the frame's on-disk median. It cancels
  instrument degradation and solar-cycle drift, so frames from 2012 and 2015 look alike
  and sequences don't flicker. 0 is a typical disk pixel; coronal holes sit around -0.5
  to -1, active regions around +0.5 to +1.5 (channel-dependent).
- ``dn_per_s``: approximate linear intensity (Helioviewer bytes inverted). Use this for
  stretches that expect linear data (asinh, MGN).
- ``intensity``: log10 of DN/s corrected for detector degradation (aiapy V10 table, the
  frame's date). One brightness scale for every date, and the clip bounds are the same
  physical brightness in every frame (to within the slow degradation), so per-pixel extremes
  over a stack compare like with like (``solarsight.art.extremes``). The table ends in
  November 2020; later dates keep its last factor.
- ``byte``: the raw Helioviewer byte, 0-255.

Limits to respect (see the skill's ``references/solarsight.md``):

- Helioviewer frames are 8-bit, lossy JPEG2000. Every unit is a 256-step staircase, and
  strong tone curves band. Dither before quantising (``export.quantize``).
- Bytes 0 and 255 are censored: the true value is at or beyond the clip limit. The
  ``censored_low`` / ``censored_high`` masks mark them.
- Level-1.0 frames (early 2012) are harmonised onto level 1.5 exactly as the cache does.

Two sources: the preprocessed cache (registered, 1024 px, fast) and the native JP2s
(4096 px, registered on request). Registration of native frames is done in float, after
the unit conversion, so resampling doesn't re-round to 256 levels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pandas as pd

from solarsight.data.dataset import CacheReader
from solarsight.preprocessing.geometry import (
    DiskGeometry,
    canonical_center,
    canonical_radius,
    radius_grid,
    registration_affine,
)
from solarsight.preprocessing.intensity import bytes_to_dn_per_s, relative_log
from solarsight.preprocessing.labels import rasterize

Unit = Literal["relative_log", "dn_per_s", "intensity", "byte"]
UNITS: tuple[str, ...] = ("relative_log", "dn_per_s", "intensity", "byte")
DEFAULT_CACHE = Path("data/processed/scss_net_v2")
FEATURES = ("coronal_hole", "active_region")
_BYTES = np.arange(256, dtype=np.float64)


# --- affine helpers -------------------------------------------------------------


def _to3(affine: np.ndarray) -> np.ndarray:
    return np.vstack([affine, [0.0, 0.0, 1.0]])


def disk_to_canonical(size: int) -> np.ndarray:
    """2x3 affine: disk-normalised (x, y) -> canonical-grid pixel (column, row)."""
    c0, radius = canonical_center(size), canonical_radius(size)
    return np.array([[radius, 0.0, c0], [0.0, radius, c0]])


def canonical_to_disk(size: int) -> np.ndarray:
    """2x3 affine: canonical-grid pixel (column, row) -> disk-normalised (x, y).

    Use it to bring contours traced on a model or image grid back to resolution-free
    coordinates (e.g. ``fields.isolines`` output -> ``vector.disk_to_page``).
    """
    c0, radius = canonical_center(size), canonical_radius(size)
    return np.array([[1 / radius, 0.0, -c0 / radius], [0.0, 1 / radius, -c0 / radius]])


def apply_affine(affine: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points @ affine[:, :2].T + affine[:, 2]


# --- frames -------------------------------------------------------------------------


@dataclass
class Frame:
    """One channel of one observation, as float32 in ``unit``."""

    data: np.ndarray  # float32 (H, W)
    unit: str
    wavelength: int
    sample_id: str
    time: pd.Timestamp
    registered: bool  # True: canonical grid (disk centred, north up, radius 0.390625 * size)
    valid: np.ndarray  # bool: pixel is backed by source data
    censored_low: np.ndarray  # bool: source byte was 0 (true value at or below the floor)
    censored_high: np.ndarray  # bool: source byte was 255 (at or above Helioviewer's ceiling)
    pixel_from_disk: np.ndarray  # 2x3 affine: disk-normalised (x, y) -> pixel (col, row)
    meta: dict = field(default_factory=dict)  # provenance for the ledger

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape  # type: ignore[return-value]

    def to_pixels(self, polygon) -> np.ndarray:
        """Disk-normalised polygon vertices -> (N, 2) pixel (column, row) in this frame."""
        return apply_affine(self.pixel_from_disk, polygon)

    def _canonical(self) -> bool:
        h, w = self.data.shape
        return h == w and np.array_equal(self.pixel_from_disk, disk_to_canonical(h))

    def radius(self) -> np.ndarray:
        """Distance from disk centre in solar radii for every pixel."""
        h, w = self.data.shape
        if self._canonical():  # the cached canonical grid (the same values)
            return radius_grid(h).copy()
        inverse = cv2.invertAffineTransform(self.pixel_from_disk)
        yy, xx = np.mgrid[0:h, 0:w]
        x = inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]
        y = inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]
        return np.hypot(x, y).astype(np.float32)

    def on_disk(self, max_radius: float = 1.0) -> np.ndarray:
        r = radius_grid(self.data.shape[0]) if self._canonical() else self.radius()
        return r <= max_radius

    def provenance(self) -> dict:
        """JSON-able description of where this frame came from and how it was converted.

        Censoring is reported on and off the disk separately: off the limb a large share
        of pixels sits at Helioviewer's floor, while on the disk almost none do.
        """
        disk = self.on_disk()
        off = ~disk & self.valid

        def frac(mask, where):
            return float(mask[where].mean()) if where.any() else 0.0

        return {
            "sample_id": self.sample_id,
            "time": self.time.isoformat(),
            "wavelength_angstrom": self.wavelength,
            "unit": self.unit,
            "registered": self.registered,
            "shape": list(self.data.shape),
            "censored_low_on_disk": frac(self.censored_low, disk),
            "censored_high_on_disk": frac(self.censored_high, disk),
            "censored_low_off_disk": frac(self.censored_low, off),
            **self.meta,
        }


def _utc(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def carrington_windows(start_rotation: int, count: int = 1) -> list[tuple]:
    """(rotation number, start, end) UTC timestamps for Carrington rotations, for picking
    one rotation's dates: ``archive.sample_ids(start=s, end=e)``. Needs sunpy."""
    from sunpy.coordinates.sun import carrington_rotation_time

    out = []
    for n in range(start_rotation, start_rotation + count):
        s = pd.Timestamp(carrington_rotation_time(n).isot, tz="UTC")
        e = pd.Timestamp(carrington_rotation_time(n + 1).isot, tz="UTC")
        out.append((n, s, e))
    return out


def _resolve(path: str | Path, cache_dir: Path) -> Path:
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    # Paths in the cache metadata are relative to the repository root.
    for base in [cache_dir.resolve(), *cache_dir.resolve().parents]:
        if (base / path).exists():
            return base / path
    return path


class SolarArchive:
    """Read access to SolarSight's frames and labels for art-making.

    >>> archive = SolarArchive()                       # data/processed/scss_net_v2
    >>> frame = archive.frame("2014_01_03__00_00_11_34", 193)            # 1024 px, cache
    >>> big = archive.frame("2014_01_03__00_00_11_34", 193, size=4096)   # native JP2
    """

    def __init__(
        self, cache_dir: str | Path = DEFAULT_CACHE, frame_store: str | Path | None = None
    ):
        self.cache_dir = Path(cache_dir)
        self.reader = CacheReader(self.cache_dir)
        paths = self.reader.metadata.get("config", {}).get("paths", {})
        store = frame_store if frame_store is not None else paths.get("frame_store")
        self.frame_store = _resolve(store, self.cache_dir) if store is not None else None
        self._row = {sid: i for i, sid in enumerate(self.reader.samples["sample_id"])}
        self._degradation = None

    @property
    def samples(self) -> pd.DataFrame:
        """One row per observation: sample_id, time, split, available_<wl>, has_<feature>, ..."""
        return self.reader.samples

    @property
    def wavelengths(self) -> list[int]:
        return list(self.reader.wavelengths)

    @property
    def cache_size(self) -> int:
        return int(self.reader.cache_size)

    def sample_ids(
        self,
        *,
        wavelength: int | None = None,
        feature: str | None = None,
        split: str | None = None,
        start=None,
        end=None,
    ) -> list[str]:
        """Sample ids in time order, optionally only those with a channel, a label or a split,
        and observed in [start, end). ``start``/``end`` accept strings or timestamps; naive
        values are taken as UTC (``samples["time"]`` is UTC-aware, so comparing it with a naive
        ``pd.Timestamp`` raises a TypeError)."""
        s = self.samples.sort_values("time")
        times = pd.to_datetime(s["time"], utc=True)
        keep = pd.Series(True, index=s.index)
        if start is not None:
            keep &= times >= _utc(start)
        if end is not None:
            keep &= times < _utc(end)
        s = s[keep]
        if wavelength is not None:
            s = s[s[f"available_{wavelength}"].astype(bool)]
        if feature is not None:
            s = s[s[f"has_{feature}"].astype(bool)]
        if split is not None:
            s = s[s["split"] == split]
        return s["sample_id"].tolist()

    def row(self, sample_id: str) -> pd.Series:
        try:
            return self.samples.iloc[self._row[sample_id]]
        except KeyError:
            raise KeyError(f"unknown sample id {sample_id!r}") from None

    # -- unit conversion

    def degradation(self, wavelength: int, time: pd.Timestamp) -> float:
        """aiapy degradation factor (V10 table) for a channel on a date; cached per day."""
        if self._degradation is None:
            from solarsight.art.extremes import DEGRADATION_TABLE
            from solarsight.preprocessing.intensity import DegradationModel

            self._degradation = DegradationModel(DEGRADATION_TABLE, 10)
        return self._degradation.factor(wavelength, time.to_pydatetime())

    def table(self, sample_id: str, wavelength: int, unit: Unit = "relative_log") -> np.ndarray:
        """256-entry float64 table: Helioviewer byte -> ``unit`` for this frame."""
        if unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
        if unit == "byte":
            return _BYTES.copy()
        row = self.row(sample_id)
        level = float(row[f"level_{wavelength}"])
        scaling = CacheReader.scaling(row, wavelength)  # early files have their own
        harmonization = None
        if (scaling is None and level == 1.0
                and self.reader.harmonization.get(wavelength) is not None):
            harmonization = np.asarray(self.reader.harmonization[wavelength], dtype=np.float64)
        if unit == "dn_per_s":
            b = _BYTES if harmonization is None else harmonization
            return bytes_to_dn_per_s(b, wavelength, scaling)
        if unit == "intensity":
            from solarsight.art.extremes import intensity_table

            return intensity_table(wavelength, harmonization,
                                   self.degradation(wavelength, pd.Timestamp(row["time"])),
                                   scaling)
        median = float(row[f"median_byte_{wavelength}"])
        if not np.isfinite(median):
            raise ValueError(f"{sample_id} {wavelength} Å: no on-disk median (channel missing)")
        return relative_log(wavelength, median, harmonization, scaling)

    # -- frames

    def frame(
        self,
        sample_id: str,
        wavelength: int,
        *,
        size: int | None = None,
        unit: Unit = "relative_log",
        registered: bool = True,
        source: Literal["auto", "cache", "native"] = "auto",
        interpolation: int = cv2.INTER_LINEAR,
    ) -> Frame:
        """One channel as float32 in ``unit``.

        ``size`` defaults to the cache size (1024). Registered frames up to the cache size
        come from the cache; larger ones, and unregistered ones, are decoded from the
        native JP2 (4096 px) at the smallest JPEG2000 level that still covers ``size``.
        """
        if wavelength not in self.reader.wavelengths:
            raise ValueError(f"no {wavelength} Å channel; have {self.reader.wavelengths}")
        row = self.row(sample_id)
        if not bool(row[f"available_{wavelength}"]):
            raise ValueError(f"{sample_id}: {wavelength} Å not available (missing or failed QC)")
        size = self.cache_size if size is None else int(size)
        use_cache = source == "cache" or (
            source == "auto" and registered and size <= self.cache_size
        )
        if use_cache:
            if not registered:
                raise ValueError("cache frames are always registered; use source='native'")
            return self._cache_frame(sample_id, wavelength, size, unit)
        return self._native_frame(sample_id, wavelength, size, unit, registered, interpolation)

    def _cache_frame(self, sample_id: str, wavelength: int, size: int, unit: Unit) -> Frame:
        row = self.row(sample_id)
        c = self.reader.wavelengths.index(wavelength)
        raw = np.asarray(self.reader.images[int(row["sample_index"]), c])
        table = self.table(sample_id, wavelength, unit)
        data = table[raw].astype(np.float32)
        low, high = raw == 0, raw == 255
        valid = np.ones(raw.shape, dtype=bool)
        if size != raw.shape[0]:
            if size > raw.shape[0]:
                raise ValueError(f"cache holds {raw.shape[0]} px; use source='native' for {size}")
            data = cv2.resize(data, (size, size), interpolation=cv2.INTER_AREA)
            low = cv2.resize(low.astype(np.float32), (size, size),
                             interpolation=cv2.INTER_AREA) > 0.5
            high = cv2.resize(high.astype(np.float32), (size, size),
                              interpolation=cv2.INTER_AREA) > 0.5
            valid = np.ones((size, size), dtype=bool)
        return Frame(
            data=data, unit=unit, wavelength=wavelength, sample_id=sample_id,
            time=pd.Timestamp(row["time"]), registered=True, valid=valid,
            censored_low=low, censored_high=high, pixel_from_disk=disk_to_canonical(size),
            meta={
                "source": "cache",
                "cache_dir": str(self.cache_dir),
                "cache_size": int(raw.shape[0]),
                "frame": str(row[f"frame_{wavelength}"]),
                "processing_level": float(row[f"level_{wavelength}"]),
                "median_byte": float(row[f"median_byte_{wavelength}"]),
                "note": "cache bytes were registered in uint8 by the preprocessing",
            },
        )

    def _native_frame(
        self, sample_id: str, wavelength: int, size: int, unit: Unit, registered: bool,
        interpolation: int,
    ) -> Frame:
        from solarsight.data.frame_store import FrameStore
        from solarsight.preprocessing.decode import decode_jp2
        from solarsight.preprocessing.frame import reduction_level

        if self.frame_store is None:
            raise ValueError("no frame store configured; pass frame_store=")
        row = self.row(sample_id)
        rel = str(row[f"frame_{wavelength}"])
        store = FrameStore(self.frame_store)
        stored = store.load(rel)
        if stored is None:
            raise FileNotFoundError(f"{rel}: not in the frame store at {self.frame_store}")
        header = stored.header
        level = reduction_level(header.width, size)
        raw = decode_jp2(store.root / rel, reduce=level)
        table = self.table(sample_id, wavelength, unit)
        data = table[raw].astype(np.float32)
        low, high = raw == 0, raw == 255
        geometry = DiskGeometry.from_header(header)
        meta = {
            "source": "native_jp2",
            "frame": rel,
            "frame_store": str(self.frame_store),
            "native_size": [header.width, header.height],
            "decode_level": level,
            "processing_level": float(row[f"level_{wavelength}"]),
            "median_byte": float(row[f"median_byte_{wavelength}"]),
            "date_obs": str(header.date_obs),
        }
        if not registered:
            canonical_from_pixel = registration_affine(geometry, size, level)
            pixel_from_canonical = cv2.invertAffineTransform(canonical_from_pixel)
            pixel_from_disk = (_to3(pixel_from_canonical) @ _to3(disk_to_canonical(size)))[:2]
            return Frame(
                data=data, unit=unit, wavelength=wavelength, sample_id=sample_id,
                time=pd.Timestamp(row["time"]), registered=False,
                valid=np.ones(raw.shape, dtype=bool), censored_low=low, censored_high=high,
                pixel_from_disk=pixel_from_disk, meta=meta,
            )

        affine = registration_affine(geometry, size, level)
        warp = dict(dsize=(size, size), flags=interpolation, borderMode=cv2.BORDER_CONSTANT)
        floor = float(table[0])
        out = cv2.warpAffine(data, affine, borderValue=floor, **warp)
        covered = cv2.warpAffine(np.ones(raw.shape, np.float32), affine, borderValue=0.0, **warp)
        low_w = cv2.warpAffine(low.astype(np.float32), affine, borderValue=0.0, **warp) > 0.5
        high_w = cv2.warpAffine(high.astype(np.float32), affine, borderValue=0.0, **warp) > 0.5
        meta["registration"] = "float warp after unit conversion"
        meta["interpolation"] = int(interpolation)
        return Frame(
            data=out, unit=unit, wavelength=wavelength, sample_id=sample_id,
            time=pd.Timestamp(row["time"]), registered=True, valid=covered > 0.999,
            censored_low=low_w, censored_high=high_w, pixel_from_disk=disk_to_canonical(size),
            meta=meta,
        )

    # -- labels

    def labels(self, sample_id: str) -> dict[str, list[np.ndarray]]:
        """Label polygons by feature, as (N, 2) arrays in disk-normalised coordinates.

        Disk-normalised means (x, y) in solar radii from disk centre, x to the right (east
        to west on screen), y down (north up on screen). Resolution-independent: map them
        with ``Frame.to_pixels`` or ``disk_to_canonical(size)``; for vector output use them
        directly, with no raster round-trip.
        """
        self.row(sample_id)  # raises for unknown ids
        by_feature = self.reader.labels.get(sample_id, {})
        return {
            feature: [np.asarray(p, dtype=np.float64) for p in polygons if len(p) >= 3]
            for feature, polygons in by_feature.items()
        }

    def label_mask(self, sample_id: str, feature: str, size: int | None = None) -> np.ndarray:
        """bool mask of ``feature`` on the canonical grid (empty if not labelled)."""
        size = self.cache_size if size is None else int(size)
        polygons = [p.tolist() for p in self.labels(sample_id).get(feature, [])]
        return rasterize(polygons, size) > 0


# --- model outputs -------------------------------------------------------------------


@lru_cache(maxsize=8)
def _dataset(cache_dir: str, split: str, config_json: str):
    from solarsight.config import DataConfig
    from solarsight.data.dataset import ScssNetDataset

    return ScssNetDataset(cache_dir, split, DataConfig.model_validate_json(config_json))


def model_input(run, sample_id: str, cache_dir: str | Path | None = None):
    """The exact (C, H, W) tensor the run's model sees for ``sample_id`` (no augmentation).

    Works for any split, including 'excluded' and 'buffer'.
    """
    cache = str(cache_dir if cache_dir is not None else run.data_config.cache)
    reader = CacheReader(cache)
    matches = np.flatnonzero(reader.samples["sample_id"].to_numpy() == sample_id)
    if len(matches) == 0:
        raise KeyError(f"unknown sample id {sample_id!r}")
    split = str(reader.samples.iloc[int(matches[0])]["split"])
    dataset = _dataset(cache, split, run.data_config.model_dump_json())
    ids = dataset.reader.samples.loc[dataset.indices, "sample_id"].to_numpy()
    position = int(np.flatnonzero(ids == sample_id)[0])
    return dataset[position]["image"]


def activations(run, sample_id: str, cache_dir: str | Path | None = None):
    """Every encoder/decoder stage output for one sample (``visualization.activations.Trace``).

    Runs in float32 on the model's device. ``trace.encoder[i]`` has shape (1, C, h, w).
    """
    from solarsight.visualization.activations import capture

    return capture(run.model.float(), model_input(run, sample_id, cache_dir))


OFF_DISK_LOGIT = -30.0  # sigmoid ~ 1e-13: "not this feature"
_LOSS_RADIUS = object()


def logit_maps(
    run, sample_id: str, *, size: int | None = None, cache_dir: str | Path | None = None,
    max_radius: float | None | object = _LOSS_RADIUS,
) -> dict[str, np.ndarray]:
    """Per-feature logits, float32 (S, S) on the canonical grid.

    Most runs work at 512 px. For larger ``size`` the logits are upsampled bicubically
    before any sigmoid, which keeps boundaries smooth; thresholding an upsampled
    probability map instead gives blocky edges.

    Beyond ``max_radius`` (default: the run's ``loss_max_radius``, 1.0 R_sun) the network
    was never trained and its inputs are fill values, so its output there is meaningless:
    contours drawn from raw logits loop around the limb and the frame edge. Those pixels
    are set to ``OFF_DISK_LOGIT``. Pass ``max_radius=None`` for the raw output (and say so
    in the ledger).
    """
    from solarsight.preprocessing.geometry import radius_grid

    if max_radius is _LOSS_RADIUS:
        max_radius = float(getattr(run.data_config, "loss_max_radius", 1.0))
    trace = activations(run, sample_id, cache_dir)
    logits = trace.logits[0].detach().float().cpu().numpy()
    out = {}
    for f, feature in enumerate(run.data_config.features):
        z = logits[f]
        if size is not None and size != z.shape[-1]:
            z = cv2.resize(z, (size, size), interpolation=cv2.INTER_CUBIC)
        if max_radius is not None:
            z = np.where(radius_grid(z.shape[-1]) <= max_radius, z, OFF_DISK_LOGIT)
        out[feature] = z.astype(np.float32)
    return out


def sigmoid(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))).astype(np.float32)


def probability_maps(
    run, sample_id: str, *, size: int | None = None, cache_dir: str | Path | None = None,
    max_radius: float | None | object = _LOSS_RADIUS,
) -> dict[str, np.ndarray]:
    """Per-feature probabilities in [0, 1] (sigmoid of ``logit_maps``; 0 off the disk).

    Computed in float32; the run's metrics.json used bf16, so values differ slightly.
    Threshold with ``run.thresholds[feature]`` to match the run's chosen operating point.
    """
    maps = logit_maps(run, sample_id, size=size, cache_dir=cache_dir, max_radius=max_radius)
    return {f: sigmoid(z) for f, z in maps.items()}
