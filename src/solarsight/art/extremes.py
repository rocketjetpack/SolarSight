"""Per-pixel extremes over many frames, with clipped (censored) values handled as such.

Darkest Pass and When take, at every pixel of a fixed disk grid, the minimum or maximum over
a stack of frames and the frame where it happened. Helioviewer's 8-bit bytes clip at both
ends: byte 0 means "at or below the floor", byte 255 "at or above the ceiling". A clipped
observation is a bound, not a value, so:

- the extreme's value is the extreme of the observations, clipped ones at their bound;
- ``censored`` marks pixels whose extreme is a clipped observation: the true extreme is at
  least that dark (min) or bright (max), and *when* it happened is unknown, because every
  clipped day ties;
- ``arg`` is the frame of the extreme among unclipped observations only (where the pixel has
  any); ``arg_censored_first`` / ``arg_censored_last`` bound the clipped days.

Values should be in a unit where the clip bound is the same physical brightness in every
frame (``intensity``: DN/s corrected for detector degradation, see ``intensity_table``).
In ``relative_log`` (brightness over the frame's disk median) the bound moves with each
frame's median, which turns one clipped region into plateaus at different levels and lets
the disk's median on a given day, rather than the pixel, decide the extreme.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from solarsight.preprocessing.intensity import bytes_to_dn_per_s

# aiapy's V10 degradation table, shipped in the repository (ends November 2020)
DEGRADATION_TABLE = (Path(__file__).resolve().parents[3] / "data" / "calibration"
                     / "aiapy.aia_V10_20201119_190000_response_table.txt")


def intensity_table(wavelength: int, harmonization: np.ndarray | None,
                    degradation: float, scaling=None) -> np.ndarray:
    """256-entry float64 table: Helioviewer byte -> log10(DN/s / degradation).

    ``degradation`` is the aiapy factor for the frame's date (1 at launch, falling as the
    detector ages); dividing by it puts every date on the same brightness scale.
    ``harmonization`` maps level-1.0 bytes onto level-1.5 bytes, as in the caches;
    ``scaling`` is the frame's own byte scaling (early files; see intensity.frame_scaling).
    """
    b = np.arange(256, dtype=np.float64) if harmonization is None else np.asarray(
        harmonization, dtype=np.float64)
    return np.log10(bytes_to_dn_per_s(b, wavelength, scaling) / float(degradation))


@dataclass
class ExtremeStack:
    """Running per-pixel minimum or maximum over frames, censoring-aware.

    Call ``update(values, censored, index)`` once per frame (``values`` float, ``censored``
    bool: the pixel's byte was clipped on the side that matters, 0 for a minimum, 255 for a
    maximum; ``valid`` False where the frame has no data). Frames may arrive in any order;
    ``index`` identifies the frame (e.g. its position in a time list).
    """

    shape: tuple[int, int]
    kind: str = "min"  # "min" or "max"
    value: np.ndarray = field(init=False)
    censored: np.ndarray = field(init=False)
    arg: np.ndarray = field(init=False)
    clean_value: np.ndarray = field(init=False)
    arg_censored_first: np.ndarray = field(init=False)
    arg_censored_last: np.ndarray = field(init=False)
    n: np.ndarray = field(init=False)
    n_censored: np.ndarray = field(init=False)

    def __post_init__(self):
        if self.kind not in ("min", "max"):
            raise ValueError("kind must be 'min' or 'max'")
        start = np.inf if self.kind == "min" else -np.inf
        self.value = np.full(self.shape, start, np.float32)        # extreme incl. clipped
        self.censored = np.zeros(self.shape, bool)                   # extreme is a bound
        self.clean_value = np.full(self.shape, start, np.float32)  # extreme of unclipped
        self.arg = np.full(self.shape, -1, np.int32)                 # frame of clean extreme
        self.arg_censored_first = np.full(self.shape, -1, np.int32)
        self.arg_censored_last = np.full(self.shape, -1, np.int32)
        self.n = np.zeros(self.shape, np.int32)
        self.n_censored = np.zeros(self.shape, np.int32)

    def _beyond(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a < b if self.kind == "min" else a > b

    def update(self, values: np.ndarray, censored: np.ndarray, index: int,
               valid: np.ndarray | None = None) -> None:
        values = np.asarray(values, np.float32)
        censored = np.asarray(censored, bool)
        ok = np.ones(self.shape, bool) if valid is None else np.asarray(valid, bool)
        self.n += ok
        # clean (unclipped) extreme and its frame; ties go to the earliest frame, so the
        # result does not depend on the order frames arrive in
        clean = ok & ~censored
        better = clean & (self._beyond(values, self.clean_value) | (
            (values == self.clean_value) & ((self.arg < 0) | (index < self.arg))))
        self.clean_value[better] = values[better]
        self.arg[better] = index
        # clipped observations: the earliest and latest clipped frames
        cen = ok & censored
        self.n_censored += cen
        first = cen & ((self.arg_censored_first < 0) | (index < self.arg_censored_first))
        self.arg_censored_first[first] = index
        last = cen & (index > self.arg_censored_last)
        self.arg_censored_last[last] = index
        # overall extreme: a clipped bound beyond (or equal to) the current extreme wins,
        # because the true value is at least as extreme as the bound
        beats = cen & ~self._beyond(self.value, values)
        wins = (clean & self._beyond(values, self.value)) | beats
        self.value[wins] = values[wins]
        self.censored[wins] = cen[wins]

    def merge(self, other: ExtremeStack) -> ExtremeStack:
        """Combine with a stack of the same kind and shape built over other frames (with
        indices from the same numbering). Same result as updating one stack with all."""
        if other.kind != self.kind or other.shape != self.shape:
            raise ValueError("stacks differ in kind or shape")
        better = (other.arg >= 0) & (self._beyond(other.clean_value, self.clean_value) | (
            (other.clean_value == self.clean_value) & ((self.arg < 0) | (other.arg < self.arg))))
        self.clean_value[better] = other.clean_value[better]
        self.arg[better] = other.arg[better]
        first = (other.arg_censored_first >= 0) & (
            (self.arg_censored_first < 0) | (other.arg_censored_first < self.arg_censored_first))
        self.arg_censored_first[first] = other.arg_censored_first[first]
        last = other.arg_censored_last > self.arg_censored_last
        self.arg_censored_last[last] = other.arg_censored_last[last]
        self.n += other.n
        self.n_censored += other.n_censored
        beats = other.censored & ~self._beyond(self.value, other.value)
        wins = (~other.censored & self._beyond(other.value, self.value)) | beats
        # a clean tie keeps whatever censoring self has; a censored tie marks censored
        self.value[wins] = other.value[wins]
        self.censored[wins] = other.censored[wins]
        return self

    def date_known(self) -> np.ndarray:
        """Pixels whose extreme is an unclipped observation (its frame is ``arg``)."""
        return (~self.censored) & (self.arg >= 0)


def degradation_factors(wavelength: int, times: list[datetime],
                        table_path: str | Path = DEGRADATION_TABLE,
                        calibration_version: int = 10) -> np.ndarray:
    """aiapy degradation factor per time (cached per day). The V10 table ends in November
    2020; later dates get its last value, so post-2020 brightness is not corrected."""
    from solarsight.preprocessing.intensity import DegradationModel

    model = DegradationModel(table_path, calibration_version)
    return np.array([model.factor(wavelength, t) for t in times], dtype=np.float64)


def degradation_by_day(wavelength: int, start, end, pad_days: int = 2) -> dict:
    """{day: aiapy degradation factor} for every day from ``start`` to ``end`` (pandas
    Timestamps; keys are their midnights, in their timezone), ``pad_days`` either side: look
    up a frame's factor with ``table[time.normalize()]``."""
    import pandas as pd

    pad = pd.Timedelta(days=pad_days)
    days = pd.date_range(start.normalize() - pad, end.normalize() + pad)
    return dict(zip(days, degradation_factors(wavelength, [d.to_pydatetime() for d in days])))
