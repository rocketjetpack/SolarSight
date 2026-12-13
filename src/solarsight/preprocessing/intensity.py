"""Intensity normalisation of Helioviewer AIA bytes.

Background. AIA records a brightness count per pixel, the data number (DN);
dividing by exposure time gives DN/s. Helioviewer's jp2gen
(hv_aia_list2jp2_gs2.pro with hvs_version5_aia.pro) clips each image to a fixed
DN/s range per channel and maps it to bytes with a log10 curve (sqrt for 171).
The inverse of that mapping recovers DN/s, apart from clipped pixels (bytes 0
and 255 are censored).

Normalisation is relative, per image (cf. SPoCA, Verbeeck et al. 2014): every
frame is divided by its own on-disk median DN/s. This cancels anything that
scales a whole image (instrument degradation, calibration differences, the
solar cycle) and needs no external calibration table, so it applies equally to
a single new image at inference time. The steps, per frame:

1. Level harmonisation (level-1.0 frames only). Helioviewer's level-1.0 and
   level-1.5 files differ in shape, not just scale, for the low-count channels
   (94, 131, 335: darker and wider at level 1.5). Level-1.0 bytes are
   quantile-mapped onto the level-1.5 distribution of the same channel, fitted
   on a window where both levels are interleaved (Apr-Aug 2012).
2. Bytes -> DN/s with the inverse jp2gen curve.
3. y = log10(DN/s / m), m = the frame's on-disk median DN/s.
4. Clip y to per-channel limits [floor, ceil] chosen so censoring happens at the
   same relative level in every frame (the clip limits of individual frames,
   relative to their median, move with degradation).
5. z = (y - mean) / std, with per-channel statistics from training frames.

Every step is a monotonic function of the byte value, so the chain is a
256-entry lookup table per frame.

Early files. Helioviewer's first AIA files (June 2010 - 31 January 2011) were made at
LMSAL with jp2gen 0.8, ``hv_aia_list2jp2_gs.pro`` (22 April 2010) and the setup
``hvs_default_aia.pro`` (v1.0): ``img = (img > 0) < dataMax`` in DN (no exposure
normalisation), then ``bytscl(alog10(img), /nan)`` (sqrt for 171) with no MIN/MAX, so each
image is scaled between its own extremes. Non-positive pixels become -Inf, treated as missing
(byte 0); the data are integer DN, so the scale starts at 1 DN and ends at dataMax, or at the
image maximum (header DATAMAX) when that is lower. ``frame_scaling`` reads this from a file's
embedded header. Checked on the daily sweep's early files (the cache decodes 1,361 frames
this way and excludes 7 more with an unrecognised scaling): the inverted image
reproduces the header's DATAMEDN and DATAMEAN to ~1% for 171, 193, 211 and 304 (median
ratios 0.99-1.01); 94, 131 and 335 to 3-20% (low counts; the later files check no better
there). Their log span is 1.0-1.8x the later setup's (193: 3.74 decades over 255 bytes, not
2.10), so inverting them with HV_SCALING compressed their contrast to as little as 56%.
"""

from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel


@dataclass(frozen=True)
class HelioviewerScaling:
    kind: Literal["log10", "aia171", "sqrt"]
    low: float  # DN/s at byte 0
    high: float  # DN/s at byte 255


# From jp2gen hvs_version5_aia.pro (log channels) and the hard-coded 171 branch of
# hv_aia_list2jp2_gs2.pro: bytscl(((img - 5) > 0.1)^0.5 < 40 > 1).
HV_SCALING: dict[int, HelioviewerScaling] = {
    94: HelioviewerScaling("log10", 0.1, 30.0),
    131: HelioviewerScaling("log10", 0.7, 500.0),
    171: HelioviewerScaling("aia171", 6.0, 1605.0),
    193: HelioviewerScaling("log10", 20.0, 2500.0),
    211: HelioviewerScaling("log10", 7.0, 1500.0),
    304: HelioviewerScaling("log10", 0.8, 250.0),
    335: HelioviewerScaling("log10", 0.4, 80.0),
}

# The setups whose files HV_SCALING describes (later files carry no setup keyword at all).
STANDARD_SETUPS = {"", "hvs_version5.pro", "hvs_version5_aia.pro"}
# The early setup (see the module docstring): hvs_default_aia.pro v1.0, dataMax in DN; sqrt
# for 171, log10 for the others; dataMin 0.
EARLY_SETUP = "hvs_default_aia.pro"
EARLY_DATA_MAX: dict[int, float] = {
    94: 800.0, 131: 1900.0, 171: 3500.0, 193: 5500.0, 211: 3500.0, 304: 3500.0, 335: 3500.0,
}
EARLY_SQRT = {171}

_BYTES = np.arange(256, dtype=np.float64)


class UnknownScaling(ValueError):
    """A Helioviewer file made with a jp2gen setup whose byte scaling isn't known here."""


def frame_scaling(wavelength: int, keywords: dict[str, str]) -> HelioviewerScaling | None:
    """The byte scaling of one Helioviewer file, from its embedded FITS keywords: None for
    the standard files (``HV_SCALING``), a per-file scaling in DN/s for early-setup files.
    Raises ``UnknownScaling`` for any other setup or an early file without EXPTIME."""
    setup = (keywords.get("HV_HVS_DETAILS_FILENAME") or "").strip()
    if setup in STANDARD_SETUPS:
        return None
    if setup != EARLY_SETUP or wavelength not in EARLY_DATA_MAX:
        raise UnknownScaling(f"jp2gen setup {setup!r} for {wavelength} Å")
    try:
        exptime = float(keywords["EXPTIME"])
    except (KeyError, ValueError) as error:
        raise UnknownScaling(f"{setup}: no EXPTIME") from error
    if not exptime > 0:
        raise UnknownScaling(f"{setup}: EXPTIME {exptime}")
    top = EARLY_DATA_MAX[wavelength]
    try:
        datamax = float(keywords.get("DATAMAX", "nan"))
    except ValueError:
        datamax = float("nan")
    if np.isfinite(datamax) and 1.0 < datamax < top:
        top = datamax
    # bytscl: byte b holds the values in [b, b + 1) / 256 of the scaled range; its centre,
    # (b + 0.5) / 256, puts byte 0 at 0.5 / 256 and byte 255 at 255.5 / 256 of the range.
    if wavelength in EARLY_SQRT:  # sqrt(DN) from 0 to sqrt(top)
        root = np.sqrt(top)
        return HelioviewerScaling("sqrt", (0.5 / 256 * root) ** 2 / exptime,
                                  (255.5 / 256 * root) ** 2 / exptime)
    span = np.log10(top)  # log10(DN) from 0 (1 DN) to log10(top)
    return HelioviewerScaling("log10", 10.0 ** (0.5 / 256 * span) / exptime,
                              10.0 ** (255.5 / 256 * span) / exptime)


def scaling_from_columns(kind, low, high) -> HelioviewerScaling | None:
    """A frame's scaling from its cache columns (scale_kind_<w>, scale_low_<w>,
    scale_high_<w>); None (standard) when the kind is empty or missing, as in caches built
    before per-frame scalings."""
    if kind is None or (isinstance(kind, float) and np.isnan(kind)) or kind == "":
        return None
    return HelioviewerScaling(str(kind), float(low), float(high))


def bytes_to_dn_per_s(
    values: np.ndarray, wavelength: int, scaling: HelioviewerScaling | None = None
) -> np.ndarray:
    """Invert Helioviewer's byte scaling: bytes (may be fractional) -> DN/s. ``scaling``
    overrides the channel's standard one (``frame_scaling``)."""
    scaling = HV_SCALING[wavelength] if scaling is None else scaling
    b = np.asarray(values, dtype=np.float64)
    if scaling.kind == "aia171":
        return (1.0 + 39.0 * b / 255.0) ** 2 + 5.0
    if scaling.kind == "sqrt":
        root_low, root_high = np.sqrt(scaling.low), np.sqrt(scaling.high)
        return (root_low + b / 255.0 * (root_high - root_low)) ** 2
    log_low, log_high = np.log10(scaling.low), np.log10(scaling.high)
    return 10.0 ** (log_low + b / 255.0 * (log_high - log_low))


# --- histogram helpers ----------------------------------------------------------


def histogram_quantile(histogram: np.ndarray, q: float) -> float:
    """Quantile of byte data given its 256-bin histogram, interpolated within bins.

    Byte b is treated as uniform on [b - 0.5, b + 0.5], so the result is a
    fractional byte value (sub-byte precision for medians).
    """
    h = np.asarray(histogram, dtype=np.float64)
    total = h.sum()
    if total <= 0:
        raise ValueError("empty histogram")
    cdf = np.concatenate([[0.0], np.cumsum(h)]) / total  # at bin edges -0.5 ... 255.5
    edges = np.arange(257) - 0.5
    return float(np.clip(np.interp(q, cdf, edges), 0.0, 255.0))


def quantile_map(
    source_hist: np.ndarray,
    target_hist: np.ndarray,
    q_low: float = 0.005,
    q_high: float = 0.995,
    steps: int = 199,
) -> np.ndarray:
    """256-entry map byte -> fractional byte so the source distribution matches the target.

    Matched at quantiles between ``q_low`` and ``q_high`` (sparse tails make a
    bin-by-bin match noisy) and interpolated linearly between them; beyond that
    range the end offsets are carried as constant shifts. The result is
    monotonic and within [0, 255].
    """
    qs = np.linspace(q_low, q_high, steps)
    src_q = np.array([histogram_quantile(source_hist, q) for q in qs])
    tgt_q = np.array([histogram_quantile(target_hist, q) for q in qs])
    # Strictly increasing source knots for interpolation.
    src_q, unique = np.unique(src_q, return_index=True)
    tgt_q = np.maximum.accumulate(tgt_q[unique])
    if len(src_q) < 2:
        return _BYTES.copy()
    mapped = np.interp(_BYTES, src_q, tgt_q)
    below, above = _BYTES < src_q[0], _BYTES > src_q[-1]
    mapped[below] = _BYTES[below] + (tgt_q[0] - src_q[0])
    mapped[above] = _BYTES[above] + (tgt_q[-1] - src_q[-1])
    return np.maximum.accumulate(np.clip(mapped, 0.0, 255.0))


def level_shift(source_hist: np.ndarray, target_hist: np.ndarray) -> float:
    """Largest |quantile difference| in bytes between two distributions over 5-95 %."""
    qs = np.linspace(0.05, 0.95, 19)
    return float(
        max(abs(histogram_quantile(target_hist, q) - histogram_quantile(source_hist, q))
            for q in qs)
    )


# --- normalisation ----------------------------------------------------------------


class ChannelNorm(BaseModel):
    """Per-channel normalisation constants (computed from training frames)."""

    floor: float  # clip limit for log10(DN/s / median)
    ceil: float
    mean: float  # of the clipped values on the disk
    std: float


def relative_log(
    wavelength: int,
    median_byte: float,
    harmonization: np.ndarray | None = None,
    scaling: HelioviewerScaling | None = None,
) -> np.ndarray:
    """256-entry table: byte -> log10(DN/s / on-disk median DN/s), before clipping.

    ``median_byte`` is the frame's on-disk median in its own (unharmonised)
    bytes; the median commutes with the monotonic mapping. ``scaling``: the frame's own
    byte scaling when it isn't the channel's standard one (``frame_scaling``).
    """
    b = _BYTES if harmonization is None else np.asarray(harmonization, dtype=np.float64)
    if harmonization is None:
        median = median_byte
    else:
        median = float(np.interp(median_byte, _BYTES, b))
    dn = bytes_to_dn_per_s(b, wavelength, scaling)
    reference = float(bytes_to_dn_per_s(np.array([median]), wavelength, scaling)[0])
    return np.log10(dn / reference)


def build_lut(
    wavelength: int,
    median_byte: float,
    norm: ChannelNorm | None,
    harmonization: np.ndarray | None = None,
    scaling: HelioviewerScaling | None = None,
) -> np.ndarray:
    """256-entry float32 table: Helioviewer byte -> normalised value for the model.

    With ``norm`` None the table holds the unclipped relative log values
    (used to compute the normalisation constants). ``scaling``: see ``relative_log``.
    """
    y = relative_log(wavelength, median_byte, harmonization, scaling)
    if norm is None:
        return y.astype(np.float32)
    y = np.clip(y, norm.floor, norm.ceil)
    return ((y - norm.mean) / norm.std).astype(np.float32)


def fit_channel_norm(
    wavelength: int,
    histograms: np.ndarray,
    median_bytes: np.ndarray,
    harmonizations: list[np.ndarray | None],
    *,
    floor_percentile: float = 99.0,
    ceil_percentile: float = 1.0,
    max_clip_fraction: float = 0.01,
) -> ChannelNorm:
    """Normalisation constants for one channel from per-frame on-disk histograms.

    floor = ``floor_percentile`` over frames of each frame's relative floor
    (byte 0), ceil = ``ceil_percentile`` of each frame's relative ceiling
    (byte 255), so in almost every frame censored pixels sit at or beyond the
    common limits. A channel that degrades strongly (e.g. 335) would then clip a
    large part of its data, so each limit is relaxed until at most
    ``max_clip_fraction`` of the on-disk pixels lie beyond it. mean/std are of
    the clipped values over all on-disk pixels.
    """
    tables = [
        relative_log(wavelength, m, h) for m, h in zip(median_bytes, harmonizations, strict=True)
    ]
    floors = np.array([t[0] for t in tables])
    ceils = np.array([t[255] for t in tables])
    floor = float(np.percentile(floors, floor_percentile))
    ceil = float(np.percentile(ceils, ceil_percentile))

    values = np.concatenate(tables)
    weights = np.concatenate([np.asarray(h, dtype=np.float64) for h in histograms])
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    floor = min(floor, float(np.interp(max_clip_fraction, cumulative, values[order])))
    ceil = max(ceil, float(np.interp(1 - max_clip_fraction, cumulative, values[order])))
    if not floor < 0 < ceil:
        raise ValueError(f"{wavelength}: degenerate clip limits {floor:.3f}, {ceil:.3f}")

    total = sum_y = sum_y2 = 0.0
    for table, histogram in zip(tables, histograms, strict=True):
        y = np.clip(table, floor, ceil)
        h = np.asarray(histogram, dtype=np.float64)
        total += h.sum()
        sum_y += float(h @ y)
        sum_y2 += float(h @ (y * y))
    mean = sum_y / total
    std = float(np.sqrt(max(sum_y2 / total - mean * mean, 1e-12)))
    return ChannelNorm(floor=floor, ceil=ceil, mean=mean, std=std)


# --- degradation (metadata only) ----------------------------------------------------


class DegradationModel:
    """Time-dependent AIA degradation factors from a pinned aiapy correction table.

    Not used for normalisation (relative normalisation cancels it); kept as
    per-frame metadata for drift diagnostics.
    """

    def __init__(self, table_path: str | Path, calibration_version: int = 10):
        from aiapy.calibrate.utils import get_correction_table

        self.table_path = Path(table_path)
        self.calibration_version = calibration_version
        self._table = get_correction_table(source=self.table_path)

    def factor(self, wavelength: int, time: datetime) -> float:
        return _degradation(self, wavelength, time.date().isoformat())


@cache
def _degradation(model: DegradationModel, wavelength: int, day: str) -> float:
    import astropy.units as u
    from aiapy.calibrate import degradation
    from astropy.time import Time

    value = degradation(
        wavelength * u.AA,
        Time(f"{day}T12:00:00"),
        correction_table=model._table,
        calibration_version=model.calibration_version,
    )
    return float(np.squeeze(value.to_value(u.dimensionless_unscaled)))
