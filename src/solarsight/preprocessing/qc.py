"""Frame quality checks: header sanity, QUALITY bits and image statistics.

Nothing is dropped silently. Checks produce flags; only flags listed in the
config's exclusion settings make a frame unavailable, and every flag is listed
in the QC report and contact sheets.

Missing data is detected from the FITS header (MISSVALS, the count of missing
pixels), not from the image: on Helioviewer frames, zero-valued regions on the
disk are almost always coronal-hole interiors clipped at the dark limit.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from solarsight.models.helioviewer import HelioviewerJP2Header
from solarsight.preprocessing.geometry import radius_grid

QUICKLOOK_BIT = 30  # set on essentially every Helioviewer AIA frame

# Level-1 QUALITY bits for AIA, from the JSOC AIA/SDO FITS Keyword Document
# (AIA02840 Rev. K, Appendix 3, "HMI and AIA Level 1 Quality Definition").
# Bit 0 is the low bit (0x01). HMI-only conditions are omitted.
QUALITY_BIT_MEANINGS: dict[int, str] = {
    0: "flatfield data not available",
    1: "orbit data not available",
    2: "ancillary science data not available",
    3: "master pointing data not available",
    4: "limb fit not acceptable",
    8: "missing pixels (MISSVALS > 0)",
    9: "missing pixels > 1%",
    10: "missing pixels > 5%",
    11: "missing pixels > 25%",
    12: "spacecraft not in science pointing mode",
    13: "spacecraft eclipse flag set",
    14: "spacecraft sun-presence flag not set",
    15: "spacecraft safe-mode flag set",
    16: "dark image",
    17: "AIA image-stabilisation (ISS) loop open",
    18: "AIA calibration image",
    20: "AIA focus out of range",
    21: "AIA onboard image-quality register flag set",
    30: "quicklook image",
    31: "image not available",
}


def describe_flag(flag: str) -> str:
    """Human-readable meaning of a frame flag (QUALITY bits are expanded)."""
    if flag.startswith("quality_bit_"):
        bit = int(flag.removeprefix("quality_bit_"))
        return f"QUALITY bit {bit}: {QUALITY_BIT_MEANINGS.get(bit, 'undefined')}"
    return FLAG_MEANINGS.get(flag, flag)


FLAG_MEANINGS: dict[str, str] = {
    "header_size": "image size differs from the expected size",
    "header_center": "disk centre far from the array centre",
    "header_radius": "solar radius out of range",
    "header_cdelt": "plate scale out of range",
    "missing_pixels": "header reports missing pixels (MISSVALS > 0)",
    "sha256_mismatch": "file differs from its stored checksum",
    "inversion_outlier": "brightness scaling differs from similar frames (inversion ratio)",
    "brightness_outlier": "on-disk median far from the 27-day rolling median",
    "saturation": "more than 0.5% of the disk saturated",
}

# Radius (solar radii) of the region used for on-disk statistics and normalisation.
DISK_STATS_RADIUS = 0.95


def header_flags(
    header: HelioviewerJP2Header,
    *,
    expected_size: int = 4096,
    center_tolerance_px: float = 50.0,
    radius_range: tuple[float, float] = (1550.0, 1650.0),
    cdelt_range: tuple[float, float] = (0.598, 0.602),
) -> list[str]:
    flags = []
    if (header.width, header.height) != (expected_size, expected_size):
        flags.append("header_size")
    centre = (expected_size + 1) / 2  # FITS 1-based centre of the array
    if max(abs(header.crpix1 - centre), abs(header.crpix2 - centre)) > center_tolerance_px:
        flags.append("header_center")
    if not radius_range[0] <= header.r_sun_pixels <= radius_range[1]:
        flags.append("header_radius")
    if not (
        cdelt_range[0] <= header.cdelt1 <= cdelt_range[1]
        and cdelt_range[0] <= header.cdelt2 <= cdelt_range[1]
    ):
        flags.append("header_cdelt")
    return flags


def keyword_int(keywords: dict[str, str], name: str) -> int | None:
    try:
        return int(float(keywords[name]))
    except (KeyError, ValueError):
        return None


def keyword_flags(keywords: dict[str, str]) -> list[str]:
    """Flags from FITS keywords beyond the validated header model."""
    missing = keyword_int(keywords, "MISSVALS")
    return ["missing_pixels"] if missing else []


def quality_bits(quality: int | None, expected: Iterable[int] = (QUICKLOOK_BIT,)) -> list[int]:
    """Set bits of the QUALITY word, excluding the expected ones."""
    if not quality:
        return []
    expected = set(expected)
    return [bit for bit in range(32) if quality >> bit & 1 and bit not in expected]


def disk_histogram(image: np.ndarray) -> np.ndarray:
    """256-bin histogram (int64) of a registered uint8 frame within DISK_STATS_RADIUS."""
    disk = radius_grid(image.shape[0]) < DISK_STATS_RADIUS
    return np.bincount(image[disk], minlength=256).astype(np.int64)


def image_stats(image: np.ndarray, histogram: np.ndarray | None = None) -> dict[str, float]:
    """Statistics of a registered uint8 frame on the canonical grid."""
    from solarsight.preprocessing.intensity import histogram_quantile

    if histogram is None:
        histogram = disk_histogram(image)
    total = histogram.sum()
    r = radius_grid(image.shape[0])
    off_limb = image[(r > 1.05) & (r < 1.2)]
    return {
        "disk_median": histogram_quantile(histogram, 0.5),
        "disk_p01": histogram_quantile(histogram, 0.01),
        "disk_p99": histogram_quantile(histogram, 0.99),
        "disk_frac_floor": float(histogram[0] / total),  # clipped at the dark limit
        "disk_frac_255": float(histogram[255] / total),  # clipped at the bright limit
        "off_limb_median": float(np.median(off_limb)),
    }


def flag_outliers(
    frames: pd.DataFrame,
    *,
    window_days: float = 27.0,
    z_threshold: float = 4.0,
    saturation_fraction: float = 0.005,
) -> pd.Series:
    """Statistical flags per frame, as ';'-joined strings.

    ``frames`` needs columns wavelength, lvl_num, date_obs (datetime),
    disk_median and disk_frac_255. The disk median is compared with a centred
    rolling median of the same channel and processing level (the two levels
    differ systematically); one solar rotation is long enough to average over
    feature content but short compared with instrument degradation.
    """
    flags = pd.Series("", index=frames.index, dtype=object)
    window = pd.Timedelta(days=window_days)

    for _, group in frames.groupby(["wavelength", frames["lvl_num"].fillna(-1)]):
        group = group.sort_values("date_obs")
        series = group.set_index("date_obs")["disk_median"]
        median = series.rolling(window, center=True, min_periods=5).median()
        deviation = (series - median).abs()
        mad = deviation.rolling(window, center=True, min_periods=5).median()
        robust_sigma = (1.4826 * mad).clip(lower=1.0)  # at least 1 byte
        z = ((series - median) / robust_sigma).to_numpy()
        for index, value in zip(group.index, z, strict=True):
            if np.isfinite(value) and abs(value) > z_threshold:
                flags[index] = _join(flags[index], "brightness_outlier")

    saturated = frames["disk_frac_255"] > saturation_fraction
    flags[saturated] = flags[saturated].map(lambda f: _join(f, "saturation"))
    return flags


def _join(existing: str, flag: str) -> str:
    return f"{existing};{flag}" if existing else flag
