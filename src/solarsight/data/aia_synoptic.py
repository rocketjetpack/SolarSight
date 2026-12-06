"""JSOC AIA synoptic FITS: level 1.5, 1024 px at 2.4"/px, 2-minute cadence, all EUV channels.

Source: https://jsoc1.stanford.edu/data/aia/synoptic/ (README there). JSOC processes the 4096 px
level-1 images to level 1.5 (centred, north up, 0.6"/px), then averages each 4x4 cell of valid
pixels. Values are DN per original 0.6" pixel, NOT per second: ``read`` divides by EXPTIME.
Unlike the Helioviewer JP2s these keep the full dynamic range (no 8-bit floor or ceiling).
Files appear about 7 days after observation. One file: ~0.7-1.3 MB.

Layout: <BASE>/YYYY/MM/DD/HhhMM/AIAYYYYMMDD_HHMM_WWWW.fits, one directory per hour.
Download with ``download.Downloader`` and ``item`` (throughput-limited, parallel, resumable).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.data.archive import listing_frame, nearest  # noqa: F401 (nearest: re-exported)
from solarsight.data.download import DownloadItem, check_prefix

BASE = "https://jsoc1.stanford.edu/data/aia/synoptic"
NAME = re.compile(r'href="(AIA(\d{8})_(\d{4})_(\d{4})\.fits)"')
# QUALITY bits excluded by the training cache's QC (data/processed/*/preprocess_config.json)
EXCLUDE_BITS = (0, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 31)
EXCLUDE_MASK = sum(1 << b for b in EXCLUDE_BITS)


def hour_url(hour: pd.Timestamp) -> str:
    return f"{BASE}/{hour:%Y/%m/%d}/H{hour:%H}00/"


def parse_listing(html: str) -> pd.DataFrame:
    """Files named in one hour directory's HTML listing: name, time (UTC), wavelength."""
    return listing_frame([(n, pd.Timestamp(f"{d} {hm[:2]}:{hm[2:]}", tz="UTC"), int(w))
                          for n, d, hm, w in NAME.findall(html)])


def listing(session, hour: pd.Timestamp) -> pd.DataFrame:
    """Files in one hour directory (empty if JSOC has no such hour)."""
    r = session.get(hour_url(hour), timeout=60)
    if r.status_code == 404:
        return parse_listing("")
    r.raise_for_status()
    return parse_listing(r.text)


def local_path(root: str | Path, name: str, time: pd.Timestamp) -> Path:
    return Path(root) / f"{time:%Y/%m/%d}" / name


def item(name: str, time: pd.Timestamp, root: str | Path) -> DownloadItem:
    """A download of one synoptic file to <root>/YYYY/MM/DD/<name>, checked to be a whole FITS
    file (SIMPLE card, a multiple of 2880 bytes). Fetch with ``download.Downloader``."""
    return DownloadItem(hour_url(time.floor("h")) + name, local_path(root, name, time),
                        check_prefix(b"SIMPLE  =", multiple_of=2880))


@dataclass
class SynopticFrame:
    data: np.ndarray  # DN/s, float32, rows top-down (north up), solar west to the right
    cx: float  # disk centre, 0-based column
    cy: float  # disk centre, 0-based row (top-down)
    radius: float  # px (RSUN_OBS / CDELT1)
    time: pd.Timestamp  # T_OBS
    quality: int


def read(path: str | Path | bytes) -> SynopticFrame | None:
    """One synoptic file (a path, or its bytes, e.g. from a shard store) as DN/s, or None if
    its QUALITY has an excluded bit, it has no exposure, or any pixel is not finite (files
    with clean QUALITY but all-NaN data exist: 2025-12-24 ~09-12 UT in 171 and 193; normal
    files have no NaN, so one bad file would blank an averaged frame)."""
    from io import BytesIO

    from astropy.io import fits

    with fits.open(BytesIO(path) if isinstance(path, bytes) else path) as h:
        hd, d = h[1].header, h[1].data
        quality = int(hd.get("QUALITY", 0))
        if quality & EXCLUDE_MASK or not hd.get("EXPTIME", 0) > 0:
            return None
        size = d.shape[0]
        img = np.asarray(d[::-1], np.float32) / np.float32(hd["EXPTIME"])
        if not np.isfinite(img).all():
            return None
        return SynopticFrame(img, float(hd["CRPIX1"]) - 1, size - float(hd["CRPIX2"]),
                             float(hd["RSUN_OBS"]) / float(hd["CDELT1"]),
                             utc(hd["T_OBS"]), quality)


def utc(value: str) -> pd.Timestamp:
    """A header time as a UTC timestamp (T_OBS comes with or without a trailing Z)."""
    ts = pd.Timestamp(str(value).strip().rstrip("Z"))
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
