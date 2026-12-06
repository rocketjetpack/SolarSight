"""Helioviewer's static JP2 archive: 4096 px AIA frames as plain files.

Source: https://helioviewer.org/jp2/AIA/YYYY/MM/DD/<wavelength>/, one file every ~36 s per
channel (~2,430 a day), fixed-rate JPEG2000 of ~1.08 MB each; names carry the observation time
(YYYY_MM_DD__HH_MM_SS_mmm__SDO_AIA_AIA_<wl>.jp2). Same images as the API's getJP2Image, but
fetched as files: one listing per channel and day instead of two API calls per frame.

8-bit with Helioviewer's byte scaling: solarsight.preprocessing.intensity.bytes_to_dn_per_s
inverts it, and bytes 0 and 255 are bounds, not values. Each file carries its FITS keywords
(solarsight.preprocessing.decode.read_embedded_fits_keywords), so no API sidecar is needed.
Checked against JSOC synoptic DN/s on 2024-05-10 (art/rotation/journal.md): median log10 ratio
within 0.004 for 171, 193 and 304 A.

Local layout: <root>/aia/<wl>/<YYYY>/<MM>/<name> (the frame store's layout; keep it under its
own root, apart from the training frame store and its manifests).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from solarsight.data.archive import listing_frame
from solarsight.data.download import DownloadItem, check_prefix

BASE = "https://helioviewer.org/jp2/AIA"
NAME = re.compile(r'href="((\d{4})_(\d{2})_(\d{2})__(\d{2})_(\d{2})_(\d{2})_(\d{2,3})__SDO_AIA_AIA_'
                  r'(\d+)\.jp2)"')
JP2_SIGNATURE = b"\x00\x00\x00\x0cjP  \r\n\x87\n"


def day_url(day: pd.Timestamp, wavelength: int) -> str:
    return f"{BASE}/{day:%Y/%m/%d}/{wavelength}/"


def parse_listing(html: str) -> pd.DataFrame:
    """Files named in one channel-day directory listing: name, time (UTC), wavelength."""
    return listing_frame([(m[0], pd.Timestamp(f"{m[1]}-{m[2]}-{m[3]} {m[4]}:{m[5]}:{m[6]}.{m[7]}",
                                              tz="UTC"), int(m[8]))
                          for m in NAME.findall(html)])


def listing(session, day: pd.Timestamp, wavelength: int) -> pd.DataFrame:
    """Files for one channel and day (empty if the archive has no such directory)."""
    r = session.get(day_url(day, wavelength), timeout=60)
    if r.status_code == 404:
        return parse_listing("")
    r.raise_for_status()
    return parse_listing(r.text)


def local_path(root: str | Path, name: str, time: pd.Timestamp, wavelength: int) -> Path:
    return Path(root) / "aia" / str(wavelength) / f"{time:%Y}" / f"{time:%m}" / name


def item(name: str, time: pd.Timestamp, wavelength: int, root: str | Path) -> DownloadItem:
    """A download of one archive file, checked to be a JP2 file of a plausible size."""
    return DownloadItem(day_url(time, wavelength) + name,
                        local_path(root, name, time, wavelength),
                        check_prefix(JP2_SIGNATURE, min_bytes=100_000))
