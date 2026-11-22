"""Load one stored frame onto the canonical grid.

Shared by the cache builder, the QC report, the walkthrough notebook and (later)
inference, so every consumer decodes and registers frames identically.
"""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from solarsight.data.frame_store import FrameStore
from solarsight.models.helioviewer import HelioviewerJP2Header
from solarsight.preprocessing.decode import read_embedded_fits_keywords
from solarsight.preprocessing.geometry import DiskGeometry, registration_affine, warp_to_canonical
from solarsight.preprocessing.intensity import bytes_to_dn_per_s


def reduction_level(source_size: int, target_size: int) -> int:
    """Largest JPEG2000 reduction that still decodes at >= target_size."""
    level = 0
    while source_size // 2 ** (level + 1) >= target_size:
        level += 1
    return level


def _decode(data: bytes, reduce: int) -> np.ndarray:
    with Image.open(BytesIO(data)) as image:
        if image.mode != "L":
            raise ValueError(f"expected an 8-bit greyscale JP2, got mode {image.mode}")
        image.reduce = reduce
        image.load()
        return np.asarray(image, dtype=np.uint8).copy()


@dataclass
class RegisteredFrame:
    image: np.ndarray  # uint8, canonical grid
    header: HelioviewerJP2Header
    keywords: dict[str, str]  # all FITS keywords from the embedded XML
    decode_level: int
    sha256_ok: bool | None = None  # None when not checked
    # Inverted full-resolution image mean / (DATAMEAN / EXPTIME); None when not checked.
    inversion_ratio: float | None = None

    @property
    def level(self) -> float:
        """Processing level (LVL_NUM), e.g. 1.0 or 1.5; NaN if absent."""
        try:
            return float(self.keywords.get("LVL_NUM") or "nan")
        except ValueError:
            return float("nan")


def load_registered_frame(
    store: FrameStore,
    frame_path: str,
    size: int,
    *,
    check_sha256: bool = False,
    check_inversion: bool = False,
) -> RegisteredFrame:
    stored = store.load(frame_path)
    if stored is None:
        raise FileNotFoundError(f"{frame_path}: not in the frame store")
    path: Path = store.root / frame_path
    data = path.read_bytes()
    header = stored.header
    keywords = read_embedded_fits_keywords(path)

    level = reduction_level(header.width, size)
    raw = _decode(data, level)
    affine = registration_affine(DiskGeometry.from_header(header), size, level)
    frame = RegisteredFrame(
        image=warp_to_canonical(raw, affine, size),
        header=header,
        keywords=keywords,
        decode_level=level,
    )

    if check_sha256:
        frame.sha256_ok = hashlib.sha256(data).hexdigest() == stored.sha256
    if check_inversion:
        frame.inversion_ratio = inversion_ratio(
            _decode(data, 0), header.wavelength_angstrom, keywords
        )
    return frame


def inversion_ratio(
    full_res: np.ndarray, wavelength: int, keywords: dict[str, str]
) -> float | None:
    """Mean of the inverted full-resolution image over the header's DATAMEAN / EXPTIME.

    Checks the Helioviewer byte scaling frame by frame. None if the header has no
    DATAMEAN or EXPTIME.
    """
    try:
        header_mean = float(keywords["DATAMEAN"]) / float(keywords["EXPTIME"])
    except (KeyError, ValueError, ZeroDivisionError):
        return None
    if header_mean <= 0:
        return None
    return float(bytes_to_dn_per_s(full_res, wavelength).mean() / header_mean)
