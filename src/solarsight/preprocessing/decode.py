"""Decode Helioviewer JP2 frames to arrays."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def decode_jp2(path: str | Path | bytes, reduce: int = 0) -> np.ndarray:
    """Decode a JP2 (a path, or its bytes, e.g. from a shard store) to a uint8 array, row 0
    at the top.

    ``reduce`` selects a JPEG2000 resolution level: the output is
    ceil(size / 2**reduce) on each side and is an anti-aliased (wavelet
    low-pass) downsample. Reduced pixel n corresponds to full-resolution
    pixel 2**reduce * n.
    """
    with Image.open(BytesIO(path) if isinstance(path, bytes) else path) as image:
        if image.mode != "L":
            raise ValueError(f"{path}: expected an 8-bit greyscale JP2, got mode {image.mode}")
        image.reduce = reduce
        image.load()
        return np.asarray(image, dtype=np.uint8).copy()


def read_embedded_fits_keywords(path: str | Path | bytes,
                                max_bytes: int = 300_000) -> dict[str, str]:
    """All FITS keywords from a JP2's embedded XML header (a path, or the file's bytes), as
    strings.

    The sidecar keeps only geometry keywords; QC needs others (LVL_NUM,
    DATAMEDN, ...). Uses the same parser as HelioviewerJP2Header.from_xml.
    """
    import xml.etree.ElementTree as ET

    data = (path if isinstance(path, bytes) else Path(path).read_bytes())[:max_bytes]
    path = "<bytes>" if isinstance(path, bytes) else path
    start = data.find(b"<meta>")
    end = data.find(b"</meta>", start)
    if start == -1 or end == -1:
        raise ValueError(f"{path}: no <meta> XML header found")
    fits = ET.fromstring(data[start : end + len(b"</meta>")]).find("fits")
    if fits is None:
        raise ValueError(f"{path}: XML header has no <fits> element")
    return {element.tag: (element.text or "").strip() for element in fits}
