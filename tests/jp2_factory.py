"""Small, real JPEG2000 files with a Helioviewer-style embedded XML header, for tests."""

import io
import struct
from datetime import datetime

from PIL import Image

from solarsight.models.helioviewer import AIA_SOURCE_IDS, HelioviewerImage, HelioviewerJP2Header

SIZE = 64


def date_obs_text(date: datetime) -> str:
    """DATE-OBS as AIA writes it: centiseconds, no zone."""
    return f"{date:%Y-%m-%dT%H:%M:%S}.{date.microsecond // 10000:02d}"


def make_fits(wavelength: int = 171, date_obs: str = "2012-05-15T00:00:00.34", **overrides) -> dict:
    fits = {
        "DATE-OBS": date_obs,
        "TELESCOP": "SDO",
        "INSTRUME": "AIA_3",
        "WAVELNTH": str(wavelength),
        "NAXIS1": str(SIZE),
        "NAXIS2": str(SIZE),
        "CRPIX1": "32.5",
        "CRPIX2": "32.5",
        "CDELT1": "38.4",
        "CDELT2": "38.4",
        "CROTA2": "0.1",
        "R_SUN": "25.0",
        "QUALITY": "1073741824",
        "EXPTIME": "2.0",
    }
    fits.update(overrides)
    return fits


def make_jp2(
    fits: dict, *, size: int = SIZE, mode: str = "L", fill: int = 7, array=None
) -> bytes:
    """Encode an image with Pillow and splice an `xml ` box after the signature and ftyp boxes.

    ``array`` (2-D uint8) replaces the uniform fill, e.g. to test orientation.
    """
    buffer = io.BytesIO()
    if array is not None:
        image = Image.fromarray(array, mode="L")
    else:
        image = Image.new(mode, (size, size), fill if mode == "L" else (fill, fill, fill))
    image.save(buffer, "JPEG2000")
    encoded = buffer.getvalue()

    keys = "".join(f"<{key}>{value}</{key}>" for key, value in fits.items())
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f"<meta><fits>{keys}</fits><helioviewer></helioviewer></meta>"
    ).encode()
    xml_box = struct.pack(">I4s", 8 + len(xml), b"xml ") + xml

    ftyp_length = struct.unpack(">I", encoded[12:16])[0]
    split = 12 + ftyp_length
    return encoded[:split] + xml_box + encoded[split:]


def make_image(fits: dict, *, image_id: int = 1, **jp2_options) -> HelioviewerImage:
    jp2 = make_jp2(fits, **jp2_options)
    header = HelioviewerJP2Header.from_xml(jp2)
    source_id = AIA_SOURCE_IDS.get(header.wavelength_angstrom, 1)
    return HelioviewerImage(source_id=source_id, image_id=image_id, header=header, jp2=jp2)
