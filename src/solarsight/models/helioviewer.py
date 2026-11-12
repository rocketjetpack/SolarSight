"""
Pydantic models representing the information necessary for retrieving SDO/AIA
JPEG2000 images from Helioviewer's API.

A single HelioviewerRequest covers one or more image sources (wavelengths) at one
time. Helioviewer has no endpoint that returns separate images for several
sources in one call, so each source is fetched with three calls:

1. getClosestImage (date, sourceId) -> the id of the nearest image.
2. getJP2Header (id) -> its FITS metadata, used to check the observation time
   before downloading the ~1 MB image.
3. getJP2Image (date, sourceId) -> the JPEG2000 image itself.

API docs: https://api.helioviewer.org/docs/v2/
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import (
    AwareDatetime,
    ConfigDict,
    Field,
    PositiveInt,
    field_validator,
    model_validator,
)

from solarsight.models.annotations import SolarSightModel

HELIOVIEWER_API_URL = "https://api.helioviewer.org/v2"
GET_CLOSEST_IMAGE_URL = f"{HELIOVIEWER_API_URL}/getClosestImage/"
GET_JP2_HEADER_URL = f"{HELIOVIEWER_API_URL}/getJP2Header/"
GET_JP2_IMAGE_URL = f"{HELIOVIEWER_API_URL}/getJP2Image/"

# Every JPEG2000 (JP2) file begins with this signature box.
JP2_SIGNATURE = b"\x00\x00\x00\x0cjP  \r\n\x87\n"

# SDO/AIA wavelength (angstrom) -> Helioviewer sourceId.
# Source: https://api.helioviewer.org/docs/v2/appendix/data_sources.html
AIA_SOURCE_IDS: dict[int, int] = {
    94: 8,
    131: 9,
    171: 10,
    193: 11,
    211: 12,
    304: 13,
    335: 14,
    1600: 15,
    1700: 16,
    4500: 17,
}
_AIA_WAVELENGTHS = {source_id: wavelength for wavelength, source_id in AIA_SOURCE_IDS.items()}


class HelioviewerClosestImage(SolarSightModel):
    """The part of a getClosestImage response needed to request the image's header."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    # Returned as a numeric string, e.g. "25210063".
    id: PositiveInt


class HelioviewerJP2Header(SolarSightModel):
    """FITS metadata of a Helioviewer JPEG2000 image.

    getJP2Header returns the same XML that is embedded in the file returned by
    getJP2Image. Only the keywords needed for provenance and geometry are kept.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    date_obs: AwareDatetime = Field(alias="DATE-OBS")
    telescope: str = Field(alias="TELESCOP", min_length=1)
    instrument: str = Field(alias="INSTRUME", min_length=1)
    wavelength_angstrom: int = Field(alias="WAVELNTH", gt=0)
    width: int = Field(alias="NAXIS1", gt=0)
    height: int = Field(alias="NAXIS2", gt=0)

    # Reference pixel at Sun center. FITS convention: 1-based, kept as written.
    crpix1: float = Field(alias="CRPIX1")
    crpix2: float = Field(alias="CRPIX2")

    # Plate scale in arcseconds per pixel.
    cdelt1: float = Field(alias="CDELT1", gt=0)
    cdelt2: float = Field(alias="CDELT2", gt=0)

    # Roll angle in degrees.
    crota2: float = Field(alias="CROTA2")

    # Solar radius in pixels.
    r_sun_pixels: float = Field(alias="R_SUN", gt=0)

    # Recorded for later filtering; optional so headers without them still validate.
    # QUALITY is a bit field (1073741824 on every SCSS-Net frame sampled), not a pass/fail flag.
    quality: int | None = Field(default=None, alias="QUALITY")
    exptime: float | None = Field(default=None, alias="EXPTIME")  # seconds

    @field_validator("date_obs", mode="before")
    @classmethod
    def assume_utc(cls, value):
        """DATE-OBS appears both with a trailing Z and with no zone, which is UTC for AIA."""
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if isinstance(value, datetime) and value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value

    @classmethod
    def from_xml(cls, data: bytes) -> "HelioviewerJP2Header":
        """Parse the <meta> XML from a getJP2Header response or from a JP2 file."""
        start = data.find(b"<meta>")
        end = data.find(b"</meta>", start)
        if start == -1 or end == -1:
            raise ValueError("No <meta> XML header found")

        try:
            fits = ET.fromstring(data[start : end + len(b"</meta>")]).find("fits")
        except ET.ParseError as exc:
            # ParseError is not a ValueError; re-raise so callers can catch one type.
            raise ValueError(f"Malformed XML header: {exc}") from exc
        if fits is None:
            raise ValueError("XML header has no <fits> element")

        return cls.model_validate({element.tag: element.text for element in fits})


class HelioviewerRequest(SolarSightModel):
    """Represents a complete and valid request for images from one or more
    sources at one time.

    Helioviewer returns the frame nearest the requested date, however far away
    it is (a 1990 request returns a 2010 frame). Frames whose DATE-OBS differs
    from the requested date by more than max_time_offset are rejected.
    """

    model_config = ConfigDict(frozen=True)

    date: AwareDatetime
    source_ids: tuple[PositiveInt, ...] = Field(min_length=1)
    max_time_offset: timedelta = Field(default=timedelta(seconds=60), gt=timedelta(0))

    @field_validator("source_ids")
    @classmethod
    def unique_source_ids(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("source_ids must be unique")
        return value

    def params_for(self, source_id: int) -> dict[str, str | int]:
        """Query parameters for getClosestImage and getJP2Image, which take the same ones."""
        if source_id not in self.source_ids:
            raise ValueError(f"source_id {source_id} is not part of this request")

        # The server asks for dates of the form 2003-10-06T00:00:00.000Z.
        date = self.date.astimezone(UTC).isoformat(timespec="milliseconds")
        return {"date": date.replace("+00:00", "Z"), "sourceId": source_id}

    def time_offset(self, header: HelioviewerJP2Header) -> timedelta:
        """Observation time of an image relative to the requested date."""
        return header.date_obs - self.date

    def within_time_tolerance(self, header: HelioviewerJP2Header) -> bool:
        return abs(self.time_offset(header)) <= self.max_time_offset


class HelioviewerImage(SolarSightModel):
    """A JPEG2000 image for one source, with the header that passed the time check."""

    model_config = ConfigDict(frozen=True)

    source_id: PositiveInt
    image_id: PositiveInt
    header: HelioviewerJP2Header
    jp2: bytes = Field(repr=False)

    @model_validator(mode="after")
    def validate_image(self):
        if not self.jp2.startswith(JP2_SIGNATURE):
            raise ValueError("jp2 is not a JPEG2000 file")

        expected_wavelength = _AIA_WAVELENGTHS.get(self.source_id)
        if expected_wavelength not in (None, self.header.wavelength_angstrom):
            raise ValueError(
                f"source_id {self.source_id} is AIA {expected_wavelength} but the header "
                f"reports {self.header.wavelength_angstrom}"
            )

        # getJP2Image selects by date rather than by id, so confirm the downloaded
        # frame is the one whose header was checked.
        if HelioviewerJP2Header.from_xml(self.jp2) != self.header:
            raise ValueError("Header embedded in jp2 does not match the checked header")

        return self


class HelioviewerResult(SolarSightModel):
    """Represents validated images for every source of a request, in request order."""

    model_config = ConfigDict(frozen=True)

    request: HelioviewerRequest
    images: tuple[HelioviewerImage, ...]

    @model_validator(mode="after")
    def validate_images(self):
        source_ids = tuple(image.source_id for image in self.images)
        if source_ids != self.request.source_ids:
            raise ValueError(
                f"Images for sources {source_ids} do not match the requested "
                f"sources {self.request.source_ids}"
            )

        for image in self.images:
            if not self.request.within_time_tolerance(image.header):
                raise ValueError(
                    f"Source {image.source_id} image is "
                    f"{self.request.time_offset(image.header)} from the requested date, "
                    f"beyond {self.request.max_time_offset}"
                )

        return self

    @property
    def time_offsets(self) -> dict[int, timedelta]:
        return {image.source_id: self.request.time_offset(image.header) for image in self.images}


@dataclass(frozen=True)
class HelioviewerError:
    """Represents an error condition that occurred while fetching one source of a request."""

    request: HelioviewerRequest
    source_id: int
    endpoint: Literal["getClosestImage", "getJP2Header", "getJP2Image"]
    error_type: Literal["network", "http", "invalid_response", "time_offset"]
    message: str
    status_code: int | None = None
