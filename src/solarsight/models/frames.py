"""
Pydantic models for stored solar image frames and their links to annotations.

- StoredFrame: the JSON sidecar written next to every stored JP2 file.
- AnnotationFrameRecord: one line of an annotation manifest, recording the
  outcome of obtaining the frame for one (annotation, wavelength) pair.
- DailyFrameRecord: one line of a daily-sweep manifest (one requested date, one wavelength).
- LabelFrameRecord: one line of a label-pairing manifest: an AIA frame fetched because an
  external label set (e.g. MAGFiLO filaments on GONG H-alpha) has a labelled observation at
  that time; records the label dataset, feature, file, time and purpose.
"""

from typing import Literal

from pydantic import AwareDatetime, ConfigDict, Field, PositiveInt, model_validator

from solarsight.models.annotations import SolarSightModel
from solarsight.models.helioviewer import HelioviewerJP2Header

SHA256_PATTERN = r"^[0-9a-f]{64}$"

FrameErrorType = Literal["network", "http", "invalid_response", "time_offset", "conflict"]


class StoredFrame(SolarSightModel):
    """Sidecar describing one stored JP2 file, written next to it with the same stem.

    The FITS header is also embedded in the JP2 itself; the sidecar adds what the
    file cannot hold (checksum, provenance) and a header copy for filtering
    without decoding. Serialize with by_alias=True so the header keeps its FITS
    keyword names.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    file: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: PositiveInt
    source_id: PositiveInt
    image_id: PositiveInt
    header: HelioviewerJP2Header
    retrieved_at: AwareDatetime
    # The getJP2Image query that produced the file.
    retrieved_with: dict[str, str | int]


class AnnotationFrameRecord(SolarSightModel):
    """The outcome of obtaining the frame for one (annotation, wavelength) pair.

    Manifests are append-only; the latest record for a pair is authoritative.
    exact_match and radius_ratio are only set for the annotation's own wavelength,
    where SCSS-Net drew its polygons on an exact frame.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    annotation_file: str = Field(min_length=1)
    feature_type: str = Field(min_length=1)
    annotated_wavelength: PositiveInt
    wavelength: PositiveInt
    source_id: PositiveInt
    requested_date: AwareDatetime
    status: Literal["stored", "failed"]

    # Path of the JP2 relative to the frame store root.
    frame: str | None = None
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    date_obs: AwareDatetime | None = None
    time_offset_seconds: float | None = None
    exact_match: bool | None = None
    radius_ratio: float | None = Field(default=None, gt=0)

    error_endpoint: str | None = None
    error_type: FrameErrorType | None = None
    error_message: str | None = None
    status_code: int | None = None

    recorded_at: AwareDatetime

    @model_validator(mode="after")
    def validate_status(self):
        error_fields = (self.error_endpoint, self.error_type, self.error_message, self.status_code)
        annotated = self.wavelength == self.annotated_wavelength

        if self.status == "stored":
            if None in (self.frame, self.sha256, self.date_obs, self.time_offset_seconds):
                raise ValueError(
                    "Stored records need frame, sha256, date_obs and time_offset_seconds"
                )
            if any(value is not None for value in error_fields):
                raise ValueError("Stored records cannot carry error fields")
            if annotated and (self.exact_match is None or self.radius_ratio is None):
                raise ValueError(
                    "Stored records for the annotated wavelength need exact_match and radius_ratio"
                )
        elif self.error_type is None or not self.error_message:
            raise ValueError("Failed records need error_type and error_message")

        if not annotated and (self.exact_match is not None or self.radius_ratio is not None):
            raise ValueError("exact_match and radius_ratio apply only to the annotated wavelength")

        return self


class DailyFrameRecord(SolarSightModel):
    """The outcome of obtaining the frame nearest one requested date for one wavelength.

    One line of a daily-sweep manifest (frames requested on a regular date grid,
    independent of any annotation). Manifests are append-only; the latest record for a
    (requested_date, wavelength) pair is authoritative.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    requested_date: AwareDatetime
    wavelength: PositiveInt
    source_id: PositiveInt
    status: Literal["stored", "failed"]

    frame: str | None = None
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    date_obs: AwareDatetime | None = None
    time_offset_seconds: float | None = None

    error_endpoint: str | None = None
    error_type: FrameErrorType | None = None
    error_message: str | None = None
    status_code: int | None = None

    recorded_at: AwareDatetime

    @model_validator(mode="after")
    def validate_status(self):
        error_fields = (self.error_endpoint, self.error_type, self.error_message, self.status_code)
        if self.status == "stored":
            if None in (self.frame, self.sha256, self.date_obs, self.time_offset_seconds):
                raise ValueError(
                    "Stored records need frame, sha256, date_obs and time_offset_seconds"
                )
            if any(value is not None for value in error_fields):
                raise ValueError("Stored records cannot carry error fields")
        elif self.error_type is None or not self.error_message:
            raise ValueError("Failed records need error_type and error_message")
        return self


class LabelFrameRecord(SolarSightModel):
    """An AIA frame fetched to pair with an external label set (one manifest line).

    Records why the frame exists: which label dataset and feature it serves, which labelled
    observation it pairs with (file and time, on which instrument), and the purpose. The
    frame itself is the Helioviewer frame nearest ``label_time`` for ``wavelength``.
    Manifests are append-only; the latest record for (label_dataset, label_file,
    wavelength) is authoritative.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    label_dataset: str = Field(min_length=1)  # e.g. "MAGFiLO"
    label_feature: str = Field(min_length=1)  # e.g. "filament"
    label_instrument: str = Field(min_length=1)  # instrument the labels were drawn on
    label_file: str = Field(min_length=1)  # the labelled observation (source file name)
    label_time: AwareDatetime  # observation time of the labelled image
    purpose: str = Field(min_length=1)
    wavelength: PositiveInt
    source_id: PositiveInt
    status: Literal["stored", "failed"]

    frame: str | None = None
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    date_obs: AwareDatetime | None = None
    time_offset_seconds: float | None = None  # AIA DATE-OBS minus label_time

    error_endpoint: str | None = None
    error_type: FrameErrorType | None = None
    error_message: str | None = None
    status_code: int | None = None

    recorded_at: AwareDatetime

    @model_validator(mode="after")
    def validate_status(self):
        error_fields = (self.error_endpoint, self.error_type, self.error_message, self.status_code)
        if self.status == "stored":
            if None in (self.frame, self.sha256, self.date_obs, self.time_offset_seconds):
                raise ValueError(
                    "Stored records need frame, sha256, date_obs and time_offset_seconds"
                )
            if any(value is not None for value in error_fields):
                raise ValueError("Stored records cannot carry error fields")
        elif self.error_type is None or not self.error_message:
            raise ValueError("Failed records need error_type and error_message")
        return self
