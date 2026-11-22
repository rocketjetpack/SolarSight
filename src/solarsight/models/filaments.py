"""Data contract for filament annotations (MAGFiLO on GONG H-alpha).

One FilamentObservation per GONG frame. Coordinates are disk-normalised, as in a SolarSight
cache's labels.json: (x, y) in solar radii from disk centre, x to the right (west), y down
(south), on a solar-north-up frame. That makes them resolution-independent and directly
rasterisable on the canonical AIA grid (``preprocessing.labels.rasterize``).

Coordinates come from the GONG frame's fitted limb. When ``aia_alignment`` is set, the
measured GONG -> AIA correction has been applied to every polygon and spine (about disk centre:
p_aia = scale * R(rotation) @ p_gong), so they sit on AIA features; ``source_points`` undoes
it. The correction is global (one value for the dataset), measured by where the polygons
enclose the darkest AIA 193/304 pixels (``data.label_alignment``).

MAGFiLO keeps repeat annotations of the same frame (up to three annotators); each is an
AnnotationInstance. Instances with no filaments are kept and flagged, not interpreted:
the source does not say whether they mean "no filaments" or "nothing drawn".
"""

import math
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, ConfigDict, Field, field_validator, model_validator

from solarsight.models.annotations import SolarSightModel

Point = tuple[float, float]
GONG_SITES = {"B": "Big Bear", "C": "Cerro Tololo", "L": "Learmonth", "M": "Mauna Loa",
              "T": "El Teide", "U": "Udaipur"}


class FilamentPolygon(SolarSightModel):
    model_config = ConfigDict(frozen=True)

    source_id: str = Field(min_length=1)  # COCO annotation id
    chirality: Literal["left", "right", "unidentifiable"]
    polygon: list[Point] = Field(min_length=3)
    spine: list[Point] = Field(min_length=2)
    area_source_px: float = Field(ge=0)  # COCO area on the 2048 px source frame

    @field_validator("polygon", "spine")
    @classmethod
    def finite(cls, value):
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in value):
            raise ValueError("non-finite coordinate")
        return value


class AnnotationInstance(SolarSightModel):
    model_config = ConfigDict(frozen=True)

    instance_id: str = Field(min_length=1)  # COCO image id, e.g. "010402-20111222063154Uh"
    batch_code: str  # the id's prefix (MAGFiLO batch / copy)
    filaments: list[FilamentPolygon]

    @property
    def empty(self) -> bool:
        return not self.filaments


class GongGeometry(SolarSightModel):
    model_config = ConfigDict(frozen=True)

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    cx: float  # fitted disk centre, pixel-centre coordinates (0-based)
    cy: float
    radius_px: float = Field(gt=0)
    limb_rms_px: float = Field(ge=0)
    limb_points: int = Field(gt=0)
    limb_rays: int = Field(gt=0)
    p_angle_deg: float | None = None  # from the GONG header (already corrected in the JPEG)
    b0_deg: float | None = None
    apparent_radius_arcsec: float | None = None
    orientation: Literal["solar_north_up"] = "solar_north_up"
    # COCO polygons use pixel-corner coordinates (pixel centre at +0.5); assumed, not stated
    # by the source. Converted by subtracting 0.5 before normalising.
    coco_pixel_convention: Literal["corner_assumed"] = "corner_assumed"


class AiaAlignment(SolarSightModel):
    """A GONG -> AIA correction applied to the coordinates (about disk centre)."""

    model_config = ConfigDict(frozen=True)

    scale: float = Field(gt=0.9, lt=1.1)
    rotation_deg: float = Field(default=0.0, ge=-10, le=10)
    method: str = Field(min_length=1)
    measured_on: list[str] = Field(min_length=1)  # e.g. ["AIA 193", "AIA 304"]
    report: str = Field(min_length=1)  # path of the measurement report

    def matrix(self) -> list[list[float]]:
        """2x3 affine on disk-normalised coordinates, GONG -> AIA."""
        t = math.radians(self.rotation_deg)
        c, s = self.scale * math.cos(t), self.scale * math.sin(t)
        return [[c, -s, 0.0], [s, c, 0.0]]

    def apply(self, points: list[Point]) -> list[Point]:
        (a, b, _), (c, d, _) = self.matrix()
        return [(a * x + b * y, c * x + d * y) for x, y in points]

    def invert(self, points: list[Point]) -> list[Point]:
        t = math.radians(self.rotation_deg)
        c, s = math.cos(t) / self.scale, math.sin(t) / self.scale
        return [(c * x + s * y, -s * x + c * y) for x, y in points]


class FilamentObservation(SolarSightModel):
    model_config = ConfigDict(frozen=True)

    # 1.1 added aia_alignment; 1.0 records have GONG-frame coordinates only
    schema_version: Literal["1.0", "1.1"] = "1.1"
    dataset: Literal["MAGFiLO"] = "MAGFiLO"
    dataset_version: str
    dataset_doi: str
    license: str
    file_name: str = Field(min_length=1)
    image_url: str
    timestamp: AwareDatetime
    site_code: str
    site: str
    instrument: Literal["GONG H-alpha"] = "GONG H-alpha"
    wavelength_angstrom: float = 6562.8
    geometry: GongGeometry
    instances: list[AnnotationInstance] = Field(min_length=1)
    flags: list[str] = Field(default_factory=list)  # computed on the GONG-frame coordinates
    aia_alignment: AiaAlignment | None = None

    def source_points(self, points: list[Point]) -> list[Point]:
        """Polygon or spine coordinates as on the GONG frame (alignment undone)."""
        return self.aia_alignment.invert(points) if self.aia_alignment else list(points)

    @field_validator("timestamp")
    @classmethod
    def utc(cls, value: datetime):
        if value.utcoffset() is None or value.utcoffset().total_seconds() != 0:
            raise ValueError("timestamp must be UTC")
        return value

    @model_validator(mode="after")
    def unique_instances(self):
        ids = [i.instance_id for i in self.instances]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate instance ids")
        return self
