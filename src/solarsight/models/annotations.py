
from typing import Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class SolarSightModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

class SourceMetadata(SolarSightModel):
    repository: str = Field(default="scss-net", min_length=1)
    archive: str = Field(min_length=1)
    original_file: str = Field(min_length=1)

class SolarObservation(SolarSightModel):
    timestamp: AwareDatetime
    observatory: str = "SDO"
    instrument: str = "AIA"
    wavelength_angstrom: int = Field(gt=0)

class ImageGeometry(SolarSightModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    solar_radius_pixels: float = Field(gt=0)

class ImageCoordinateSystem(SolarSightModel):
    type: Literal["image_pixel"] = "image_pixel"

    origin: Literal[
        "upper_left",
        "lower_left",
        "unknown",
    ] = "unknown"

    indexing: Literal[
        "zero_based",
        "one_based",
        "unknown",
    ] = "unknown"

    convention_validation_status: Literal[
        "unverified",
        "sample_validated",
        "dataset_validated",
    ] = "unverified"

class AnnotationPolygon(SolarSightModel):
    source_id: int = Field(ge=0)
    vertices: list[tuple[float, float]] = Field(min_length=3)

class SolarAnnotation(SolarSightModel):
    schema_version: Literal["1.0"] = "1.0"

    source: SourceMetadata
    observation: SolarObservation
    image_geometry: ImageGeometry
    coordinate_system: ImageCoordinateSystem

    feature_type: Literal[
        "coronal_hole",
        "active_region",
    ]

    polygons: list[AnnotationPolygon] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_polygon_ids(self):
        ids = [polygon.source_id for polygon in self.polygons]

        if len(ids) != len(set(ids)):
            raise ValueError("Polygon source IDs must be unique")

        return self
