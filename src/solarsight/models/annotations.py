from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class SolarSightModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class SourceMetadata(SolarSightModel):
    repository: str = "scss-net"
    archive: str
    original_file: str

class Observation(SolarSightModel):
    timestamp: datetime
    observatory: str = "SDO"
    instrument: str = "AIA"
    wavelength_angstrom: int = Field(gt=0)

class ImageGeometry(SolarSightModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    solar_radius_pixels: float = Field(gt=0)

class CoordinateSystem(SolarSightModel):
    type: Literal["image_pixel"] = "image_pixel"
    origin: Literal["upper_left", "lower_left", "unknown"] = "unknown"
    validation_status: Literal[
        "unverified",
        "sample_validated",
        "fully_validated",    
    ] = "unverified"

class AnnotationPolygon(SolarSightModel):
    source_id: int
    vertices: list[tuple[float, float]]

class SolarAnnotation(SolarSightModel):
    schema_version: str = "1.0"

    source: SourceMetadata
    observation: Observation
    image_geometry: ImageGeometry
    coordinate_system: CoordinateSystem

    feature_type: Literal[
        "coronal_hole",
        "active_region",
    ]

    polygons: list[AnnotationPolygon]