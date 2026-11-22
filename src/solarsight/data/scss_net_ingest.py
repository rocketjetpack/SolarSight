"""Ingestion of custom annotations from the SCSS-Net dataset.

SCSS-Net provides two annotation archives:

- ar_custom.zip: Active-region annotations using AIA 171 Å.
- ch_custom.zip: Coronal-hole annotations using AIA 193 Å.

This module reads the original TXT annotations directly from their ZIP
archives and converts them into validated SolarSight annotation models.

The original SCSS-Net files are never modified.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path, PurePosixPath
from pydantic import ValidationError
import re
from typing import Literal
from zipfile import BadZipFile, ZipFile

from solarsight.models.annotations import (
    AnnotationPolygon,
    ImageCoordinateSystem,
    ImageGeometry,
    SolarAnnotation,
    SolarObservation,
    SourceMetadata
)

# SCSS-Net provides coordinates for polygons assuming a 4096x4096 pixel image.
SOURCE_IMAGE_WIDTH = 4096
SOURCE_IMAGE_HEIGHT = 4096

@dataclass(frozen=True)
class IngestionIssue:
    """A source annotation that could not be parsed properly."""
    archive: str
    original_file: str
    error_type: str
    message: str

@dataclass(frozen=True)
class ScssNetDataset:
    """Configuration describing a single SCSS Net annotation archive."""

    archive_name: str
    member_directory: str
    output_directory: str
    polygon_marker: str
    feature_type: str
    wavelength_angstrom: int

DATASETS = {
    "ar_custom.zip": ScssNetDataset(
        archive_name="ar_custom.zip",
        member_directory="ar_custom",
        output_directory="ar",
        polygon_marker="AR",
        feature_type="active_region",
        wavelength_angstrom=171,
    ),
    "ch_custom.zip": ScssNetDataset(
        archive_name="ch_custom.zip",
        member_directory="ch_custom",
        output_directory="ch",
        polygon_marker="CH",
        feature_type="coronal_hole",
        wavelength_angstrom=193,
    ),
}

POLYGON_HEADER_RE = re.compile(r"^(CH|AR):\s*(\d+)\s*$")

def get_scss_net_dataset_spec(archive_path: str | Path) -> ScssNetDataset:
    """Return the dataset configuration for a supported SCSS-Net archive.

    Dataset identity is determined by the archive filename, not by
    inferring the feature type from an observation wavelength.
    """

    archive_path = Path(archive_path)

    try:
        return DATASETS[archive_path.name]
    except KeyError:
        supported = ", ".join(sorted(DATASETS))
        raise ValueError(
            f"Unsupported SCSS-Net archive: {archive_path.name!r}. "
            f"Expected one of: {supported}"
        ) from None


def _parse_annotation_text(
    text: str,
    *,
    polygon_marker: str,
    source_name: str,
) -> dict:
    """Parse one SCSS-Net TXT annotation.

    Returns the timestamp, solar radius, and polygons keyed by their
    original SCSS-Net polygon IDs.
    """

    annotation_date = None
    solar_radius = None
    polygons: dict[int, list[tuple[float, float]]] = {}

    current_polygon_id = None

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()

        if not line:
            continue

        location = f"{source_name}:{line_number}"

        if line.startswith("DATE:"):
            if annotation_date is not None:
                raise ValueError(f"{location}: duplicate DATE field")

            date_value = line.split(":", 1)[1].strip()

            try:
                annotation_date = datetime.fromisoformat(date_value)
            except ValueError as exc:
                raise ValueError(
                    f"{location}: invalid DATE value {date_value!r}"
                ) from exc

        elif line.startswith("RADIUS:"):
            if solar_radius is not None:
                raise ValueError(f"{location}: duplicate RADIUS field")

            radius_value = line.split(":", 1)[1].strip()

            try:
                solar_radius = float(radius_value)
            except ValueError as exc:
                raise ValueError(
                    f"{location}: invalid RADIUS value {radius_value!r}"
                ) from exc

            if not math.isfinite(solar_radius) or solar_radius <= 0:
                raise ValueError(
                    f"{location}: RADIUS must be a finite positive number"
                )

        elif match := POLYGON_HEADER_RE.fullmatch(line):
            marker, polygon_id_text = match.groups()

            if marker != polygon_marker:
                raise ValueError(
                    f"{location}: expected {polygon_marker}: polygon "
                    f"marker, found {marker}:"
                )

            polygon_id = int(polygon_id_text)

            if polygon_id in polygons:
                raise ValueError(
                    f"{location}: duplicate polygon ID {polygon_id}"
                )

            polygons[polygon_id] = []
            current_polygon_id = polygon_id

        else:
            if current_polygon_id is None:
                raise ValueError(
                    f"{location}: encountered coordinates before a "
                    "polygon header"
                )

            values = line.split()

            if len(values) != 2:
                raise ValueError(
                    f"{location}: expected two coordinate values, "
                    f"found {len(values)}"
                )

            try:
                x, y = map(float, values)
            except ValueError as exc:
                raise ValueError(
                    f"{location}: invalid coordinate values {line!r}"
                ) from exc

            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(
                    f"{location}: coordinates must be finite numbers"
                )

            polygons[current_polygon_id].append((x, y))

    if annotation_date is None:
        raise ValueError(f"{source_name}: missing DATE field")

    if solar_radius is None:
        raise ValueError(f"{source_name}: missing RADIUS field")

    if not polygons:
        raise ValueError(f"{source_name}: no polygons found")

    for polygon_id, vertices in polygons.items():
        if len(vertices) < 3:
            raise ValueError(
                f"{source_name}: polygon {polygon_id} has "
                f"{len(vertices)} vertices; at least 3 are required"
            )

    return {
        "date": annotation_date,
        "radius": solar_radius,
        "polygons": polygons,
    }


def _build_solar_annotation(
    parsed: dict,
    *,
    dataset: ScssNetDataset,
    archive_name: str,
    original_file: str,
) -> SolarAnnotation:
    """Convert parsed SCSS-Net data into a SolarSight model."""

    timestamp = parsed["date"]

    # SCSS-Net timestamps are naive datetimes. We interpret them as UTC,
    # consistent with the timestamps used for the AIA observations.
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    else:
        timestamp = timestamp.astimezone(timezone.utc)

    return SolarAnnotation(
        source=SourceMetadata(
            repository="scss-net",
            archive=archive_name,
            original_file=original_file,
        ),
        observation=SolarObservation(
            timestamp=timestamp,
            wavelength_angstrom=dataset.wavelength_angstrom,
        ),
        image_geometry=ImageGeometry(
            width=SOURCE_IMAGE_WIDTH,
            height=SOURCE_IMAGE_HEIGHT,
            solar_radius_pixels=parsed["radius"],
        ),
        coordinate_system=ImageCoordinateSystem(
            type="image_pixel",
            origin="upper_left",
            indexing="unknown",
            # Validated on all labels: feature contrast inside polygons is consistent
            # only with an upper-left origin and no flip (see preprocessing.labels).
            convention_validation_status="dataset_validated",
        ),
        feature_type=dataset.feature_type,
        polygons=[
            AnnotationPolygon(
                source_id=polygon_id,
                vertices=vertices,
            )
            for polygon_id, vertices in parsed["polygons"].items()
        ],
    )


def iter_scss_net_annotations(
    archive_path: str | Path,
    *,
    on_invalid: Literal["raise", "skip"] = "raise",
    issues: list[IngestionIssue] | None = None,
) -> Iterator[SolarAnnotation]:
    """Yield validated SolarAnnotation objects from an SCSS-Net archive.

    Parameters
    ----------
    archive_path:
        Path to either ar_custom.zip or ch_custom.zip.

    Yields
    ------
    SolarAnnotation
        One validated annotation model per TXT file in the archive.

    Notes
    -----
    Annotation files are read directly from the ZIP archive. The archive
    is not extracted, and the original source files are not modified.
    """

    archive_path = Path(archive_path)
    dataset = get_scss_net_dataset_spec(archive_path)

    if on_invalid not in {"raise", "skip"}:
        raise ValueError(f"Unsupported invalid-record policy: {on_invalid!r}")

    if on_invalid == "skip" and issues is None:
        raise ValueError(
            "An issues list must be provided when on_invalid='skip'"
        )

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"SCSS-Net archive not found: {archive_path}"
        )

    try:
        with ZipFile(archive_path, "r") as archive:
            members = sorted(
                name
                for name in archive.namelist()
                if not name.endswith("/")
                and PurePosixPath(name).suffix.lower() == ".txt"
            )

            if not members:
                raise ValueError(
                    f"No TXT annotation files found in {archive_path}"
                )

            expected_directory = PurePosixPath(
                dataset.member_directory
            )

            for member in members:
                try:
                    member_path = PurePosixPath(member)

                    if member_path.parent != PurePosixPath(dataset.member_directory):
                        raise ValueError(
                            f"Unexpected annotation path: {member!r}"
                        )

                    filename = member_path.name

                    try:
                        filename_wavelength = int(
                            filename.rsplit("_", 1)[-1].removesuffix(".txt")
                        )
                    except ValueError as exc:
                        raise ValueError(
                            f"Cannot determine wavelength from filename: {member!r}"
                        ) from exc

                    if filename_wavelength != dataset.wavelength_angstrom:
                        raise ValueError(
                            f"Expected wavelength {dataset.wavelength_angstrom} Å, "
                            f"found {filename_wavelength} Å"
                        )

                    text = archive.read(member).decode("utf-8-sig")

                    parsed = _parse_annotation_text(
                        text,
                        polygon_marker=dataset.polygon_marker,
                        source_name=member,
                    )

                    annotation = _build_solar_annotation(
                        parsed,
                        dataset=dataset,
                        archive_name=dataset.archive_name,
                        original_file=member,
                    )

                except (UnicodeDecodeError, ValueError, ValidationError) as exc:
                    if on_invalid == "raise":
                        raise

                    issues.append(
                        IngestionIssue(
                            archive=archive_path.name,
                            original_file=member,
                            error_type=type(exc).__name__,
                            message=str(exc),
                        )
                    )

                    continue

                yield annotation

    except BadZipFile as exc:
        raise ValueError(
            f"Invalid ZIP archive: {archive_path}"
        ) from exc
