"""A synthetic frame store, annotations and manifest for end-to-end cache-build tests.

Shared through the ``workspace`` fixture in ``conftest.py``.
"""


from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from jp2_factory import date_obs_text, make_fits, make_jp2

from solarsight.config import PreprocessConfig
from solarsight.data.frame_store import FrameStore
from solarsight.models.annotations import (
    AnnotationPolygon,
    ImageCoordinateSystem,
    ImageGeometry,
    SolarAnnotation,
    SolarObservation,
    SourceMetadata,
)
from solarsight.models.frames import AnnotationFrameRecord
from solarsight.models.helioviewer import AIA_SOURCE_IDS, HelioviewerImage, HelioviewerJP2Header
from solarsight.preprocessing.intensity import EARLY_DATA_MAX, EARLY_SETUP, bytes_to_dn_per_s

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "data/calibration/aiapy.aia_V10_20201119_190000_response_table.txt"
SIZE = 128  # source frames
CACHE = 64
CX, CY, R = 66.0, 60.0, 50.0  # disk centre (0-based, rows from top) and radius
PATCH = [(52.0, 40.0), (72.0, 40.0), (72.0, 56.0), (52.0, 56.0)]  # frame pixels
WAVELENGTHS = [171, 193]
TIMES = [
    datetime(2013, 1, 10, 0, 0, 7, 840000, tzinfo=UTC),
    datetime(2013, 1, 20, 0, 0, 7, 840000, tzinfo=UTC),
    datetime(2013, 9, 15, 0, 0, 7, 840000, tzinfo=UTC),
]


def frame_image(feature: str) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    image = np.where(np.hypot(xx - CX, yy - CY) <= R, 120, 15).astype(np.uint8)
    rows = slice(int(PATCH[0][1]), int(PATCH[2][1]))
    cols = slice(int(PATCH[0][0]), int(PATCH[1][0]))
    image[rows, cols] = 50 if feature == "coronal_hole" else 220
    return image


def early_encode(image: np.ndarray, wavelength: int, exptime: float) -> tuple[np.ndarray, dict]:
    """The scene of a standard-scaled byte image as Helioviewer's first files encoded it
    (hvs_default_aia.pro with hv_aia_list2jp2_gs.pro): DN (not DN/s) clipped to (0, dataMax],
    then bytscl(alog10) between the image's own extremes (sqrt for 171). Two pixels are set to
    0 and 1 DN, as in real integer-DN images. Returns the bytes and the header keywords."""
    dn = bytes_to_dn_per_s(image, wavelength) * exptime
    dn[0, 0], dn[0, 1] = 0.0, 1.0
    dn = np.round(dn)  # integer DN, as in the real data
    top = min(EARLY_DATA_MAX[wavelength], float(dn.max()))
    clipped = np.minimum(dn, top)
    if wavelength == 171:
        scaled = np.sqrt(clipped) / np.sqrt(top)
    else:
        positive = clipped > 0
        scaled = np.zeros_like(clipped)
        scaled[positive] = np.log10(clipped[positive]) / np.log10(top)
    encoded = np.clip(np.floor(scaled * 255.9999), 0, 255).astype(np.uint8)
    keywords = {"HV_HVS_DETAILS_FILENAME": EARLY_SETUP, "HV_JP2GEN_VERSION": "0.8",
                "DATAMAX": str(float(dn.max())), "DATAMEAN": str(float(dn.mean()))}
    return encoded, keywords


def build_workspace(
    root: Path, early: frozenset[tuple[int, int]] = frozenset()
) -> tuple[Path, PreprocessConfig]:
    """Write the synthetic inputs into ``root``; return ``root`` and a matching config.

    ``early``: (time index, wavelength) of frames to store as Helioviewer's first files
    encoded them (``early_encode``), showing the same scene."""
    store = FrameStore(root / "store")
    (root / "annotations/ch").mkdir(parents=True)
    (root / "annotations/ar").mkdir(parents=True)
    (root / "annotations/reports").mkdir(parents=True)
    manifest_lines = []

    for k, time in enumerate(TIMES):
        feature = "coronal_hole" if k % 2 == 0 else "active_region"
        annotated = 193 if feature == "coronal_hole" else 171
        prefix = "ch" if feature == "coronal_hole" else "ar"
        member = f"{prefix}_custom/{time:%Y_%m_%d__%H_%M_%S}_{annotated}.txt"
        annotation = SolarAnnotation(
            source=SourceMetadata(archive=f"{prefix}_custom.zip", original_file=member),
            observation=SolarObservation(timestamp=time, wavelength_angstrom=annotated),
            image_geometry=ImageGeometry(width=SIZE, height=SIZE, solar_radius_pixels=R),
            coordinate_system=ImageCoordinateSystem(origin="upper_left"),
            feature_type=feature,
            polygons=[AnnotationPolygon(source_id=0, vertices=PATCH)],
        )
        (root / f"annotations/{prefix}/{k}.json").write_text(annotation.model_dump_json())

        for wavelength in WAVELENGTHS:
            image = frame_image(feature)
            exptime = 2.0
            extra = {"DATAMEAN": str(bytes_to_dn_per_s(image, wavelength).mean() * exptime)}
            if (k, wavelength) in early:
                image, extra = early_encode(image, wavelength, exptime)
            fits = make_fits(
                wavelength,
                date_obs_text(time),
                NAXIS1=str(SIZE), NAXIS2=str(SIZE),
                CRPIX1=str(CX + 1), CRPIX2=str(SIZE - CY),
                CDELT1="0.6", CDELT2="0.6", CROTA2="0.0", R_SUN=str(R),
                EXPTIME=str(exptime), LVL_NUM="1.5", MISSVALS="0", NSATPIX="0", **extra,
            )
            jp2 = make_jp2(fits, array=image)
            header = HelioviewerJP2Header.from_xml(jp2)
            stored = store.save(
                HelioviewerImage(
                    source_id=AIA_SOURCE_IDS[wavelength], image_id=1 + k, header=header, jp2=jp2
                ),
                retrieved_with={"date": "x", "sourceId": AIA_SOURCE_IDS[wavelength]},
            )
            is_annotated = wavelength == annotated
            record = AnnotationFrameRecord(
                annotation_file=member,
                feature_type=feature,
                annotated_wavelength=annotated,
                wavelength=wavelength,
                source_id=AIA_SOURCE_IDS[wavelength],
                requested_date=time,
                status="stored",
                frame=store.relative(store.path_for(header)),
                sha256=stored.sha256,
                date_obs=header.date_obs,
                time_offset_seconds=0.0,
                exact_match=True if is_annotated else None,
                radius_ratio=1.0 if is_annotated else None,
                recorded_at=time,
            )
            manifest_lines.append(record.model_dump_json())

    (root / "manifest.jsonl").write_text("\n".join(manifest_lines) + "\n")
    config = PreprocessConfig.model_validate(
        {
            "name": "synthetic",
            "paths": {
                "annotations": root / "annotations",
                "frame_store": root / "store",
                "manifest": root / "manifest.jsonl",
                "rejected_reports": root / "annotations/reports",
                "degradation_table": TABLE,
                "output_root": root / "processed",
                "splits_dir": root / "splits",
                "qc_dir": root / "qc",
            },
            "cache_size": CACHE,
            "wavelengths": WAVELENGTHS,
            "qc": {"expected_size": SIZE, "radius_range": [40, 60], "center_tolerance_px": 10},
            "splits": {"years": {2013: {"validation": [6], "test": [9]}}, "buffer_days": 3},
        }
    )
    return root, config
