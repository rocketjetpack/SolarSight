"""MAGFiLO ingest: COCO annotations on GONG H-alpha JPEGs -> FilamentObservation records.

Each unique GONG frame becomes one FilamentObservation: the disk geometry is measured from
the JPEG (``data.gong.fit_limb``; the JPEGs are solar-north-up, checked against AIA 304 by
``scripts/check_magfilo_alignment.py``, in git history at 1f69e99), and every annotator's
polygons and spines are
converted to disk-normalised coordinates. Nothing is repaired or merged; problems become
flags on the record.

Flags:
- ``limb_fit_poor``: rms > 2 px or fewer than 80% of rays kept;
- ``empty_instance``: an annotator instance with no filaments;
- ``polygon_beyond_limb``: a polygon vertex beyond 1.05 R_sun;
- ``degenerate_polygon``: a polygon with (near) zero area after conversion.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from solarsight.data.gong import LimbFit, fit_limb, load_gray, read_header
from solarsight.models.filaments import (
    GONG_SITES,
    AiaAlignment,
    AnnotationInstance,
    FilamentObservation,
    FilamentPolygon,
    GongGeometry,
)

CHIRALITY = {1: "left", 2: "right", 3: "unidentifiable"}
LIMB_RMS_MAX = 2.0
LIMB_KEEP_MIN = 0.8
BEYOND_LIMB = 1.05


def _pairs(flat: list[float]) -> np.ndarray:
    a = np.asarray(flat, dtype=np.float64)
    if a.size % 2:
        raise ValueError("odd number of coordinates")
    return a.reshape(-1, 2)


def _area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def load_coco(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def group_by_file(coco: dict) -> dict[str, dict]:
    """file_name -> {"image": first image entry, "instances": [image entries],
    "annotations": {image_id: [annotation, ...]}}."""
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    files: dict[str, dict] = {}
    for im in coco["images"]:
        f = files.setdefault(im["file_name"], {"image": im, "instances": [], "annotations": {}})
        f["instances"].append(im)
        f["annotations"][im["id"]] = anns.get(im["id"], [])
    return files


def convert_file(entry: dict, fit: LimbFit, header: dict | None, *, dataset_version: str,
                 doi: str, license_name: str,
                 alignment: AiaAlignment | None = None) -> FilamentObservation:
    """One GONG frame's annotations as a FilamentObservation. Flags are computed on the
    GONG-frame coordinates; ``alignment``, if given, is then applied to every polygon and
    spine and recorded on the observation."""
    im = entry["image"]
    flags: list[str] = []
    if fit.rms > LIMB_RMS_MAX or fit.n_points < LIMB_KEEP_MIN * fit.n_rays:
        flags.append("limb_fit_poor")
    instances = []
    for inst in sorted(entry["instances"], key=lambda i: i["id"]):
        filaments = []
        for a in entry["annotations"][inst["id"]]:
            poly = fit.to_disk(_pairs(a["segmentation"][0]) - 0.5)
            spine = fit.to_disk(_pairs(a["spine"]) - 0.5)
            if np.hypot(poly[:, 0], poly[:, 1]).max() > BEYOND_LIMB:
                flags.append("polygon_beyond_limb")
            if _area(poly) < 1e-9:
                flags.append("degenerate_polygon")
                continue
            polygon = [tuple(p) for p in poly.tolist()]
            spine_pts = [tuple(p) for p in spine.tolist()]
            if alignment is not None:
                polygon, spine_pts = alignment.apply(polygon), alignment.apply(spine_pts)
            filaments.append(FilamentPolygon(
                source_id=a["id"], chirality=CHIRALITY[a["category_id"]],
                polygon=polygon, spine=spine_pts,
                area_source_px=float(a["area"]),
            ))
        if not filaments:
            flags.append("empty_instance")
        instances.append(AnnotationInstance(instance_id=inst["id"],
                                            batch_code=inst["id"].split("-")[0],
                                            filaments=filaments))
    stem = Path(im["file_name"]).stem
    site = stem[14] if len(stem) > 14 else "?"
    ts = datetime.strptime(im["date_captured"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    header = header or {}
    geometry = GongGeometry(
        width=im["width"], height=im["height"], cx=fit.cx, cy=fit.cy, radius_px=fit.radius,
        limb_rms_px=fit.rms, limb_points=fit.n_points, limb_rays=fit.n_rays,
        p_angle_deg=header.get("SOLAR-P"), b0_deg=header.get("SOLAR-B0"),
        apparent_radius_arcsec=header.get("SOLAR-R"),
    )
    return FilamentObservation(
        dataset_version=dataset_version, dataset_doi=doi, license=license_name,
        file_name=im["file_name"], image_url=im["url"], timestamp=ts, site_code=site,
        site=GONG_SITES.get(site, "unknown"), geometry=geometry, instances=instances,
        flags=sorted(set(flags)), aia_alignment=alignment,
    )


def convert_with_image(entry: dict, jpg: str | Path, hdr: str | Path | None,
                       **meta) -> FilamentObservation:
    fit = fit_limb(load_gray(jpg))
    header = read_header(hdr) if hdr and Path(hdr).exists() else None
    return convert_file(entry, fit, header, **meta)


def source_polygons(obs: FilamentObservation) -> list[np.ndarray]:
    """Every filament polygon of every instance, on GONG-frame coordinates (any recorded
    AIA alignment undone), for measuring the alignment afresh."""
    return [np.asarray(obs.source_points(f.polygon)) for i in obs.instances for f in i.filaments]


def instance_masks(obs: FilamentObservation, size: int) -> dict[str, np.ndarray]:
    """Union mask of each annotator instance on the canonical grid (bool)."""
    from solarsight.preprocessing.labels import rasterize

    return {i.instance_id: rasterize([f.polygon for f in i.filaments], size) > 0
            for i in obs.instances}


def pairwise_iou(masks: dict[str, np.ndarray]) -> list[float]:
    """IoU for every pair of instances (both empty -> skipped)."""
    keys = sorted(masks)
    out = []
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            m1, m2 = masks[keys[a]], masks[keys[b]]
            union = np.logical_or(m1, m2).sum()
            if union:
                out.append(float(np.logical_and(m1, m2).sum() / union))
    return out
