"""What counts as one coronal hole in one image: the definition shared by
``Detection.holes()`` and the tracker.

- **Outline:** the union of the coronal-hole outputs (every feature named ``coronal_hole*``,
  each at or above its threshold) on the disk, split into 8-connected regions. A hole is one
  region whichever convention drew it; each convention's area inside it is kept.
- **Size:** a region counts if its area at mu >= ``core_mu`` is at least ``min_area`` MSH.
  Foreshortening correction inflates limb pixels up to 10×, so a sliver on the limb could pass
  a rule on total area; this one needs real area on the visible disk.
- **Polar caps:** a region reaching |latitude| >= ``polar_lat`` is polar. Its part poleward of
  ``cap_lat`` joins that hemisphere's cap, one object per hemisphere (caps sit at mu ~0.15, so
  the size rule uses total area). Its parts equatorward of ``cap_lat`` are ordinary holes,
  flagged ``attached_to_cap``.
- **Position:** centroids are area-weighted vector means on the sphere (a plain mean of
  longitudes fails across 0°/360° and around a pole).

These are model predictions, not observations.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from solarsight.preprocessing.geometry import (
    disk_coordinates,
    disk_mask,
    mu_grid,
    pixel_area_msh,
    to_heliographic,
)

MIN_AREA_MSH = 500.0
CORE_MU = 0.3
POLAR_LAT = 70.0
CAP_LAT = 60.0
CAP_EDGE_CMD = 30.0  # caps' edge latitude is read within this distance of the central meridian


def is_hole_feature(feature: str) -> bool:
    return feature.startswith("coronal_hole")


@dataclass
class HoleMap:
    """The holes in one image. ``labels``: (size, size) int32, 0 outside holes, else the
    row's ``object``. ``table``: one row per hole (columns in ``find_holes``). ``union``: every
    pixel in either convention's outline, holes too small to count included."""

    labels: np.ndarray
    table: pd.DataFrame
    features: tuple[str, ...]
    union: np.ndarray


def _heliographic(size: int, b0_deg: float) -> tuple[np.ndarray, np.ndarray]:
    lat, lon = to_heliographic(*disk_coordinates(size), b0_deg)
    return np.degrees(np.nan_to_num(lat)), np.degrees(np.nan_to_num(lon))


def find_holes(probabilities: np.ndarray, features, thresholds: dict[str, float],
               b0_deg: float, l0_deg: float, *, min_area: float = MIN_AREA_MSH,
               core_mu: float = CORE_MU, polar_lat: float = POLAR_LAT,
               cap_lat: float = CAP_LAT) -> HoleMap:
    """Holes in ``probabilities`` ((features, size, size), canonical grid, 0–1).

    Table columns: ``object`` (label), ``kind`` ("hole" or "cap"), ``hemisphere`` (caps),
    ``attached_to_cap``; centroid ``lat``, ``lon`` (from the central meridian) and
    ``carrington_lon`` (degrees); ``area_msh`` (foreshortening-corrected, mu floored at 0.1),
    ``core_area_msh`` (the part at mu >= ``core_mu``), ``area_<feature>`` per convention;
    ``overlap`` (intersection over union of the first two conventions inside the hole);
    ``mu`` (median), ``mean_probability`` (of the highest convention), ``edge_lat`` (caps:
    the equatorward edge near the central meridian), and the centroid ``x``, ``y`` in pixels.
    Rows are ordered by area, largest first; labels follow the same order."""
    features = tuple(features)
    size = probabilities.shape[-1]
    holes = [k for k, f in enumerate(features) if is_hole_feature(f)]
    hole_features = tuple(features[k] for k in holes)
    disk = disk_mask(size)
    masks = [(probabilities[k] >= thresholds[features[k]]) & disk for k in holes]
    union = np.logical_or.reduce(masks) if masks else np.zeros((size, size), bool)
    area = pixel_area_msh(size)
    mu = mu_grid(size)
    lat, lon = _heliographic(size, b0_deg)

    n, regions = cv2.connectedComponents(union.astype(np.uint8), connectivity=8)
    index = np.arange(1, n)
    core = np.bincount(regions.ravel(), weights=(area * (mu >= core_mu)).ravel(), minlength=n)
    north = np.asarray(ndimage.maximum(lat, regions, index)) if n > 1 else np.zeros(0)
    south = np.asarray(ndimage.minimum(lat, regions, index)) if n > 1 else np.zeros(0)

    keep = np.zeros(n, bool)
    polar = {"N": [], "S": []}
    for j in index:
        if north[j - 1] >= polar_lat:
            polar["N"].append(j)
        elif south[j - 1] <= -polar_lat:
            polar["S"].append(j)
        elif core[j] >= min_area:
            keep[j] = True

    # (kind, hemisphere, attached, pixels); ordinary holes are labelled through a lookup.
    candidates: list[tuple[str, str, bool, np.ndarray | None]] = (
        [("hole", "", False, None)] * int(keep.sum()))
    lut = np.zeros(n, np.int64)
    lut[keep] = np.arange(1, keep.sum() + 1)
    staged = lut[regions]
    edges = {}
    for hemisphere, members in polar.items():
        if not members:
            continue
        full = np.isin(regions, members)
        cap = full & ((lat >= cap_lat) if hemisphere == "N" else (lat <= -cap_lat))
        if area[cap].sum() >= min_area:
            candidates.append(("cap", hemisphere, False, cap))
            near = full & (np.abs(lon) <= CAP_EDGE_CMD)
            edges[len(candidates)] = (float(np.percentile(np.abs(lat[near]), 2))
                                      if near.any() else float("nan"))
        rest = full & ~cap
        m, pieces = cv2.connectedComponents(rest.astype(np.uint8), connectivity=8)
        piece_core = np.bincount(pieces.ravel(), weights=(area * (mu >= core_mu)).ravel(),
                                 minlength=m)
        for p in range(1, m):
            if piece_core[p] >= min_area:
                candidates.append(("hole", "", True, pieces == p))
    for label, (_, _, _, pix) in enumerate(candidates, start=1):
        if pix is not None:
            staged[pix] = label

    table = _measure(staged, len(candidates), probabilities, holes, hole_features, masks, area,
                     mu, lat, lon, l0_deg, core_mu)
    table.insert(1, "kind", [c[0] for c in candidates])
    table.insert(2, "hemisphere", [c[1] for c in candidates])
    table.insert(3, "attached_to_cap", [c[2] for c in candidates])
    table["edge_lat"] = [edges.get(k, float("nan")) for k in range(1, len(candidates) + 1)]

    # Relabel largest first.
    order = table.sort_values(["area_msh", "object"], ascending=[False, True])["object"]
    relabel = np.zeros(len(candidates) + 1, np.int32)
    relabel[order.to_numpy()] = np.arange(1, len(order) + 1)
    labels = relabel[staged]
    table = table.loc[order.index].reset_index(drop=True)
    table["object"] = np.arange(1, len(table) + 1)
    return HoleMap(labels=labels.astype(np.int32), table=table, features=hole_features,
                   union=union)


def _measure(labels, n, probabilities, holes, hole_features, masks, area, mu, lat, lon,
             l0_deg, core_mu) -> pd.DataFrame:
    flat = labels.ravel()
    m = n + 1
    w = area.ravel()
    total = np.bincount(flat, weights=w, minlength=m)
    safe = np.maximum(total, 1e-12)

    def mean(values):
        return np.bincount(flat, weights=w * values.ravel(), minlength=m) / safe

    rlat, rlon = np.radians(lat), np.radians(lon)
    vx, vy, vz = (mean(np.cos(rlat) * np.cos(rlon)), mean(np.cos(rlat) * np.sin(rlon)),
                  mean(np.sin(rlat)))
    clat = np.degrees(np.arctan2(vz, np.hypot(vx, vy)))
    clon = np.degrees(np.arctan2(vy, vx))
    yy, xx = np.mgrid[0:labels.shape[0], 0:labels.shape[1]]
    table = {
        "object": np.arange(1, m),
        "lat": clat[1:], "lon": clon[1:], "carrington_lon": ((l0_deg + clon) % 360)[1:],
        "area_msh": total[1:],
        "core_area_msh": np.bincount(flat, weights=(area * (mu >= core_mu)).ravel(),
                                     minlength=m)[1:],
    }
    for f, mask in zip(hole_features, masks, strict=True):
        table[f"area_{f}"] = np.bincount(flat, weights=(area * mask).ravel(), minlength=m)[1:]
    if len(masks) >= 2:
        inter = np.bincount(flat, weights=(masks[0] & masks[1]).ravel(), minlength=m)
        either = np.bincount(flat, weights=(masks[0] | masks[1]).ravel(), minlength=m)
        table["overlap"] = (inter / np.maximum(either, 1))[1:]
    else:
        table["overlap"] = np.full(n, np.nan)
    table["mu"] = (np.asarray(ndimage.median(mu, labels, np.arange(1, m)), float) if n
                   else np.zeros(0))
    best = (probabilities[holes].max(axis=0) if holes
            else np.zeros(labels.shape, np.float32))
    table["mean_probability"] = mean(best.astype(np.float64))[1:]
    table["x"], table["y"] = mean(xx.astype(np.float64))[1:], mean(yy.astype(np.float64))[1:]
    return pd.DataFrame(table)
