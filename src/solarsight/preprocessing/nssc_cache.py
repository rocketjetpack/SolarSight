"""A training cache of NSSC coronal-hole masks on the daily-sweep AIA frames.

Same layout as ``cache.build_cache`` (images.npy, samples.parquet, frames.parquet,
labels.json, preprocess_config.json, report.json), so ``CacheReader``, ``ScssNetDataset``,
the trainer and ``analysis.diagnostics`` read it unchanged.

Labels: the coronal-hole (CH) submodule of the NSSC solar situation-awareness dataset
(Li et al. 2026, Sci. Data 13, 1645; Science Data Bank doi:10.57760/sciencedb.space.03541,
V3; ``scripts/fetch_nssc.py`` downloads just these masks). One mask per day, 13 May 2010 -
31 May 2024 (3,824 masks; none in 2018, 18 days in
2021), drawn on AIA 193 mostly at 03-05 UT. 3,581 of them match a daily frame, the first
on 2010-08-01; the one "2018" sample is a 2019-01-01 mask on a 2018-12-31 frame.
Per the precursor preprint (arXiv:2508.06892): drawn by SEPC
forecasters in LabelMe on AIA 193 for 2010-2022, cross-checked against SWPC synoptic maps; a
model (SV1) then relabelled 2010-2022 and added polar CHs that had been left out, with human
review; which masks are model-made is not recorded per file. So these labels are independent
of SPoCA (the SCSS-Net lineage) but not entirely of SWPC.

Mask grid (the dataset's Code/AIA_processing.py, and checked against SCSS-Net labels: IoU
0.52 aligned against 0.05 flipped north-south): 512 x 512, uint8 0/1, disk centred, frame
half-width 1.1 R_sun, row 0 north, column 0 east.

Frames come from a daily cache (one ~00 UT frame per day, registered, quality-checked and
normalised exactly as in training). Its images.npy and frames_hist.npy are hard links, not
copies: a rebuilt daily cache gets new files and leaves these intact. Every row of the daily
cache is kept so ``sample_index`` still indexes images.npy; rows without a matched mask are
split ``excluded``. Sample ids start with the frame time (``YYYY_MM_DD__HH_MM_SS_nssc``), as
the evaluation code expects.

Each mask is matched one-to-one to the nearest daily frame within ``max_gap_hours``. Its
outlines are traced on a 4x nearest-upsampled copy (holes are filled: polygons cannot carry
them, and they are 0.08% of the CH area), simplified to within half a mask pixel, moved
from the 1.1 R_sun framing to disk-normalised coordinates and derotated from the mask time
to the frame time (differential rotation, synodic). Vertices beyond the limb (0.9% of CH
pixels) or rotated behind it are pulled onto it. Every matched mask has at least one CH, so
there are no empty targets.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from astropy.time import Time
from sunpy.coordinates import sun

from solarsight.config import NsscCacheConfig
from solarsight.io import atomic_write, git_revision
from solarsight.preprocessing.daily_cache import partial_dir, publish
from solarsight.preprocessing.samples import FEATURES
from solarsight.preprocessing.splits import assign_splits

FEATURE = "coronal_hole"
EXCLUDED = "excluded"
MASK_SIZE = 512
MASK_HALF_WIDTH = 1.1  # R_sun from disk centre to the mask's edge
MASK_NAME = re.compile(r"AIA(\d{8})_(\d{4})_0193\.npy")
UPSAMPLE = 4
SIMPLIFY_PX = 0.5  # mask pixels
LIMB = 1.0 - 1e-6


def synodic_rate_deg_per_day(lat_rad: np.ndarray) -> np.ndarray:
    """Differential rotation (Howard, Harvey & Forgach 1990 sidereal, minus Earth's 0.9856)."""
    s2 = np.sin(lat_rad) ** 2
    return 14.713 - 2.396 * s2 - 1.787 * s2**2 - 0.9856


def mask_times(mask_dir: Path) -> pd.DataFrame:
    """mask file name and its time (UTC), sorted by time."""
    rows = []
    for path in mask_dir.iterdir():
        m = MASK_NAME.fullmatch(path.name)
        if m:
            t = datetime.strptime(m[1] + m[2], "%Y%m%d%H%M").replace(tzinfo=UTC)
            rows.append((path.name, pd.Timestamp(t)))
    return pd.DataFrame(rows, columns=["mask", "mask_time"]).sort_values("mask_time",
                                                                          ignore_index=True)


def trace(mask: np.ndarray) -> tuple[list[np.ndarray], int]:
    """Outer outlines of a mask as (N, 2) arrays of (column, row) in mask pixels, and the
    number of holes left out."""
    up = cv2.resize((mask > 0).astype(np.uint8), None, fx=UPSAMPLE, fy=UPSAMPLE,
                    interpolation=cv2.INTER_NEAREST)
    contours, hierarchy = cv2.findContours(up, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outlines, holes = [], 0
    for contour, h in zip(contours, hierarchy[0] if hierarchy is not None else []):
        if h[3] >= 0:
            holes += 1
            continue
        simple = cv2.approxPolyDP(contour, SIMPLIFY_PX * UPSAMPLE, closed=True)[:, 0, :]
        if len(simple) < 3:
            continue
        outlines.append((simple.astype(np.float64) + 0.5) / UPSAMPLE - 0.5)
    return outlines, holes


def to_canonical(points: np.ndarray, mask_time: pd.Timestamp, frame_time: pd.Timestamp,
                 b0_mask_deg: float, b0_frame_deg: float) -> tuple[np.ndarray, int]:
    """Mask pixels (column, row) to disk-normalised canonical coordinates (x east-to-west,
    y down) at ``frame_time``; also the number of vertices pulled onto the limb."""
    c = (MASK_SIZE - 1) / 2
    radius = MASK_SIZE / 2 / MASK_HALF_WIDTH
    x = (points[:, 0] - c) / radius
    y = (c - points[:, 1]) / radius  # up = north
    r = np.hypot(x, y)
    pulled = r > LIMB
    x = np.where(pulled, x / r * LIMB, x)
    y = np.where(pulled, y / r * LIMB, y)
    z = np.sqrt(np.clip(1 - x**2 - y**2, 0, None))

    b1, b0 = np.deg2rad(b0_mask_deg), np.deg2rad(b0_frame_deg)
    lat = np.arcsin(np.clip(y * np.cos(b1) + z * np.sin(b1), -1, 1))
    lon = np.arctan2(x, z * np.cos(b1) - y * np.sin(b1))
    days = (frame_time - mask_time).total_seconds() / 86400
    lon = lon + np.deg2rad(synodic_rate_deg_per_day(lat) * days)
    x0 = np.cos(lat) * np.sin(lon)
    y0 = np.sin(lat) * np.cos(b0) - np.cos(lat) * np.cos(lon) * np.sin(b0)
    z0 = np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(lon) * np.cos(b0)
    behind = z0 < 0
    r0 = np.hypot(x0, y0)
    x0 = np.where(behind, x0 / r0 * LIMB, x0)
    y0 = np.where(behind, y0 / r0 * LIMB, y0)
    return np.stack([x0, -y0], axis=1), int(pulled.sum() + (behind & ~pulled).sum())


def match_frames(masks: pd.DataFrame, frame_times: pd.Series, max_gap: pd.Timedelta
                 ) -> pd.DataFrame:
    """One-to-one matches mask -> nearest frame within ``max_gap`` (nearest mask wins a
    frame claimed twice). Adds columns sample_index (or -1) and match ("ok", "no_frame",
    "frame_taken")."""
    order = frame_times.sort_values()
    idx = pd.DatetimeIndex(order.to_numpy())
    pos = idx.get_indexer(pd.DatetimeIndex(masks.mask_time), method="nearest")
    nearest = order.index.to_numpy()[pos]
    gap = (idx[pos] - pd.DatetimeIndex(masks.mask_time))
    out = masks.copy()
    out["sample_index"] = np.where(np.abs(gap) <= max_gap, nearest, -1)
    out["gap_h"] = gap.total_seconds() / 3600
    out["match"] = np.where(out.sample_index >= 0, "ok", "no_frame")
    ok = out[out.match == "ok"].assign(abs_gap=lambda d: d.gap_h.abs())
    taken = ok.sort_values("abs_gap").duplicated("sample_index")
    out.loc[taken[taken].index, ["match", "sample_index"]] = ["frame_taken", -1]
    return out


def _same_normalization(a: dict, b: dict) -> bool:
    return (a["normalization"] == b["normalization"]
            and a.get("harmonization") == b.get("harmonization")
            and a["wavelengths"] == b["wavelengths"] and a["cache_size"] == b["cache_size"])


def build_nssc_cache(config: NsscCacheConfig, *, limit: int | None = None,
                     overwrite: bool = False) -> Path:
    out_dir = config.output_root / config.name
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} exists; pass overwrite=True to rebuild it")
    frames_meta = json.loads((config.frames_cache / "preprocess_config.json").read_text())
    train_meta = json.loads((config.train_cache / "preprocess_config.json").read_text())
    if not _same_normalization(frames_meta, train_meta):
        raise ValueError(f"{config.frames_cache} normalisation differs from {config.train_cache}")
    wavelengths = list(frames_meta["wavelengths"])

    daily = pd.read_parquet(config.frames_cache / "samples.parquet")
    if not (daily.sample_index.to_numpy() == np.arange(len(daily))).all():
        raise ValueError("frames cache sample_index is not its row number")
    frame_times = pd.to_datetime(daily.time, utc=True)
    masks = mask_times(config.masks)
    if limit is not None:
        masks = masks.iloc[:limit]
    matches = match_frames(masks, frame_times, pd.Timedelta(hours=config.max_gap_hours))
    any_channel = daily[[f"available_{w}" for w in wavelengths]].any(axis=1)
    no_channels = (matches.match == "ok") & ~any_channel.reindex(
        matches.sample_index.clip(lower=0)).to_numpy()
    matches.loc[no_channels, "match"] = "no_channels"
    used = matches[matches.match == "ok"].set_index("sample_index").sort_index()

    t_frame = frame_times.loc[used.index]
    b0_frame = sun.B0(Time(t_frame.dt.tz_convert(None).to_numpy())).to_value("deg")
    b0_mask = sun.B0(Time(used.mask_time.dt.tz_convert(None).to_numpy())).to_value("deg")
    splits = assign_splits([t.to_pydatetime() for t in t_frame], config.splits)

    table = daily.copy()
    table["daily_sample_id"] = table.sample_id
    table["sample_id"] = [f"{t:%Y_%m_%d__%H_%M_%S}_nssc" for t in frame_times]
    table["split"] = EXCLUDED
    table["exclusion_reason"] = "no_mask"
    for column, value in (("nssc_mask", ""), ("nssc_gap_h", np.nan),
                          ("polygons", 0), ("holes_filled", 0), ("vertices_on_limb", 0)):
        table[column] = value
    table["nssc_time"] = pd.Series(pd.NaT, index=table.index, dtype="datetime64[ns, UTC]")
    for feature in FEATURES:
        table[f"has_{feature}"] = False
        table[f"flags_{feature}"] = ""

    labels = {}
    for k, (i, m) in enumerate(used.iterrows()):
        mask = np.load(config.masks / m["mask"], allow_pickle=False)
        if mask.shape != (MASK_SIZE, MASK_SIZE):
            raise ValueError(f"{m['mask']}: shape {mask.shape}")
        outlines, holes = trace(mask)
        polygons, on_limb = [], 0
        for outline in outlines:
            xy, n = to_canonical(outline, m.mask_time, t_frame.loc[i], b0_mask[k], b0_frame[k])
            polygons.append([(float(x), float(y)) for x, y in xy])
            on_limb += n
        labels[table.at[i, "sample_id"]] = {FEATURE: polygons}
        table.loc[i, ["split", "exclusion_reason", "nssc_mask", "nssc_time", "nssc_gap_h",
                      "polygons", "holes_filled", "vertices_on_limb", f"has_{FEATURE}"]] = [
            splits[k], "", m["mask"], m.mask_time, m.gap_h, len(polygons), holes, on_limb,
            True]

    tmp = partial_dir(out_dir)
    for name in ("images.npy", "frames_hist.npy"):
        os.link(config.frames_cache / name, tmp / name)  # same filesystem; no copy
    frames = pd.read_parquet(config.frames_cache / "frames.parquet")
    frames["split"] = table.split.to_numpy()[frames.sample_index.to_numpy()]
    table.to_parquet(tmp / "samples.parquet", index=False)
    frames.to_parquet(tmp / "frames.parquet", index=False)
    atomic_write(tmp / "labels.json", json.dumps(labels).encode("utf-8"))

    meta = dict(frames_meta)
    meta.update({
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": git_revision(),
        "kind": "nssc_coronal_hole",
        "features": [FEATURE],
        "label_dataset": {"name": "NSSC solar situation awareness, CH submodule",
                          "version": "V3", "doi": "10.57760/sciencedb.space.03541",
                          "paper": "Li et al. 2026, Sci. Data 13, 1645",
                          "license": "CC BY 4.0"},
        "masks": str(config.masks),
        "frames_from": str(config.frames_cache),
        "frames_cache_created_at": frames_meta.get("created_at"),
        "normalization_from": str(config.train_cache),
        "train_cache_created_at": train_meta.get("created_at"),
        "nssc_config": json.loads(config.model_dump_json()),
        "tracing": {"upsample": UPSAMPLE, "simplify_px": SIMPLIFY_PX,
                    "mask_half_width_rsun": MASK_HALF_WIDTH, "rotation": "Howard et al. 1990"},
        "limit": limit,
    })
    atomic_write(tmp / "preprocess_config.json", json.dumps(meta, indent=2).encode())

    usable = table[table[f"has_{FEATURE}"]]
    report = {
        "masks": len(matches),
        "mask_matches": Counter(matches.match),
        "samples": len(table),
        "splits": usable.split.value_counts().to_dict(),
        "by_year": {str(y): g.split.value_counts().to_dict()
                    for y, g in usable.groupby(pd.to_datetime(usable.time, utc=True).dt.year)},
        "gap_hours": {"median": float(usable.nssc_gap_h.median()),
                      "min": float(usable.nssc_gap_h.min()),
                      "max": float(usable.nssc_gap_h.max())},
        "polygons_per_sample_median": float(usable.polygons.median()),
        "samples_with_holes_filled": int((usable.holes_filled > 0).sum()),
        "vertices_on_limb": int(usable.vertices_on_limb.sum()),
        "all_channels_available": int(usable[[f"available_{w}" for w in wavelengths]]
                                      .all(axis=1).sum()),
    }
    atomic_write(tmp / "report.json", json.dumps(report, indent=2, default=str).encode())

    if limit is None:
        config.splits_dir.mkdir(parents=True, exist_ok=True)
        lists = {n: table.loc[table.split == n, "sample_id"].tolist()
                 for n in ("train", "validation", "test")}
        atomic_write(config.splits_dir / f"{config.name}.json",
                     json.dumps(lists, indent=2).encode())
    publish(tmp, out_dir)
    return out_dir


__all__ = ["EXCLUDED", "FEATURE", "build_nssc_cache", "match_frames", "mask_times",
           "to_canonical", "trace"]
