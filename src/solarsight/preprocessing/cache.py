"""Build the preprocessed training cache.

Output, under ``{output_root}/{name}/``:

- images.npy          (N, C, S, S) uint8 Helioviewer bytes, registered to the
                      canonical grid (disk centred, north up, radius 400/1024 * S).
                      Normalisation is applied at load time via per-frame LUTs.
- samples.parquet     one row per sample: time, split, label flags, and per
                      channel: availability, frame, level, on-disk median byte.
- frames.parquet      one row per frame: header values, image statistics, QC flags.
- frames_hist.npy     (n_frames, 256) on-disk byte histograms, row-aligned with
                      frames.parquet (normalisation constants and drift plots).
- labels.json         polygons per sample and feature in disk-normalised coordinates.
- label_qc.parquet, polygon_qc.parquet
- preprocess_config.json   config, normalisation constants, level-harmonisation maps
- report.json

The build writes to a temporary sibling directory and renames it at the end,
so an interrupted run never leaves a half-written cache in place.
"""

import json
import multiprocessing as mp
import shutil
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from solarsight.config import PreprocessConfig
from solarsight.data.frame_store import FrameStore
from solarsight.data.scss_net_images import load_manifest
from solarsight.io import atomic_write, git_revision
from solarsight.models.annotations import SolarAnnotation
from solarsight.preprocessing import qc
from solarsight.preprocessing.frame import load_registered_frame, reduction_level
from solarsight.preprocessing.geometry import CANONICAL_RADIUS_FRACTION, DiskGeometry
from solarsight.preprocessing.intensity import (
    HV_SCALING,
    ChannelNorm,
    DegradationModel,
    fit_channel_norm,
    level_shift,
    quantile_map,
)
from solarsight.preprocessing.labels import (
    contrast_ratio,
    contrast_surface,
    estimate_offset,
    normalize_polygons,
    polygon_max_radius,
    polygon_qc,
)
from solarsight.preprocessing.review import load_reviews, rejected_frames
from solarsight.preprocessing.samples import FEATURES, Sample, assemble_samples
from solarsight.preprocessing.splits import assign_splits

CACHE_FORMAT_VERSION = 2
FEATURE_SIGN = {"coronal_hole": -1.0, "active_region": 1.0}  # darker / brighter than the disk

__all__ = [
    "apply_review",
    "build_cache",
    "exclusion_reasons",
    "load_annotations",
    "reduction_level",
    "refit_normalization",
    "summarize",
]


def load_annotations(root: Path) -> list[SolarAnnotation]:
    paths = [p for d in ("ar", "ch") for p in sorted((root / d).glob("*.json"))]
    if not paths:
        raise FileNotFoundError(f"No annotation JSON files under {root}")
    return [SolarAnnotation.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]


# --- worker -------------------------------------------------------------------

_WORKER: dict = {}


def _init_worker(images_path: str, store_root: str, cache_size: int,
                 check_inversion: bool = True) -> None:
    _WORKER["images"] = np.load(images_path, mmap_mode="r+")
    _WORKER["store"] = FrameStore(store_root)
    _WORKER["size"] = cache_size
    _WORKER["check_inversion"] = check_inversion


def _process_frame(task: tuple[int, int, int, str]) -> tuple[dict, np.ndarray]:
    sample_index, channel_index, wavelength, frame_path = task
    frame = load_registered_frame(
        _WORKER["store"], frame_path, _WORKER["size"], check_sha256=True,
        check_inversion=_WORKER["check_inversion"],
    )
    _WORKER["images"][sample_index, channel_index] = frame.image
    header, keywords = frame.header, frame.keywords
    histogram = qc.disk_histogram(frame.image)

    row = {
        "sample_index": sample_index,
        "channel_index": channel_index,
        "wavelength": wavelength,
        "frame": frame_path,
        "date_obs": header.date_obs,
        "lvl_num": frame.level,
        "quality": header.quality,
        "missvals": qc.keyword_int(keywords, "MISSVALS"),
        "nsatpix": qc.keyword_int(keywords, "NSATPIX"),
        "exptime": header.exptime,
        "crpix1": header.crpix1,
        "crpix2": header.crpix2,
        "cdelt1": header.cdelt1,
        "crota2": header.crota2,
        "r_sun": header.r_sun_pixels,
        "decode_level": frame.decode_level,
        "sha256_ok": frame.sha256_ok,
        "inversion_ratio": (float("nan") if frame.inversion_ratio is None
                            else frame.inversion_ratio),  # NaN: not checked
        **scaling_columns(frame.scaling),
        "flags_static": ";".join(qc.keyword_flags(keywords)
                                 + (["unknown_byte_scaling"] if frame.scaling_error else [])),
    }
    row.update(qc.image_stats(frame.image, histogram))
    return row, histogram


def scaling_columns(scaling) -> dict:
    """A frame's byte scaling as frames-table columns (empty kind: the standard scaling)."""
    if scaling is None:
        return {"scale_kind": "", "scale_low": float("nan"), "scale_high": float("nan")}
    return {"scale_kind": scaling.kind, "scale_low": float(scaling.low),
            "scale_high": float(scaling.high)}


def sample_scaling_columns(frame_row, wavelength: int) -> dict:
    """scale_kind_<w>, scale_low_<w>, scale_high_<w> for a samples-table row, from the
    channel's frames-table row (None: no frame; standard scaling)."""
    kind = "" if frame_row is None else str(frame_row["scale_kind"] or "")
    return {
        f"scale_kind_{wavelength}": kind,
        f"scale_low_{wavelength}": float(frame_row["scale_low"]) if kind else float("nan"),
        f"scale_high_{wavelength}": float(frame_row["scale_high"]) if kind else float("nan"),
    }


def _run_workers(tasks, init_args, workers: int, progress: bool) -> list[tuple[dict, np.ndarray]]:
    if workers > 1:
        with mp.get_context("fork").Pool(workers, _init_worker, init_args) as pool:
            return list(
                tqdm(
                    pool.imap_unordered(_process_frame, tasks, chunksize=4),
                    total=len(tasks),
                    disable=not progress,
                    unit="frame",
                )
            )
    _init_worker(*init_args)
    try:
        return [_process_frame(t) for t in tqdm(tasks, disable=not progress, unit="frame")]
    finally:
        _WORKER.clear()


# --- helpers ------------------------------------------------------------------


def _join(flags: list[str]) -> str:
    return ";".join(f for f in flags if f)


def _frame_qc(
    frames: pd.DataFrame, store: FrameStore, config: PreprocessConfig
) -> tuple[list[str], list[str]]:
    """All flags and the subset that excludes the frame, per frame row."""
    outliers = qc.flag_outliers(
        frames,
        window_days=config.qc.rolling_window_days,
        z_threshold=config.qc.outlier_z,
        saturation_fraction=config.qc.saturation_flag_fraction,
    )
    group_median = frames.groupby(["wavelength", frames["lvl_num"].fillna(-1)])[
        "inversion_ratio"
    ].transform("median")
    rejected = rejected_frames(load_reviews(config.qc.review_file))

    all_flags, excluded = [], []
    for index, row in frames.iterrows():
        flags = qc.header_flags(
            store.load(row["frame"]).header,
            expected_size=config.qc.expected_size,
            center_tolerance_px=config.qc.center_tolerance_px,
            radius_range=config.qc.radius_range,
            cdelt_range=config.qc.cdelt_range,
        )
        flags += [f for f in row["flags_static"].split(";") if f]
        quality = None if pd.isna(row["quality"]) else int(row["quality"])
        bits = qc.quality_bits(quality, config.qc.expected_quality_bits)
        flags += [f"quality_bit_{bit}" for bit in bits]
        if pd.notna(row["sha256_ok"]) and not bool(row["sha256_ok"]):
            flags.append("sha256_mismatch")
        ratio = row["inversion_ratio"]
        if ratio is not None and np.isfinite(ratio) and np.isfinite(group_median[index]):
            if abs(ratio / group_median[index] - 1) > config.qc.inversion_tolerance:
                flags.append("inversion_outlier")
        flags += [f for f in outliers[index].split(";") if f]

        all_flags.append(_join(flags))
        excluded.append(exclusion_reasons(_join(flags), row["frame"], config, rejected))
    return all_flags, excluded


def _requalify(flags: str, quality, config: PreprocessConfig) -> str:
    """Replace a frame's QUALITY-bit flags using the config's expected bits."""
    kept = [f for f in flags.split(";") if f and not f.startswith("quality_bit_")]
    quality = None if pd.isna(quality) else int(quality)
    bits = qc.quality_bits(quality, config.qc.expected_quality_bits)
    return _join([f"quality_bit_{bit}" for bit in bits] + kept)


def exclusion_reasons(
    flags: str, frame: str, config: PreprocessConfig, rejected: set[str]
) -> str:
    """Why a frame is unavailable (';'-joined), from its flags, the config and reviews."""
    reasons = []
    for flag in (f for f in flags.split(";") if f):
        if flag in config.qc.exclude_flags:
            reasons.append(flag)
        elif flag.startswith("quality_bit_"):
            if int(flag.removeprefix("quality_bit_")) in config.qc.exclude_quality_bits:
                reasons.append(flag)
    if frame in config.qc.exclude_frames:
        reasons.append("manual")
    if frame in rejected:
        reasons.append("manual_review")
    return _join(reasons)


def _harmonization_maps(
    frames: pd.DataFrame, histograms: np.ndarray, config: PreprocessConfig
) -> dict[int, list[float] | None]:
    """Per channel: quantile map from level-1.0 onto level-1.5 bytes (None = identity).

    A channel is mapped only when its two levels differ by more than
    ``harmonization_min_shift_bytes`` somewhere between the 5th and 95th percentile.
    """
    start = pd.Timestamp(config.intensity.harmonization_start, tz="UTC")
    end = pd.Timestamp(config.intensity.harmonization_end, tz="UTC")
    window = (frames["date_obs"] >= start) & (frames["date_obs"] < end) & (frames["excluded"] == "")
    maps: dict[int, list[float] | None] = {}
    for wavelength in config.wavelengths:
        sel = window & (frames["wavelength"] == wavelength)
        old = sel & (frames["lvl_num"] == 1.0)
        new = sel & (frames["lvl_num"] == 1.5)
        if old.sum() < 5 or new.sum() < 5:
            maps[wavelength] = None
            continue
        source = histograms[old.to_numpy()].sum(0)
        target = histograms[new.to_numpy()].sum(0)
        if level_shift(source, target) <= config.intensity.harmonization_min_shift_bytes:
            maps[wavelength] = None
            continue
        maps[wavelength] = [float(v) for v in quantile_map(source, target)]
    return maps


def harmonization_for(maps: dict, wavelength: int, level: float) -> np.ndarray | None:
    mapping = maps.get(wavelength) if maps else None
    if mapping is None or level != 1.0:
        return None
    return np.asarray(mapping, dtype=np.float64)


def _channel_norms(
    frames: pd.DataFrame,
    histograms: np.ndarray,
    maps: dict,
    config: PreprocessConfig,
) -> dict[int, ChannelNorm]:
    usable = frames["excluded"] == ""
    train = usable & (frames["split"] == "train")
    if not train.any():  # e.g. a trial run with no training samples
        train = usable
    norms = {}
    for wavelength in config.wavelengths:
        sel = (train & (frames["wavelength"] == wavelength)).to_numpy()
        rows = frames[sel]
        norms[wavelength] = fit_channel_norm(
            wavelength,
            histograms[sel],
            rows["disk_median"].to_numpy(),
            [harmonization_for(maps, wavelength, lvl) for lvl in rows["lvl_num"]],
            floor_percentile=config.intensity.floor_percentile,
            ceil_percentile=config.intensity.ceil_percentile,
            max_clip_fraction=config.intensity.max_clip_fraction,
        )
    return norms


# --- build --------------------------------------------------------------------


def build_cache(
    config: PreprocessConfig,
    *,
    limit: int | None = None,
    workers: int = 1,
    overwrite: bool = False,
    progress: bool = False,
    repo_root: Path = Path("."),
) -> Path:
    paths = config.paths
    out_dir = paths.output_root / config.name
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} exists; pass overwrite=True to rebuild it")

    annotations = load_annotations(paths.annotations)
    by_file = {a.source.original_file: a for a in annotations}
    samples: Sequence[Sample] = assemble_samples(
        annotations,
        load_manifest(paths.manifest),
        wavelengths=config.wavelengths,
        merge_window=timedelta(seconds=config.merge_window_seconds),
    )
    if limit is not None:
        samples = samples[:limit]
    if not samples:
        raise ValueError("No samples to process")
    split_names = assign_splits([s.time for s in samples], config.splits)

    tmp_dir = out_dir.with_name(f".{out_dir.name}.partial")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    size, n_channels = config.cache_size, len(config.wavelengths)
    images_path = tmp_dir / "images.npy"
    np.lib.format.open_memmap(
        images_path, mode="w+", dtype=np.uint8, shape=(len(samples), n_channels, size, size)
    )
    tasks = [
        (i, c, frame.wavelength, frame.frame)
        for i, sample in enumerate(samples)
        for c, frame in enumerate(sample.frames)
        if frame.frame is not None
    ]
    results = _run_workers(
        tasks, (str(images_path), str(paths.frame_store), size), workers, progress
    )

    # Frames table and histograms, in a stable order.
    order = sorted(range(len(results)), key=lambda k: results[k][0]["sample_index"] * 100
                   + results[k][0]["channel_index"])
    frames = pd.DataFrame([results[k][0] for k in order])
    histograms = np.stack([results[k][1] for k in order]).astype(np.int32)
    frames["date_obs"] = pd.to_datetime(frames["date_obs"], utc=True)
    frames["split"] = [split_names[i] for i in frames["sample_index"]]

    store = FrameStore(paths.frame_store)
    frames["flags"], frames["excluded"] = _frame_qc(frames, store, config)
    frames = frames.drop(columns="flags_static")

    degradation = DegradationModel(paths.degradation_table, config.intensity.calibration_version)
    frames["degradation"] = [
        degradation.factor(int(w), t.to_pydatetime())
        for w, t in zip(frames["wavelength"], frames["date_obs"], strict=True)
    ]

    maps = _harmonization_maps(frames, histograms, config)
    norms = _channel_norms(frames, histograms, maps, config)

    # Labels, label QC and offset surfaces.
    images = np.load(images_path, mmap_mode="r")
    frame_lookup = frames.set_index(["sample_index", "wavelength"])
    labels_out: dict[str, dict[str, list]] = {}
    label_rows, polygon_rows = [], []
    surfaces: dict[str, list[np.ndarray]] = {f: [] for f in FEATURES}
    surface_years: dict[str, list[int]] = {f: [] for f in FEATURES}
    offset = tuple(config.labels.global_offset_px)
    for i, sample in enumerate(samples):
        labels_out[sample.sample_id] = {}
        for label in sample.labels:
            annotation = by_file[label.annotation_file]
            header = store.load(label.annotated_frame).header
            polygons = normalize_polygons(annotation, DiskGeometry.from_header(header), offset)
            channel = config.wavelengths.index(label.annotated_wavelength)
            image = np.asarray(images[i, channel])
            ratio = contrast_ratio(image, polygons, config.labels.contrast_max_radius)
            max_r = max(polygon_max_radius(p) for p in polygons)
            per_polygon = polygon_qc(image, polygons)

            flags = []
            if ratio is not None and label.feature_type == "coronal_hole":
                if ratio > config.labels.coronal_hole_max_contrast:
                    flags.append("low_contrast")
            if ratio is not None and label.feature_type == "active_region":
                if ratio < config.labels.active_region_min_contrast:
                    flags.append("low_contrast")
            if max_r > config.labels.max_vertex_radius:
                flags.append("vertex_beyond_limit")
            if any(p["self_intersecting"] for p in per_polygon):
                flags.append("self_intersecting_polygon")

            unusable = bool(frame_lookup.loc[(i, label.annotated_wavelength)]["excluded"])
            labels_out[sample.sample_id][label.feature_type] = polygons
            label_rows.append(
                {
                    "sample_index": i,
                    "sample_id": sample.sample_id,
                    "feature_type": label.feature_type,
                    "annotation_file": label.annotation_file,
                    "annotated_frame": label.annotated_frame,
                    "n_polygons": len(polygons),
                    "contrast_ratio": ratio,
                    "max_vertex_radius": max_r,
                    "flags": _join(flags),
                    "unusable": unusable,
                }
            )
            for k, row in enumerate(per_polygon):
                polygon_rows.append(
                    {"sample_id": sample.sample_id, "feature_type": label.feature_type,
                     "polygon": k, **row}
                )
            if not unusable:
                surfaces[label.feature_type].append(
                    contrast_surface(
                        image, polygons, config.labels.offset_search_px,
                        FEATURE_SIGN[label.feature_type],
                    )
                )
                surface_years[label.feature_type].append(sample.time.year)
    del images
    label_table = pd.DataFrame(label_rows)
    polygon_table = pd.DataFrame(polygon_rows)
    label_offset = _offset_report(surfaces, surface_years, frames, size)

    # Samples table.
    sample_rows = []
    for i, sample in enumerate(samples):
        row = {
            "sample_index": i,
            "sample_id": sample.sample_id,
            "time": sample.time.astimezone(UTC),
            "split": split_names[i],
        }
        usable_labels = 0
        for feature in FEATURES:
            match = label_table[
                (label_table.sample_index == i) & (label_table.feature_type == feature)
            ]
            has = len(match) == 1 and not bool(match.iloc[0]["unusable"])
            row[f"has_{feature}"] = has
            row[f"flags_{feature}"] = match.iloc[0]["flags"] if len(match) == 1 else ""
            usable_labels += has
        if usable_labels == 0:
            row["split"] = "excluded"
        for c, wavelength in enumerate(config.wavelengths):
            key = (i, wavelength)
            present = key in frame_lookup.index
            info = frame_lookup.loc[key] if present else None
            row[f"available_{wavelength}"] = bool(present and not info["excluded"])
            row[f"frame_{wavelength}"] = sample.frames[c].frame
            row[f"level_{wavelength}"] = float(info["lvl_num"]) if present else float("nan")
            row[f"median_byte_{wavelength}"] = (
                float(info["disk_median"]) if present else float("nan")
            )
            row.update(sample_scaling_columns(info if present else None, wavelength))
            row[f"degradation_{wavelength}"] = (
                float(info["degradation"]) if present else float("nan")
            )
        sample_rows.append(row)
    sample_table = pd.DataFrame(sample_rows)

    # Write.
    sample_table.to_parquet(tmp_dir / "samples.parquet", index=False)
    frames.to_parquet(tmp_dir / "frames.parquet", index=False)
    np.save(tmp_dir / "frames_hist.npy", histograms)
    label_table.to_parquet(tmp_dir / "label_qc.parquet", index=False)
    polygon_table.to_parquet(tmp_dir / "polygon_qc.parquet", index=False)
    atomic_write(tmp_dir / "labels.json", json.dumps(labels_out).encode("utf-8"))

    metadata = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": git_revision(repo_root),
        "config": json.loads(config.model_dump_json()),
        "wavelengths": config.wavelengths,
        "cache_size": size,
        "canonical_radius_fraction": CANONICAL_RADIUS_FRACTION,
        "hv_scaling": {w: vars(s) for w, s in HV_SCALING.items()},
        "normalization": {str(w): n.model_dump() for w, n in norms.items()},
        "harmonization": {str(w): m for w, m in maps.items()},
        "degradation_table": paths.degradation_table.name,
        "limit": limit,
    }
    atomic_write(tmp_dir / "preprocess_config.json", json.dumps(metadata, indent=2).encode())
    report = summarize(sample_table, frames, label_table, polygon_table, config)
    report["label_offset"] = label_offset
    report["normalization"] = metadata["normalization"]
    report["harmonized_channels"] = [w for w, m in maps.items() if m is not None]
    atomic_write(tmp_dir / "report.json", json.dumps(report, indent=2).encode("utf-8"))

    if limit is None:  # a trial run never replaces the real splits file
        paths.splits_dir.mkdir(parents=True, exist_ok=True)
        splits = {
            name: sample_table.loc[sample_table.split == name, "sample_id"].tolist()
            for name in ("train", "validation", "test")
        }
        atomic_write(
            paths.splits_dir / f"{config.name}.json", json.dumps(splits, indent=2).encode()
        )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    return out_dir


def _offset_report(
    surfaces: dict[str, list[np.ndarray]],
    years: dict[str, list[int]],
    frames: pd.DataFrame,
    size: int,
) -> dict:
    """Label offset estimates in canonical pixels and in 4096-frame pixels."""
    to_frame_px = float(frames["r_sun"].median()) / (CANONICAL_RADIUS_FRACTION * size)

    def describe(stack: list[np.ndarray]) -> dict | None:
        if len(stack) < 10:
            return None
        estimate = estimate_offset(np.stack(stack))
        estimate["dx_frame_px"] = estimate["dx"] * to_frame_px
        estimate["dy_frame_px"] = estimate["dy"] * to_frame_px
        estimate["dx_ci_frame_px"] = [v * to_frame_px for v in estimate["dx_ci"]]
        estimate["dy_ci_frame_px"] = [v * to_frame_px for v in estimate["dy_ci"]]
        estimate["mean_surface"] = np.nanmean(np.stack(stack), axis=0).round(6).tolist()
        return estimate

    report = {"canonical_to_frame_px": to_frame_px, "by_feature": {}, "by_feature_year": {}}
    for feature, stack in surfaces.items():
        report["by_feature"][feature] = describe(stack)
        for year in sorted(set(years[feature])):
            subset = [s for s, y in zip(stack, years[feature], strict=True) if y == year]
            entry = describe(subset)
            if entry is not None:
                entry.pop("mean_surface")
            report["by_feature_year"][f"{feature}_{year}"] = entry
    report["all"] = describe([s for stack in surfaces.values() for s in stack])
    return report


def summarize(
    samples: pd.DataFrame,
    frames: pd.DataFrame,
    labels: pd.DataFrame,
    polygons: pd.DataFrame,
    config: PreprocessConfig,
) -> dict:
    """Machine-readable report of what went into the cache."""
    rejected = []
    for path in sorted(config.paths.rejected_reports.glob("*_invalid.json")):
        rejected += json.loads(path.read_text(encoding="utf-8"))

    flag_counts = Counter(f for flags in frames["flags"] for f in flags.split(";") if f)
    split_counts = {}
    for split in ("train", "validation", "test", "buffer", "excluded"):
        rows = samples[samples.split == split]
        split_counts[split] = {
            "samples": int(len(rows)),
            **{feature: int(rows[f"has_{feature}"].sum()) for feature in FEATURES},
            "by_year": {int(y): int(n) for y, n in rows["time"].dt.year.value_counts().items()},
            "missing_any_channel": int(
                (~rows[[f"available_{w}" for w in config.wavelengths]].all(axis=1)).sum()
            ),
        }

    label_summary = {}
    for feature in FEATURES:
        rows = labels[labels.feature_type == feature]
        values = rows["contrast_ratio"].dropna()
        poly = polygons[polygons.feature_type == feature] if len(polygons) else polygons
        label_summary[feature] = {
            "labels": int(len(rows)),
            "contrast_median": float(values.median()) if len(values) else None,
            "flag_counts": dict(
                Counter(f for flags in rows["flags"] for f in flags.split(";") if f)
            ),
            "polygons": int(len(poly)),
            "polygon_contrast_p01_p50_p99": (
                [float(v) for v in np.nanpercentile(
                    poly["contrast_ratio"].astype(float), [1, 50, 99])]
                if len(poly) else None
            ),
            "polygons_self_intersecting": int(poly["self_intersecting"].sum()) if len(poly) else 0,
        }

    inversion = (
        frames.groupby(["wavelength", "lvl_num"])["inversion_ratio"].median().round(4)
    )
    return {
        "samples": int(len(samples)),
        "frames": int(len(frames)),
        "years": sorted(int(y) for y in samples["time"].dt.year.unique()),
        "splits": split_counts,
        "frame_flags": dict(flag_counts.most_common()),
        "frame_flag_meanings": {flag: qc.describe_flag(flag) for flag in flag_counts},
        "frames_excluded": int((frames["excluded"] != "").sum()),
        "frames_excluded_reasons": dict(
            Counter(f for flags in frames["excluded"] for f in flags.split(";") if f)
        ),
        "frames_by_level": {
            str(k): int(v) for k, v in frames["lvl_num"].value_counts(dropna=False).items()
        },
        "inversion_ratio_median": {f"{w}_L{lvl}": float(v) for (w, lvl), v in inversion.items()},
        "labels": label_summary,
        "ingest_rejected_annotations_not_used": [
            {"file": r["original_file"], "reason": r["message"].split(": ", 1)[-1]}
            for r in rejected
        ],
    }


def refit_normalization(cache_dir: str | Path, config: PreprocessConfig) -> dict:
    """Recompute level-harmonisation maps and normalisation constants in place.

    Uses only the stored frames table and on-disk histograms, so normalisation
    settings (config.intensity) can be tuned without re-registering any frame.
    Updates preprocess_config.json and report.json; returns the new constants.
    """
    cache_dir = Path(cache_dir)
    frames = pd.read_parquet(cache_dir / "frames.parquet")
    histograms = np.load(cache_dir / "frames_hist.npy")
    maps = _harmonization_maps(frames, histograms, config)
    norms = _channel_norms(frames, histograms, maps, config)

    meta_path = cache_dir / "preprocess_config.json"
    metadata = json.loads(meta_path.read_text())
    metadata["normalization"] = {str(w): n.model_dump() for w, n in norms.items()}
    metadata["harmonization"] = {str(w): m for w, m in maps.items()}
    metadata["config"]["intensity"] = json.loads(config.intensity.model_dump_json())
    metadata["normalization_refit_at"] = datetime.now(UTC).isoformat()
    atomic_write(meta_path, json.dumps(metadata, indent=2).encode())

    report_path = cache_dir / "report.json"
    report = json.loads(report_path.read_text())
    report["normalization"] = metadata["normalization"]
    report["harmonized_channels"] = [w for w, m in maps.items() if m is not None]
    atomic_write(report_path, json.dumps(report, indent=2).encode("utf-8"))
    return {"normalization": metadata["normalization"],
            "harmonized_channels": report["harmonized_channels"]}


def apply_review(cache_dir: str | Path, config: PreprocessConfig) -> dict:
    """Re-apply exclusion rules and review decisions to an existing cache.

    Recomputes each frame's exclusion from its stored flags, the config
    (``qc.exclude_flags``, ``qc.exclude_quality_bits``, ``qc.exclude_frames``)
    and the review file, then updates channel availability, label usability,
    splits and the normalisation constants. No frame is re-registered. Returns
    a summary of what changed.
    """
    cache_dir = Path(cache_dir)
    frames = pd.read_parquet(cache_dir / "frames.parquet")
    samples = pd.read_parquet(cache_dir / "samples.parquet")
    labels = pd.read_parquet(cache_dir / "label_qc.parquet")
    polygons = pd.read_parquet(cache_dir / "polygon_qc.parquet")
    metadata = json.loads((cache_dir / "preprocess_config.json").read_text())
    wavelengths = metadata["wavelengths"]
    rejected = rejected_frames(load_reviews(config.qc.review_file))

    before = set(frames.loc[frames["excluded"] != "", "frame"])
    frames["flags"] = [
        _requalify(flags, quality, config)
        for flags, quality in zip(frames["flags"], frames["quality"], strict=True)
    ]
    frames["excluded"] = [
        exclusion_reasons(flags, frame, config, rejected)
        for flags, frame in zip(frames["flags"], frames["frame"], strict=True)
    ]
    after = set(frames.loc[frames["excluded"] != "", "frame"])
    excluded_frames = set(after)

    labels["unusable"] = labels["annotated_frame"].isin(excluded_frames)
    base_split = frames.groupby("sample_index")["split"].first()
    for i in samples.index:
        sample_index = int(samples.at[i, "sample_index"])
        usable = 0
        for feature in FEATURES:
            match = labels[
                (labels["sample_index"] == sample_index) & (labels["feature_type"] == feature)
            ]
            has = len(match) == 1 and not bool(match.iloc[0]["unusable"])
            samples.at[i, f"has_{feature}"] = has
            usable += has
        samples.at[i, "split"] = base_split[sample_index] if usable else "excluded"
        for wavelength in wavelengths:
            frame = samples.at[i, f"frame_{wavelength}"]
            samples.at[i, f"available_{wavelength}"] = bool(
                frame is not None and frame not in excluded_frames
                and np.isfinite(samples.at[i, f"median_byte_{wavelength}"])
            )

    frames.to_parquet(cache_dir / "frames.parquet", index=False)
    samples.to_parquet(cache_dir / "samples.parquet", index=False)
    labels.to_parquet(cache_dir / "label_qc.parquet", index=False)
    if metadata.get("limit") is None:
        config.paths.splits_dir.mkdir(parents=True, exist_ok=True)
        splits = {
            name: samples.loc[samples.split == name, "sample_id"].tolist()
            for name in ("train", "validation", "test")
        }
        atomic_write(
            config.paths.splits_dir / f"{config.name}.json", json.dumps(splits, indent=2).encode()
        )

    report_path = cache_dir / "report.json"
    report = json.loads(report_path.read_text())
    report.update(summarize(samples, frames, labels, polygons, config))
    report["review"] = {
        "file": str(config.qc.review_file) if config.qc.review_file else None,
        "rejected": len(rejected),
        "applied_at": datetime.now(UTC).isoformat(),
    }
    atomic_write(report_path, json.dumps(report, indent=2).encode("utf-8"))
    normalization = refit_normalization(cache_dir, config)
    return {
        "newly_excluded": sorted(after - before),
        "no_longer_excluded": sorted(before - after),
        "frames_excluded": len(after),
        "samples_excluded": int((samples["split"] == "excluded").sum()),
        "harmonized_channels": normalization["harmonized_channels"],
    }
