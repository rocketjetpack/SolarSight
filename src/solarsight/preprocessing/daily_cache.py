"""A preprocessing cache for the daily sweep (unlabelled dates), in the training format.

The daily cache has the same layout as a cache from ``cache.build_cache`` (images.npy,
samples.parquet, frames.parquet, preprocess_config.json, ...), so ``CacheReader``,
``ScssNetDataset``, ``analysis.diagnostics.predict`` and ``solarsight.art.sources`` read it
unchanged. Differences from a training cache:

- one sample per requested date (sample_id ``daily_YYYY_MM_DD``), split ``"daily"``, no
  labels (``has_<feature>`` is False);
- frames are registered and quality-checked exactly as in training (same worker, same
  QC rules and exclusions), but the normalisation constants and level-1.0 harmonisation
  maps are copied from the training cache, never refitted: the model must see new dates
  through the same lookup tables it was trained with.

``rescale_daily_cache`` brings a daily cache built before per-frame byte scalings (the
first Helioviewer files, June 2010 - January 2011, are scaled differently; see
``intensity``) up to date without re-registering any frame; also a filament cache
(``filament_cache``), whose frames are registered by the same code.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.config import PreprocessConfig
from solarsight.data.daily_frames import load_daily_manifest
from solarsight.data.frame_store import FrameStore
from solarsight.io import atomic_write, git_revision
from solarsight.preprocessing import qc
from solarsight.preprocessing.cache import (
    _frame_qc,
    _run_workers,
    sample_scaling_columns,
    scaling_columns,
)
from solarsight.preprocessing.decode import decode_jp2, read_embedded_fits_keywords
from solarsight.preprocessing.frame import inversion_ratio
from solarsight.preprocessing.intensity import UnknownScaling, frame_scaling
from solarsight.preprocessing.samples import FEATURES

SPLIT = "daily"


def daily_samples(manifest_path: str | Path, wavelengths: list[int]) -> list[dict]:
    """One entry per requested date with at least one stored frame, in time order:
    {"requested": datetime, "frames": {wavelength: relative path}}."""
    by_date: dict[datetime, dict[int, str]] = defaultdict(dict)
    for (_, wavelength), rec in load_daily_manifest(manifest_path).items():
        if rec.status == "stored" and wavelength in wavelengths:
            by_date[rec.requested_date][wavelength] = rec.frame
    return [{"requested": d, "frames": by_date[d]} for d in sorted(by_date)]


def register_sample_frames(
    frames_per_sample: list[dict[int, str]],
    wavelengths: list[int],
    images_path: Path,
    config: PreprocessConfig,
    *,
    split: str | list[str],
    workers: int = 16,
    progress: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Register every sample's frames into ``images_path`` (an (N, C, S, S) uint8 .npy,
    created here) with the training worker and QC rules. Returns the frames table (one row
    per frame, with QC flags and exclusions) and the on-disk byte histograms."""
    size = config.cache_size
    np.lib.format.open_memmap(images_path, mode="w+", dtype=np.uint8,
                              shape=(len(frames_per_sample), len(wavelengths), size, size))
    tasks = [(i, c, w, f[w]) for i, f in enumerate(frames_per_sample)
             for c, w in enumerate(wavelengths) if w in f]
    store_root = config.paths.frame_store
    results = _run_workers(tasks, (str(images_path), str(store_root), size), workers, progress)
    order = sorted(range(len(results)), key=lambda k: (results[k][0]["sample_index"],
                                                      results[k][0]["channel_index"]))
    frames = pd.DataFrame([results[k][0] for k in order])
    histograms = np.stack([results[k][1] for k in order]).astype(np.int32)
    frames["date_obs"] = pd.to_datetime(frames["date_obs"], utc=True)
    frames["split"] = (split if isinstance(split, str)
                       else [split[i] for i in frames["sample_index"]])
    frames["flags"], frames["excluded"] = _frame_qc(frames, FrameStore(store_root), config)
    return frames.drop(columns="flags_static"), histograms


def frame_columns(frames: pd.DataFrame, frames_per_sample: list[dict[int, str]],
                  wavelengths: list[int]) -> list[dict]:
    """Per sample, its per-wavelength samples.parquet columns from the frames table:
    available_<w> (registered and not excluded), frame_<w>, level_<w>, median_byte_<w>
    (NaN when the channel has no frame) and the frame's byte scaling (scale_kind_<w>,
    scale_low_<w>, scale_high_<w>; empty kind: standard). One pass over the table, then
    dict lookups."""
    columns = ["sample_index", "wavelength", "excluded", "lvl_num", "disk_median",
               "scale_kind", "scale_low", "scale_high"]
    info = {(int(r.sample_index), int(r.wavelength)): r for r in
            frames[columns].itertuples(index=False)}
    out = []
    for i, stored in enumerate(frames_per_sample):
        row = {}
        for w in wavelengths:
            r = info.get((i, w))
            row[f"available_{w}"] = bool(r is not None and not r.excluded)
            row[f"frame_{w}"] = stored.get(w)
            row[f"level_{w}"] = float(r.lvl_num) if r is not None else float("nan")
            row[f"median_byte_{w}"] = float(r.disk_median) if r is not None else float("nan")
            row.update(sample_scaling_columns(None if r is None else r._asdict(), w))
        out.append(row)
    return out


def check_train_cache(train_cache_dir: str | Path, config: PreprocessConfig) -> dict:
    """The training cache's preprocess_config.json; its wavelengths and cache size must match
    ``config`` (a cache built from it reuses its normalisation)."""
    train_meta = json.loads((Path(train_cache_dir) / "preprocess_config.json").read_text())
    if (list(train_meta["wavelengths"]) != list(config.wavelengths)
            or int(train_meta["cache_size"]) != config.cache_size):
        raise ValueError("preprocess config wavelengths / cache_size differ from the "
                         "training cache")
    return train_meta


def partial_dir(out_dir: Path) -> Path:
    """An empty ``.<name>.partial`` sibling of ``out_dir`` to build into."""
    tmp = out_dir.with_name(f".{out_dir.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    return tmp


def publish(tmp: Path, out_dir: Path) -> None:
    """Replace ``out_dir`` with the finished build in ``tmp``."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def build_daily_cache(
    manifest_path: str | Path,
    train_cache_dir: str | Path,
    out_dir: str | Path,
    config: PreprocessConfig,
    *,
    workers: int = 16,
    limit: int | None = None,
    progress: bool = False,
    overwrite: bool = False,
) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} exists; pass overwrite=True to rebuild it")
    train_meta = check_train_cache(train_cache_dir, config)
    wavelengths = list(train_meta["wavelengths"])

    samples = daily_samples(manifest_path, wavelengths)
    if limit is not None:
        samples = samples[:limit]
    if not samples:
        raise ValueError("no stored daily frames in the manifest")

    tmp = partial_dir(out_dir)
    frames, histograms = register_sample_frames(
        [s["frames"] for s in samples], wavelengths, tmp / "images.npy", config,
        split=SPLIT, workers=workers, progress=progress)
    sample_table = daily_sample_table(samples, frames, wavelengths)

    sample_table.to_parquet(tmp / "samples.parquet", index=False)
    frames.to_parquet(tmp / "frames.parquet", index=False)
    np.save(tmp / "frames_hist.npy", histograms)
    atomic_write(tmp / "labels.json", b"{}")
    meta = dict(train_meta)
    meta.update({
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": git_revision(),
        "kind": "daily",
        "daily_manifest": str(manifest_path),
        "normalization_from": str(train_cache_dir),
        "train_cache_created_at": train_meta.get("created_at"),
        "limit": limit,
    })
    atomic_write(tmp / "preprocess_config.json", json.dumps(meta, indent=2).encode())
    _write_report(tmp, sample_table, frames, wavelengths)
    publish(tmp, out_dir)
    return out_dir


def _write_report(tmp: Path, sample_table: pd.DataFrame, frames: pd.DataFrame,
                  wavelengths: list[int]) -> None:
    excluded = frames[frames.excluded != ""]
    report = {
        "samples": len(sample_table),
        "frames": len(frames),
        "first": str(sample_table.time.min()), "last": str(sample_table.time.max()),
        "frames_excluded": int(len(excluded)),
        "excluded_reasons": excluded.excluded.str.split(";").explode().value_counts().to_dict(),
        "all_channels_available": int(sample_table[[f"available_{w}" for w in wavelengths]]
                                      .all(axis=1).sum()),
        "frames_by_scaling": {k or "standard": int(v)
                              for k, v in frames["scale_kind"].value_counts().items()},
    }
    atomic_write(tmp / "report.json", json.dumps(report, indent=2, default=str).encode())


def _rescale_frame(task: tuple[str, str, int]) -> dict:
    """A frame's byte scaling, header flags and (when its scaling isn't standard) inversion
    ratio, from its stored file: the values the registration worker (cache._process_frame)
    records."""
    store_root, frame, wavelength = task
    data = (Path(store_root) / frame).read_bytes()
    keywords = read_embedded_fits_keywords(data)
    flags = qc.keyword_flags(keywords)
    try:
        scaling = frame_scaling(wavelength, keywords)
    except UnknownScaling:
        scaling = None
        flags = flags + ["unknown_byte_scaling"]
    row = {**scaling_columns(scaling), "flags_static": ";".join(flags)}
    if scaling is not None:
        row["inversion_ratio"] = inversion_ratio(decode_jp2(data, 0), wavelength, keywords,
                                                 scaling)
    return row


def rescale_daily_cache(
    source_dir: str | Path,
    out_dir: str | Path,
    config: PreprocessConfig,
    *,
    workers: int = 8,
    overwrite: bool = False,
) -> Path:
    """A copy of the daily or filament cache ``source_dir`` with each frame's byte scaling
    read from its file (``intensity.frame_scaling``) and the frame QC redone, without
    re-registering any frame.

    images.npy and frames_hist.npy are hard links (the bytes don't change). The frames and
    samples tables are what ``build_daily_cache`` writes with this code: scale_* columns,
    the inversion check recomputed for frames whose scaling isn't standard (others keep
    theirs: the same function with the same scaling), and every frame's flags and
    exclusions redone by the build's QC function, so ``unknown_byte_scaling`` frames become
    unavailable. Model predictions stored in the source (predictions_*) are not copied:
    they were made from the old inputs.

    A filament cache keeps its samples, splits, labels and annotator votes (label_votes.json);
    its report keeps the label statistics, with the frame counts redone. A labelled sample
    left with no channel would have to be excluded, which only a rebuild does: that raises."""
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} exists; pass overwrite=True to rebuild it")
    meta = json.loads((source_dir / "preprocess_config.json").read_text())
    kind = meta.get("kind")
    if kind not in ("daily", "filament"):
        raise ValueError(f"{source_dir} is not a daily or filament cache")
    wavelengths = list(meta["wavelengths"])
    frames = pd.read_parquet(source_dir / "frames.parquet")
    samples = pd.read_parquet(source_dir / "samples.parquet")

    store_root = str(config.paths.frame_store)
    tasks = [(store_root, f, int(w)) for f, w in zip(frames.frame, frames.wavelength,
                                                      strict=True)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_rescale_frame, tasks, chunksize=16))
    else:
        rows = [_rescale_frame(t) for t in tasks]
    update = pd.DataFrame(rows, index=frames.index)
    frames = frames.drop(columns=["scale_kind", "scale_low", "scale_high"], errors="ignore")
    position = frames.columns.get_loc("inversion_ratio") + 1
    for k, column in enumerate(("scale_kind", "scale_low", "scale_high")):
        frames.insert(position + k, column, update[column])
    if "inversion_ratio" in update:
        recomputed = update["inversion_ratio"].notna()
        frames.loc[recomputed, "inversion_ratio"] = update.loc[recomputed, "inversion_ratio"]
    frames["flags_static"] = update["flags_static"]
    frames["flags"], frames["excluded"] = _frame_qc(frames, FrameStore(store_root), config)
    frames = frames.drop(columns="flags_static")

    frames_per_sample = [
        {w: row[f"frame_{w}"] for w in wavelengths if isinstance(row[f"frame_{w}"], str)}
        for _, row in samples.iterrows()
    ]
    channels = pd.DataFrame(frame_columns(frames, frames_per_sample, wavelengths),
                            index=samples.index)
    samples = samples.drop(columns=[c for c in channels.columns if c in samples.columns])
    samples = pd.concat([samples, channels], axis=1)
    if kind == "filament":
        available = samples[[f"available_{w}" for w in wavelengths]].any(axis=1)
        lost = samples.split.ne("excluded") & ~available
        if lost.any():
            raise ValueError(f"{int(lost.sum())} labelled samples have no channel left (e.g. "
                             f"{samples.sample_id[lost].iloc[0]}); rebuild the cache instead")

    tmp = partial_dir(out_dir)
    for name in ("images.npy", "frames_hist.npy"):
        os.link(source_dir / name, tmp / name)  # same filesystem; no copy
    for name in ("labels.json", "label_votes.json"):
        if (source_dir / name).exists():
            shutil.copy2(source_dir / name, tmp / name)
    samples.to_parquet(tmp / "samples.parquet", index=False)
    frames.to_parquet(tmp / "frames.parquet", index=False)
    meta.update({
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": git_revision(),
        "rescaled_from": str(source_dir),
        "rescaled_from_created_at": meta.get("created_at"),
        "byte_scaling": "per frame from each file's header (intensity.frame_scaling)",
    })
    atomic_write(tmp / "preprocess_config.json", json.dumps(meta, indent=2).encode())
    if kind == "daily":
        _write_report(tmp, samples, frames, wavelengths)
    else:
        report = json.loads((source_dir / "report.json").read_text())
        excluded = frames[frames.excluded != ""]
        usable = samples[samples.split.ne("excluded")]
        report.update({
            "frames": len(frames), "frames_excluded": int(len(excluded)),
            "frame_exclusion_reasons": excluded.excluded.str.split(";").explode()
            .value_counts().to_dict(),
            "all_channels_available": int(usable[[f"available_{w}" for w in wavelengths]]
                                          .all(axis=1).sum()),
            "frames_by_scaling": {k or "standard": int(v)
                                  for k, v in frames["scale_kind"].value_counts().items()},
            "rescaled_from": str(source_dir),
        })
        atomic_write(tmp / "report.json", json.dumps(report, indent=2, default=str).encode())
    publish(tmp, out_dir)
    return out_dir


def daily_sample_table(samples: list[dict], frames: pd.DataFrame,
                       wavelengths: list[int]) -> pd.DataFrame:
    """samples.parquet of a daily cache: one row per requested date; ``time`` is the median
    DATE-OBS of its registered frames (the requested date if it has none)."""
    observed = frames.groupby("sample_index")["date_obs"].median()
    channels = frame_columns(frames, [s["frames"] for s in samples], wavelengths)
    rows = []
    for i, s in enumerate(samples):
        row = {
            "sample_index": i,
            "sample_id": f"daily_{s['requested']:%Y_%m_%d}",
            "time": observed[i] if i in observed.index else pd.Timestamp(s["requested"]),
            "requested_date": pd.Timestamp(s["requested"]),
            "split": SPLIT,
        }
        for feature in FEATURES:
            row[f"has_{feature}"] = False
            row[f"flags_{feature}"] = ""
        row.update(channels[i])
        rows.append(row)
    return pd.DataFrame(rows)
