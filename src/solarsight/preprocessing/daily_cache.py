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
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.config import PreprocessConfig
from solarsight.data.daily_frames import load_daily_manifest
from solarsight.data.frame_store import FrameStore
from solarsight.io import atomic_write, git_revision
from solarsight.preprocessing.cache import _frame_qc, _run_workers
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
    train_meta = json.loads((Path(train_cache_dir) / "preprocess_config.json").read_text())
    wavelengths = list(train_meta["wavelengths"])
    size = int(train_meta["cache_size"])
    if wavelengths != list(config.wavelengths) or size != config.cache_size:
        raise ValueError("config wavelengths / cache_size differ from the training cache")

    samples = daily_samples(manifest_path, wavelengths)
    if limit is not None:
        samples = samples[:limit]
    if not samples:
        raise ValueError("no stored daily frames in the manifest")

    tmp = out_dir.with_name(f".{out_dir.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    frames, histograms = register_sample_frames(
        [s["frames"] for s in samples], wavelengths, tmp / "images.npy", config,
        split=SPLIT, workers=workers, progress=progress)

    lookup = frames.set_index(["sample_index", "wavelength"])
    rows = []
    for i, s in enumerate(samples):
        obs = frames.loc[frames.sample_index == i, "date_obs"]
        row = {
            "sample_index": i,
            "sample_id": f"daily_{s['requested']:%Y_%m_%d}",
            "time": obs.median() if len(obs) else pd.Timestamp(s["requested"]),
            "requested_date": pd.Timestamp(s["requested"]),
            "split": SPLIT,
        }
        for feature in FEATURES:
            row[f"has_{feature}"] = False
            row[f"flags_{feature}"] = ""
        for w in wavelengths:
            present = (i, w) in lookup.index
            info = lookup.loc[(i, w)] if present else None
            row[f"available_{w}"] = bool(present and not info["excluded"])
            row[f"frame_{w}"] = s["frames"].get(w)
            row[f"level_{w}"] = float(info["lvl_num"]) if present else float("nan")
            row[f"median_byte_{w}"] = float(info["disk_median"]) if present else float("nan")
        rows.append(row)
    sample_table = pd.DataFrame(rows)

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
    excluded = frames[frames.excluded != ""]
    report = {
        "samples": len(sample_table),
        "frames": len(frames),
        "first": str(sample_table.time.min()), "last": str(sample_table.time.max()),
        "frames_excluded": int(len(excluded)),
        "excluded_reasons": excluded.excluded.str.split(";").explode().value_counts().to_dict(),
        "all_channels_available": int(sample_table[[f"available_{w}" for w in wavelengths]]
                                      .all(axis=1).sum()),
    }
    atomic_write(tmp / "report.json", json.dumps(report, indent=2, default=str).encode())
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return out_dir
