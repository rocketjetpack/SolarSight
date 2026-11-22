"""A training cache of MAGFiLO filament labels on AIA frames, in the training-cache layout.

Same layout as ``cache.build_cache`` (images.npy, samples.parquet, frames.parquet,
labels.json, preprocess_config.json, report.json), so ``CacheReader``, ``ScssNetDataset``,
the trainer and ``analysis.diagnostics`` read it unchanged, with one addition:

- label_votes.json   {sample_id: {"filament": [[polygon, ...] per annotator]}}: MAGFiLO
                     keeps up to three annotators per frame; the dataset turns them into a
                     soft target (fraction of annotators marking a pixel, by default).
                     labels.json holds their union, for readers that want one mask.

One sample per MAGFiLO observation (GONG frame) with AIA frames; sample_id
``YYYY_MM_DD__HH_MM_SS_gong_<site>`` (the GONG time; it starts with the year, as the
evaluation code expects). Polygons are the records' coordinates, already corrected onto AIA
(``aia_alignment``). Frames are registered and quality-checked exactly as in training; the
normalisation constants and level-1.0 harmonisation maps are copied from the training cache,
never refitted, so a filament model sees the same inputs as the CH/AR models.

What the labels are (Ahmadzadeh et al. 2024, Sci. Data 11, 1031): repeat instances of a frame
are independent annotators (double-blind, up to three per frame; each annotation reviewed
twice). Annotators were told to ignore filaments too small or faint to show features, small
close-by groups, and filaments beyond ~70 deg from the central meridian; frames were sampled
from filament-rich intervals (HEK/AAFDCC detections, 2011-2017) and images with clouds or
other anomalies were removed. So an unlabelled pixel means "no filament meeting those
criteria", and nothing beyond 70 deg (``DataConfig.label_max_cmd_deg``).

Label decisions:
- in a frame where some annotators drew filaments, instances with none are left out of the
  votes (the source does not say whether empty means "no filaments" or "nothing drawn";
  next to annotators who drew filaments, "nothing drawn" is far likelier);
- frames where every instance is empty are negatives (an empty target) by default
  (``empty_frames: negative``): they cluster at solar minimum (2017-2020: 58 of ~210
  frames, against 6 of ~650 in 2011-2016), the disks there are visibly quiet, and often all
  three annotators independently drew nothing; under the annotation criteria above an empty
  frame means "no qualifying filaments". Excluding them would hide exactly the cases where a
  model over-predicts. ``empty_frames: exclude`` drops them instead;
- frames flagged ``limb_fit_poor`` are excluded (their geometry is not trusted);
- samples with no AIA channel left after QC are excluded.

Splits are temporal month blocks with buffers (``preprocessing.splits``), configured per
year in the cache config; for 2012-2015 they match the CH/AR cache's blocks.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solarsight.config import FilamentCacheConfig, PreprocessConfig, load_config
from solarsight.data.label_frames import load_label_manifest
from solarsight.io import atomic_write, git_revision
from solarsight.models.filaments import FilamentObservation
from solarsight.preprocessing.daily_cache import register_sample_frames
from solarsight.preprocessing.geometry import radius_grid
from solarsight.preprocessing.labels import rasterize
from solarsight.preprocessing.samples import FEATURES
from solarsight.preprocessing.splits import assign_splits

FEATURE = "filament"
EXCLUDED = "excluded"
BLOCKING_FLAGS = ("limb_fit_poor",)  # label not usable
QUALITY_FLAGS = ("limb_fit_poor", "polygon_beyond_limb", "degenerate_polygon")
AGREEMENT_SIZE = 512  # annotator agreement is measured at the training resolution
AGREEMENT_TOLERANCE_PX = 1


def sample_id(obs: FilamentObservation) -> str:
    return f"{obs.timestamp:%Y_%m_%d__%H_%M_%S}_gong_{obs.site_code}"


def filament_samples(annotations: Path, manifest_path: Path,
                     wavelengths: list[int]) -> list[dict]:
    """Observations with at least one stored AIA frame, in time order:
    {"obs": FilamentObservation, "frames": {wavelength: path}, "offsets": {wavelength: s}}."""
    manifest = load_label_manifest(manifest_path)
    out = []
    for path in sorted(Path(annotations).glob("*.json")):
        obs = FilamentObservation.model_validate_json(path.read_text())
        frames, offsets = {}, {}
        for w in wavelengths:
            rec = manifest.get((obs.dataset, obs.file_name, w))
            if rec is not None and rec.status == "stored":
                frames[w], offsets[w] = rec.frame, rec.time_offset_seconds
        if frames:
            out.append({"obs": obs, "frames": frames, "offsets": offsets})
    out.sort(key=lambda s: s["obs"].timestamp)
    return out


def annotator_polygons(obs: FilamentObservation) -> list[list[list[tuple[float, float]]]]:
    """Polygons of each annotator instance that drew anything."""
    return [[list(f.polygon) for f in i.filaments] for i in obs.instances if not i.empty]


def label_status(obs: FilamentObservation, empty_frames: str = "negative") -> str:
    """'' if the label is usable, else the reason it is not."""
    blocking = [f for f in BLOCKING_FLAGS if f in obs.flags]
    if blocking:
        return blocking[0]
    if not annotator_polygons(obs) and empty_frames == "exclude":
        return "no_annotations"
    return ""


def _agreement(annotators: list, size: int = AGREEMENT_SIZE,
               tolerance: int = AGREEMENT_TOLERANCE_PX) -> list[dict]:
    """Pairwise IoU and tolerant F1 between annotators, on the disk, at ``size``."""
    disk = radius_grid(size) <= 1.0
    kernel = np.ones((2 * tolerance + 1,) * 2, np.uint8)
    masks = [rasterize(a, size).astype(bool) & disk for a in annotators]
    near = [cv2.dilate(m.astype(np.uint8), kernel).astype(bool) for m in masks]
    out = []
    for i, j in combinations(range(len(masks)), 2):
        a, b = masks[i], masks[j]
        union = (a | b).sum()
        if not union:
            continue
        p = (a & near[j]).sum() / max(a.sum(), 1)  # a's pixels near b
        r = (b & near[i]).sum() / max(b.sum(), 1)
        out.append({"iou": float((a & b).sum() / union),
                    "relaxed_f1": float(2 * p * r / (p + r)) if p + r else 0.0})
    return out


def build_filament_cache(
    config: FilamentCacheConfig,
    *,
    workers: int = 16,
    limit: int | None = None,
    progress: bool = False,
    overwrite: bool = False,
) -> Path:
    out_dir = config.output_root / config.name
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} exists; pass overwrite=True to rebuild it")
    pre = load_config(config.preprocess_config, PreprocessConfig)
    train_meta = json.loads((config.train_cache / "preprocess_config.json").read_text())
    wavelengths = list(train_meta["wavelengths"])
    if wavelengths != list(pre.wavelengths) or int(train_meta["cache_size"]) != pre.cache_size:
        raise ValueError("preprocess config wavelengths / cache_size differ from the "
                         "training cache")

    samples = filament_samples(config.annotations, config.label_manifest, wavelengths)
    if limit is not None:
        samples = samples[:limit]
    if not samples:
        raise ValueError("no MAGFiLO observations with stored AIA frames")
    times = [s["obs"].timestamp for s in samples]
    splits = assign_splits(times, config.splits)

    tmp = out_dir.with_name(f".{out_dir.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    frames, histograms = register_sample_frames(
        [s["frames"] for s in samples], wavelengths, tmp / "images.npy", pre,
        split=splits, workers=workers, progress=progress)
    lookup = frames.set_index(["sample_index", "wavelength"])

    rows, labels, votes, agreement = [], {}, {}, []
    for i, s in enumerate(samples):
        obs: FilamentObservation = s["obs"]
        sid = sample_id(obs)
        available = {w: bool((i, w) in lookup.index and not lookup.loc[(i, w)]["excluded"])
                     for w in wavelengths}
        reason = (label_status(obs, config.empty_frames)
                  or ("" if any(available.values()) else "no_frames"))
        split = splits[i] if not reason else EXCLUDED
        annotators = annotator_polygons(obs)
        if not reason:
            labels[sid] = {FEATURE: [p for a in annotators for p in a]}
            votes[sid] = {FEATURE: annotators}
            if len(annotators) > 1:
                agreement += [{**a, "split": split} for a in _agreement(annotators)]
        row = {
            "sample_index": i, "sample_id": sid, "time": obs.timestamp.astimezone(UTC),
            "split": split, "exclusion_reason": reason,
            "label_file": obs.file_name, "site": obs.site,
            "annotators_filament": len(annotators),
            "negative_filament": not reason and not annotators,  # everyone drew nothing
            "empty_instances_filament": sum(inst.empty for inst in obs.instances),
            "max_abs_offset_s": max(abs(v) for v in s["offsets"].values()),
        }
        for feature in FEATURES:
            row[f"has_{feature}"] = False
            row[f"flags_{feature}"] = ""
        row[f"has_{FEATURE}"] = not reason
        row[f"flags_{FEATURE}"] = ";".join(f for f in QUALITY_FLAGS if f in obs.flags)
        for w in wavelengths:
            present = (i, w) in lookup.index
            info = lookup.loc[(i, w)] if present else None
            row[f"available_{w}"] = available[w]
            row[f"frame_{w}"] = s["frames"].get(w)
            row[f"level_{w}"] = float(info["lvl_num"]) if present else float("nan")
            row[f"median_byte_{w}"] = float(info["disk_median"]) if present else float("nan")
        rows.append(row)
    sample_table = pd.DataFrame(rows)

    sample_table.to_parquet(tmp / "samples.parquet", index=False)
    frames.to_parquet(tmp / "frames.parquet", index=False)
    np.save(tmp / "frames_hist.npy", histograms)
    atomic_write(tmp / "labels.json", json.dumps(labels).encode("utf-8"))
    atomic_write(tmp / "label_votes.json", json.dumps(votes).encode("utf-8"))

    alignments = {json.dumps(s["obs"].aia_alignment.model_dump() if s["obs"].aia_alignment
                             else None, sort_keys=True) for s in samples}
    meta = dict(train_meta)
    meta.update({
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": git_revision(),
        "kind": "filament",
        "features": [FEATURE],
        "label_dataset": {"name": "MAGFiLO", "version": samples[0]["obs"].dataset_version,
                          "doi": samples[0]["obs"].dataset_doi,
                          "license": samples[0]["obs"].license},
        "annotations": str(config.annotations),
        "label_manifest": str(config.label_manifest),
        "aia_alignment": [json.loads(a) for a in sorted(alignments)],
        "normalization_from": str(config.train_cache),
        "train_cache_created_at": train_meta.get("created_at"),
        "filament_config": json.loads(config.model_dump_json()),
        "limit": limit,
    })
    atomic_write(tmp / "preprocess_config.json", json.dumps(meta, indent=2).encode())

    usable = sample_table[sample_table[f"has_{FEATURE}"]]
    excluded_frames = frames[frames.excluded != ""]
    agree = pd.DataFrame(agreement)
    report = {
        "samples": len(sample_table),
        "splits": sample_table.split.value_counts().to_dict(),
        "exclusion_reasons": Counter(r for r in sample_table.exclusion_reason if r),
        "by_year": {str(y): g.split.value_counts().to_dict()
                    for y, g in sample_table.groupby(sample_table.time.dt.year)},
        "annotators_per_usable_sample": usable.annotators_filament.value_counts()
        .sort_index().to_dict(),
        "negative_samples": {"total": int(usable.negative_filament.sum()),
                             **usable[usable.negative_filament].split.value_counts().to_dict()},
        "frames": len(frames), "frames_excluded": int(len(excluded_frames)),
        "frame_exclusion_reasons": excluded_frames.excluded.str.split(";").explode()
        .value_counts().to_dict(),
        "all_channels_available": int(usable[[f"available_{w}" for w in wavelengths]]
                                      .all(axis=1).sum()),
        "aia_alignment": meta["aia_alignment"],
        "annotator_agreement": {
            "note": f"pairwise between annotators on the disk at {AGREEMENT_SIZE} px; "
                    f"relaxed F1 with a {AGREEMENT_TOLERANCE_PX} px tolerance: a rough human "
                    "ceiling for the model's scores against the vote target",
            "pairs": int(len(agree)),
            **({"iou_median": float(agree.iou.median()),
                "relaxed_f1_median": float(agree.relaxed_f1.median()),
                "by_split": {k: {"pairs": int(len(g)), "iou_median": float(g.iou.median()),
                                 "relaxed_f1_median": float(g.relaxed_f1.median())}
                             for k, g in agree.groupby("split")}} if len(agree) else {}),
        },
    }
    atomic_write(tmp / "report.json", json.dumps(report, indent=2, default=str).encode())

    if limit is None:
        config.splits_dir.mkdir(parents=True, exist_ok=True)
        lists = {n: sample_table.loc[sample_table.split == n, "sample_id"].tolist()
                 for n in ("train", "validation", "test")}
        atomic_write(config.splits_dir / f"{config.name}.json",
                     json.dumps(lists, indent=2).encode())
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return out_dir


__all__ = ["EXCLUDED", "FEATURE", "annotator_polygons", "build_filament_cache",
           "filament_samples", "label_status", "sample_id"]
