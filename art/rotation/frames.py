"""Film frames from synoptic files: which files stand for each film time, and how they combine.

A film frame at time t stands for the interval [t - dt/2, t + dt/2):
- `nearest`: the file nearest t;
- `shutter`: the mean (DN/s) of every file in the interval (a 360 deg shutter: real exposure,
  motion blur matching the motion per frame, flare flicker averaged);
- `shutterN`: the mean of N files, the ones nearest N evenly spaced times in the interval.
Gaps (no usable file in the interval): the nearest usable earlier and later files (each within
GAP_MAX), each rotated to t on the disk (off the limb: unrotated), blended linearly in time; on
the disk a neighbour counts only where it saw the point (behind the limb at its time: weight
zero). A ledger `repair`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from derotate import Disk, sample, warp

from solarsight.data import aia_synoptic as syn

GAP_MAX = pd.Timedelta(hours=12)  # per side: a gap up to ~1 day crossfades end to end


def disk_of(frame: syn.SynopticFrame) -> Disk:
    return Disk(frame.data.shape[0], frame.cx, frame.cy, frame.radius)


def sample_times(t: pd.Timestamp, dt: pd.Timedelta, m: int) -> list[pd.Timestamp]:
    """The m evenly spaced times inside [t - dt/2, t + dt/2) that `shutterN` samples."""
    return [t - dt / 2 + (i + 0.5) * dt / m for i in range(m)]


def select(t: pd.Timestamp, files: pd.DataFrame, dt: pd.Timedelta, variant: str) -> pd.DataFrame:
    sel = files[(files["time"] >= t - dt / 2) & (files["time"] < t + dt / 2)]
    if not len(sel) or variant == "shutter":
        return sel
    if variant == "nearest":
        return sel.iloc[[int(np.abs((sel["time"] - t).dt.total_seconds()).argmin())]]
    m = int(variant[len("shutter"):])
    offsets = (sel["time"] - (t - dt / 2)).dt.total_seconds().to_numpy()
    targets = (np.arange(m) + 0.5) * dt.total_seconds() / m
    return sel.iloc[sorted(set(np.abs(np.subtract.outer(offsets, targets)).argmin(axis=0)))]


def compose(t: pd.Timestamp, files: pd.DataFrame, dt: pd.Timedelta, variant: str = "shutter4",
            gap_max: pd.Timedelta = GAP_MAX):
    """(DN/s image, Disk, how, n frames) for film time t; how is observed, filled or missing.
    ``files``: columns path, time (UTC), sorted by time."""
    frames = [f for f in (syn.read(p) for p in select(t, files, dt, variant)["path"])
              if f is not None]
    if frames:
        return (np.mean([f.data for f in frames], axis=0), disk_of(frames[0]), "observed",
                len(frames))
    before = files[(files["time"] < t) & (files["time"] >= t - gap_max)][::-1]
    after = files[(files["time"] > t) & (files["time"] <= t + gap_max)]
    near = [next((f for f in (syn.read(p) for p in side["path"]) if f is not None), None)
            for side in (before, after)]
    near = [f for f in near if f is not None]
    if not near:
        return None, None, "missing", 0
    out, disk = fill(t, [(f.data, disk_of(f), f.time) for f in near])
    return out.astype(np.float32), disk, "filled", len(near)


def fill(t: pd.Timestamp, sources: list[tuple[np.ndarray, Disk, pd.Timestamp]],
         dtype=np.float64) -> tuple[np.ndarray, Disk]:
    """A gap frame at t from one or two neighbours (image, Disk, time; the earlier first), on
    the first one's grid: each rotated to t, blended linearly in time; on the disk a neighbour
    counts only where it saw the point; off the limb (or where none saw it) the unrotated
    images, blended. ``dtype``: of the accumulation."""
    disk = sources[0][1]
    grid = disk.coords()
    on = np.hypot(*grid) < 1
    if len(sources) == 2:  # linear in time between the two neighbours
        span = (sources[1][2] - sources[0][2]).total_seconds()
        weights = [(sources[1][2] - t).total_seconds() / span,
                   (t - sources[0][2]).total_seconds() / span]
    else:
        weights = [1.0]
    size = disk.size
    num, den, plain = (np.zeros((size, size), dtype) for _ in range(3))
    for (data, d, ft), wt in zip(sources, weights):
        rot = sample(data, warp(disk, t, d, ft, grid), fill=np.nan)
        seen = on & np.isfinite(rot)
        num += np.where(seen, wt * rot, 0)
        den += wt * seen
        plain += wt * data
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), plain / sum(weights)), disk
