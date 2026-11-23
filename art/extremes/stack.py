"""Extremes: per-pixel minimum or maximum over a window of frames, corrected.

Shared by every variation in this folder (Darkest Pass and When, and what grows from them).
The rule, fixed after the 2026-11-23 audit (journal.md):
- unit ``intensity``: log10 DN/s divided by the aiapy degradation factor of the frame's date,
  so a pixel's darkest or brightest moment is its own, not set by the disk's median that day,
  and clip bounds are one physical brightness across the window;
- clipped bytes (0 for a minimum, 255 for a maximum) are bounds: the extreme is marked
  censored and its date unknown (``solarsight.art.extremes.ExtremeStack``);
- each frame is area-averaged to the output size before the extreme, so JPEG2000 noise at
  native scale is not what gets selected; a pixel counts as clipped if most of its area was.

Stacks are cached as outputs/art/extremes/stacks/<name>.npz.

    .venv/bin/python art/extremes/stack.py <name> [<name> ...]   # names from CONFIGS
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solarsight.art.extremes import ExtremeStack
from solarsight.art.sources import SolarArchive

OUT = Path("outputs/art/extremes/stacks")
HALF = 27.2753 / 2  # days, east limb to west limb
DP_START = "2015-08-21 23:59:53.84"  # Darkest Pass's window
EARLY_SCALING_END = "2011-02-01"  # Helioviewer's early-2010 JP2s use another byte scaling
DAILY = "data/processed/daily_v1"


@dataclass(frozen=True)
class Config:
    wavelength: int
    kind: str  # "min" or "max"
    start: str
    days: float
    size: int = 1024
    source: str = "cache"  # "cache" (1024, fast) or "native" (4096 JP2, area-averaged)
    cache: str = "data/processed/scss_net_v2"
    unit: str = "intensity"


CONFIGS: dict[str, Config] = {
    # Darkest Pass family: the original window, other channels, longer windows
    "dp-193": Config(193, "min", DP_START, HALF),
    "dp-193-rel": Config(193, "min", DP_START, HALF, unit="relative_log"),
    "dp-211": Config(211, "min", DP_START, HALF),
    "dp-171": Config(171, "min", DP_START, HALF),
    "dp-304": Config(304, "min", DP_START, HALF),
    "dp-335": Config(335, "min", DP_START, HALF),
    "dp-193-rot": Config(193, "min", DP_START, 2 * HALF),
    "dp-193-2012": Config(193, "min", "2012-07-13 23:59:55.84", HALF),
    "dp-193-2013": Config(193, "min", "2013-10-21 00:00:06.84", HALF),
    "dp-193-2015may": Config(193, "min", "2015-05-24 23:59:59.34", HALF),
    # Brightest Pass: When's maximum over Darkest Pass's window
    "bp-171": Config(171, "max", DP_START, HALF),
    "bp-94": Config(94, "max", DP_START, HALF),
    "bp-335": Config(335, "max", DP_START, HALF),
    "bp-211": Config(211, "max", DP_START, HALF),
    "bp-171-rot": Config(171, "max", DP_START, 2 * HALF),
    # When family: four years
    "when-335": Config(335, "max", "2012-01-01", 4 * 366),
    "when-335-rel": Config(335, "max", "2012-01-01", 4 * 366, unit="relative_log"),
    "when-94": Config(94, "max", "2012-01-01", 4 * 366),
    "when-171": Config(171, "max", "2012-01-01", 4 * 366),
    "when-211": Config(211, "max", "2012-01-01", 4 * 366),
    "when-193": Config(193, "max", "2012-01-01", 4 * 366),
    # native JP2 (4096 px), each frame area-averaged to the output size first
    "dp-193-n4096": Config(193, "min", DP_START, HALF, size=4096, source="native"),
    "dp-193-n2560": Config(193, "min", DP_START, HALF, size=2560, source="native"),
    "dp-193-2015may-n2560": Config(193, "min", "2015-05-24 23:59:59.34", HALF, size=2560,
                                   source="native"),
    "dp-171-n2560": Config(171, "min", DP_START, HALF, size=2560, source="native"),
    "bp-335-n2560": Config(335, "max", DP_START, HALF, size=2560, source="native"),
    "bp-211-n2560": Config(211, "max", DP_START, HALF, size=2560, source="native"),
    "bp-94-n2560": Config(94, "max", DP_START, HALF, size=2560, source="native"),
    "when-335-n2560": Config(335, "max", "2012-01-01", 4 * 366, size=2560, source="native"),
    "when-211-n2560": Config(211, "max", "2012-01-01", 4 * 366, size=2560, source="native"),
    "when-335-n4096": Config(335, "max", "2012-01-01", 4 * 366, size=4096, source="native"),
    "when-211-n4096": Config(211, "max", "2012-01-01", 4 * 366, size=4096, source="native"),
    "when-211-2012": Config(211, "max", "2012-01-01", 366),
    "when-211-2014": Config(211, "max", "2014-01-01", 365),
    "when-335-2014": Config(335, "max", "2014-01-01", 365),
    "when-211-q": Config(211, "max", "2014-01-01", 91),
    # When over the whole daily sweep (Feb 2011 - Nov 2026)
    "when-335-mission": Config(335, "max", EARLY_SCALING_END, 6000, cache=DAILY),
    "when-94-mission": Config(94, "max", EARLY_SCALING_END, 6000, cache=DAILY),
    "when-171-mission": Config(171, "max", EARLY_SCALING_END, 6000, cache=DAILY),
}


def frame_ids(archive: SolarArchive, cfg: Config) -> list[str]:
    s = archive.samples
    t = pd.to_datetime(s["time"], utc=True)
    start = pd.Timestamp(cfg.start, tz="UTC")
    ok = (t >= start) & (t < start + pd.Timedelta(days=cfg.days))
    ok &= t >= pd.Timestamp(EARLY_SCALING_END, tz="UTC")
    ok &= s[f"available_{cfg.wavelength}"].astype(bool)
    return s.loc[ok].sort_values("time")["sample_id"].tolist()


def _partial(args) -> ExtremeStack:
    cfg, chunk = args
    archive = SolarArchive(cfg.cache)
    stack = ExtremeStack((cfg.size, cfg.size), cfg.kind)
    for index, sid in chunk:
        if cfg.source == "native":
            f = archive.frame(sid, cfg.wavelength, size=4096, unit=cfg.unit, source="native")
        else:
            f = archive.frame(sid, cfg.wavelength, size=min(cfg.size, archive.cache_size),
                              unit=cfg.unit, source="cache")
        clipped = f.censored_low if cfg.kind == "min" else f.censored_high
        data, valid = f.data, f.valid
        if data.shape[0] != cfg.size:
            area = cv2.INTER_AREA if data.shape[0] > cfg.size else cv2.INTER_LINEAR
            data = cv2.resize(data, (cfg.size, cfg.size), interpolation=area)
            clipped = cv2.resize(clipped.astype(np.float32), (cfg.size, cfg.size),
                                 interpolation=area) > 0.5
            valid = cv2.resize(valid.astype(np.float32), (cfg.size, cfg.size),
                               interpolation=area) > 0.999
        stack.update(data, clipped, index, valid)
    return stack


def compute(name: str, workers: int = 16) -> Path:
    cfg = CONFIGS[name]
    archive = SolarArchive(cfg.cache)
    ids = frame_ids(archive, cfg)
    if not ids:
        raise ValueError(f"{name}: no frames")
    times = [str(pd.Timestamp(archive.row(s)["time"])) for s in ids]
    work = list(enumerate(ids))
    chunks = [work[i::workers] for i in range(min(workers, len(work)))]
    with ProcessPoolExecutor(len(chunks)) as pool:
        parts = list(pool.map(_partial, [(cfg, c) for c in chunks]))
    stack = parts[0]
    for p in parts[1:]:
        stack.merge(p)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.npz"
    np.savez_compressed(
        path, value=stack.value, censored=stack.censored, arg=stack.arg,
        clean_value=stack.clean_value, arg_censored_first=stack.arg_censored_first,
        arg_censored_last=stack.arg_censored_last, n=stack.n, n_censored=stack.n_censored,
        ids=np.array(ids, dtype=str), times=np.array(times, dtype=str),
        config=json.dumps(asdict(cfg)))
    print(f"{name}: {len(ids)} frames -> {path}", flush=True)
    return path


def load(name: str) -> dict:
    d = np.load(OUT / f"{name}.npz")
    out = {k: d[k] for k in d.files}
    out["config"] = json.loads(str(out["config"]))
    out["times"] = pd.to_datetime(out["times"], utc=True)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(CONFIGS)
    for n in names:
        compute(n)
