"""The model's daily outlines, carried to any moment by differential rotation.

Source: the stored daily-sweep predictions (scripts/daily_inference.py) — model predictions on
unlabelled dates, not labels:
coronal holes and active regions from runs/unet_7ch_scratch (512 px, threshold 0.40). Each
prediction is masked beyond 1.0 R_sun (the training loss radius; the stored maps are raw
network output there), upsampled to 2048 px (bilinear on the probability), thresholded,
cleaned of specks and pinholes under MIN_AREA, and turned into a signed distance field (px,
negative inside), clipped and lightly smoothed so the contour is sub-pixel smooth.

At a film time t between two predictions A (t_A <= t) and B (t_B > t), each field is rotated
to t and the two are blended with weights (1-u, u), u = (t - t_A)/(t_B - t_A); a point that
was behind the limb at a prediction's time takes its weight to zero (tapered over z < 0.08),
so features entering at the east limb come from B alone and those leaving at the west limb
from A alone. At t = t_A the outline is exactly the model's output (rotated by 0).
Between predictions the outline is derived, not observed: a ledger `addition`.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from derotate import Disk, View, carry, remap, view
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.morphology import remove_small_holes, remove_small_objects

from solarsight.preprocessing.geometry import canonical_center, canonical_radius, radius_grid

FIELD = 2048
FIELD_DISK = Disk(FIELD, canonical_center(FIELD), canonical_center(FIELD), canonical_radius(FIELD))
CLIP = 48.0  # field px
MIN_AREA = 400  # field px (~100 px at 1024: a disc ~11 px across)
SMOOTH = 1.5  # field px
SOURCES = {  # feature: (prediction file, channel)
    "coronal_hole": ("unet_7ch_scratch", 0),
    "active_region": ("unet_7ch_scratch", 1),
}
# feature: (deg, deg) from the central meridian over which its outlines fade out, for a model
# trained with labels only near the central meridian (the filament model, labels within 70 deg,
# faded 60-70, until it was removed on 2026-12-06); none of the current models needs it
CMD_FADE: dict[str, tuple[float, float]] = {}


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def field(prob_u8: np.ndarray, threshold: float) -> np.ndarray:
    size = prob_u8.shape[-1]
    p = prob_u8.astype(np.float32) / 255
    p[radius_grid(size) > 1.0] = 0
    p = cv2.resize(p, (FIELD, FIELD), interpolation=cv2.INTER_LINEAR)
    m = p >= threshold
    m = remove_small_holes(remove_small_objects(m, max_size=MIN_AREA - 1), max_size=MIN_AREA - 1)
    d = distance_transform_edt(~m) - distance_transform_edt(m)
    return gaussian_filter(np.clip(d, -CLIP, CLIP), SMOOTH).astype(np.float16)


@dataclass
class Prediction:
    time: pd.Timestamp
    sample_id: str
    fields: dict[str, np.ndarray]


def load_stores(cache: str | Path = "data/processed/daily_v1") -> dict:
    """The stored daily predictions each feature comes from (SOURCES): {name: (meta, the
    memory-mapped (samples, channels, size, size) uint8 array, {sample_id: row})}."""
    stores = {}
    for name in {s for s, _ in SOURCES.values()}:
        meta = json.loads(Path(f"{cache}/predictions_{name}.json").read_text())
        stores[name] = (meta, np.load(f"{cache}/predictions_{name}.npy", mmap_mode="r"),
                        {sid: i for i, sid in enumerate(meta["sample_ids"])})
    return stores


def _fields(sid: str, stores: dict) -> dict[str, np.ndarray] | None:
    fields = {}
    for feature, (name, channel) in SOURCES.items():
        meta, probs, pos = stores[name]
        if sid not in pos:
            return None
        fields[feature] = field(np.asarray(probs[pos[sid], channel]), meta["thresholds"][feature])
    return fields


def _cache_one(args) -> str:
    sid, cache, field_cache = args
    path = Path(field_cache) / f"{sid}.npy"
    if not path.exists():
        fields = _fields(sid, load_stores(cache))
        if fields is not None:
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, np.stack([fields[f] for f in SOURCES]))
            tmp.rename(path)
    return sid


def load(start: pd.Timestamp, end: pd.Timestamp, cache: str = "data/processed/daily_v1",
         pad_days: float = 2.0, field_cache: str | Path | None = None,
         workers: int = 1) -> list[Prediction]:
    """The daily predictions within [start - pad, end + pad], as outline fields. With
    ``field_cache``, fields are computed once (``workers`` processes), stored there as
    <sample_id>.npy (features in SOURCES order, float16 2048 px) and memory-mapped."""
    samples = pd.read_parquet(f"{cache}/samples.parquet")
    times = pd.to_datetime(samples["time"], utc=True)
    keep = np.flatnonzero(((times >= start - pd.Timedelta(days=pad_days)) &
                           (times <= end + pd.Timedelta(days=pad_days))).to_numpy())
    sids = [samples["sample_id"].iloc[i] for i in keep]
    out = []
    if field_cache is None:
        stores = load_stores(cache)
        for i, sid in zip(keep, sids):
            fields = _fields(sid, stores)
            if fields is not None:
                out.append(Prediction(times.iloc[i], sid, fields))
        return sorted(out, key=lambda p: p.time)
    Path(field_cache).mkdir(parents=True, exist_ok=True)
    todo = [(sid, cache, str(field_cache)) for sid in sids
            if not (Path(field_cache) / f"{sid}.npy").exists()]
    if todo:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_cache_one, todo, chunksize=4))
    for i, sid in zip(keep, sids):
        path = Path(field_cache) / f"{sid}.npy"
        if path.exists():  # absent: a model had no prediction for this sample
            stack = np.load(path, mmap_mode="r")
            out.append(Prediction(times.iloc[i], sid, dict(zip(SOURCES, stack))))
    return sorted(out, key=lambda p: p.time)


_FLOAT32: OrderedDict = OrderedDict()  # id(field) -> (field, float32 copy), most recent last
FLOAT32_CACHE = 12  # 16 MB each: the fields of the last few predictions (per process)


def _float32(field_: np.ndarray) -> np.ndarray:
    """A float32 copy of a (float16, memory-mapped) field, kept for reuse: consecutive film
    frames and strip columns carry the same few predictions."""
    hit = _FLOAT32.get(id(field_))
    if hit is not None and hit[0] is field_:
        _FLOAT32.move_to_end(id(field_))
        return hit[1]
    out = np.asarray(field_, np.float32)
    _FLOAT32[id(field_)] = (field_, out)
    while len(_FLOAT32) > FLOAT32_CACHE:
        _FLOAT32.popitem(last=False)
    return out


def _pair(predictions: list[Prediction], t: pd.Timestamp):
    k = np.searchsorted([p.time for p in predictions], t, side="right")
    a, b = predictions[max(k - 1, 0)], predictions[min(k, len(predictions) - 1)]
    return ((a, 1.0),) if a is b else ((a, 1 - (t - a.time) / (b.time - a.time)),
                                        (b, (t - a.time) / (b.time - a.time)))


def _view(grid, t: pd.Timestamp) -> View:
    if isinstance(grid, View):
        if grid.t != t:
            raise ValueError(f"view is of {grid.t}, not {t}")
        return grid
    return view(grid, t)


def distance(predictions: list[Prediction], feature: str, t: pd.Timestamp, out: Disk,
             grid) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance (output px) to the feature's outline at t, and a fade (0..1), float32.
    ``grid``: the output grid's disk coordinates (x, y), or ``derotate.view`` of them at t
    (pass one view to every feature of a panel: it is computed once)."""
    v = _view(grid, t)
    num = np.zeros(v.slat.shape, np.float32)
    den = np.zeros(v.slat.shape, np.float32)
    lon = None
    for p, wt in _pair(predictions, t):
        if wt <= 0:
            continue
        w = carry(v, FIELD_DISK, p.time)
        vis = np.float32(wt) * smoothstep(0.0, 0.08, np.nan_to_num(w.z, nan=-1))
        num += vis * remap(_float32(p.fields[feature]), w, fill=CLIP)
        den += vis
        lon = w.lon
    d = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.float32(CLIP))
    d *= np.float32(out.radius / FIELD_DISK.radius)
    fade = np.ones_like(d)
    if feature in CMD_FADE:
        lo, hi = CMD_FADE[feature]
        fade = 1 - smoothstep(lo, hi, np.abs(np.nan_to_num(lon, nan=90)))
    return d, fade


def stroke(d: np.ndarray, width: float) -> np.ndarray:
    """Anti-aliased line alpha from a signed distance (px): full within width/2 of the zero."""
    return np.clip(width / 2 + 0.5 - np.abs(d), 0, 1)


def probability(predictions: list[Prediction], stores: dict, feature: str, t: pd.Timestamp,
                out: Disk) -> np.ndarray:
    """The model's stored probability for ``feature`` at time t on ``out``'s grid, carried by
    rotation and blended between the two nearest predictions as ``distance`` is (0 beyond
    1.0 R_sun; faded by CMD_FADE). ``stores``: ``load_stores(cache)``."""
    name, channel = SOURCES[feature]
    meta, probs, pos = stores[name]
    size = meta["image_size"]
    src = Disk(size, canonical_center(size), canonical_center(size), canonical_radius(size))
    v = view(out.coords(), t)
    num = np.zeros(v.slat.shape, np.float32)
    den = np.zeros(v.slat.shape, np.float32)
    lon = None
    for p, wt in _pair(predictions, t):
        if wt <= 0 or p.sample_id not in pos:
            continue
        img = np.asarray(probs[pos[p.sample_id], channel], np.float32) / 255
        w = carry(v, src, p.time)
        vis = np.float32(wt) * smoothstep(0.0, 0.08, np.nan_to_num(w.z, nan=-1))
        num += vis * remap(img, w, fill=0.0)
        den += vis
        lon = w.lon
    res = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.float32(0.0))
    res *= v.r <= 1.0
    if feature in CMD_FADE and lon is not None:
        res *= 1 - smoothstep(*CMD_FADE[feature], np.abs(np.nan_to_num(lon, nan=90)))
    return res.astype(np.float32)
