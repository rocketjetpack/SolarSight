"""Shared functions for the gores piece: stage maps, solar longitude bands, tone."""

import cv2
import numpy as np

from solarsight.preprocessing.geometry import canonical_center, canonical_radius


def stage_maps(stages, kind: str, prob_ch: np.ndarray) -> list[np.ndarray]:
    out = []
    for st in stages:
        a = st.act.astype(np.float64)
        c, h, w = a.shape
        x = a.reshape(c, -1)
        if kind == "energy":
            m = np.sqrt((x ** 2).sum(0))
        elif kind == "pc1":
            xc = x - x.mean(1, keepdims=True)
            _, _, vt = np.linalg.svd(xc.T, full_matrices=False)
            m = xc.T @ vt[0]
            if np.corrcoef(m, np.sqrt((x ** 2).sum(0)))[0, 1] < 0:
                m = -m
        else:  # agrees
            p = cv2.resize(prob_ch, (w, h), interpolation=cv2.INTER_AREA).ravel()
            xs = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
            ps = (p - p.mean()) / (p.std() + 1e-9)
            corr = xs @ ps / len(ps)
            k = int(np.argmax(np.abs(corr)))
            m = x[k] * np.sign(corr[k])
        out.append(m.reshape(h, w))
    return out


def longitude_grid(size: int, b0_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Heliographic longitude (deg from central meridian, + west) and an on-disk mask."""
    c0, R = canonical_center(size), canonical_radius(size)
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx - c0) / R
    y = -(yy - c0) / R  # up
    r2 = x * x + y * y
    disk = r2 <= 1.0
    z = np.sqrt(np.clip(1 - r2, 0, None))
    b = np.radians(b0_deg)
    # Rotate the line of sight about the x axis by B0 (observer above/below the equator).
    zs = z * np.cos(b) + y * np.sin(b)
    lon = np.degrees(np.arctan2(x, zs))
    return lon, disk


def band_index(lon: np.ndarray, spacing: str, n: int = 12) -> np.ndarray:
    if spacing == "longitude":
        return np.clip(((lon + 90) // (180 / n)).astype(int), 0, n - 1)
    s = np.sin(np.radians(lon))  # equal width on screen at the equator
    return np.clip(((s + 1) // (2 / n)).astype(int), 0, n - 1)


def tone_map(m: np.ndarray, size: int, disk: np.ndarray, method: str) -> np.ndarray:
    up = cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)
    vals = up[disk]
    if method == "rank":  # rank-equalise over the disk: same tonal spread for every stage
        order = np.sort(vals)
        t = np.searchsorted(order, up) / len(order)
        return t.astype(np.float32)
    lo, hi = np.percentile(vals, [1, 99.5])
    return np.clip((up - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def b0_degrees(time) -> float:
    """Heliographic latitude of disk centre (B0) for a timestamp, via sunpy."""
    import pandas as pd
    from sunpy.coordinates.sun import B0

    t = pd.Timestamp(time).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")
    return float(B0(t).deg)
