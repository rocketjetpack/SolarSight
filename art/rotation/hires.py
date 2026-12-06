"""Film frames from Helioviewer's 4096 px JP2s in the shard store, at any panel size.

The store (``scripts/fetch_helioviewer_jp2.py --store``) holds one level-1.5 JP2 per film frame
and channel (the file nearest the film time). A frame is decoded at JPEG2000 level 1 (2048 px,
a wavelet low-pass), its bytes turned back into DN/s (Helioviewer's scaling inverted),
area-resampled to the panel and divided by the degradation factor. A frame with an excluded
QUALITY bit (as in the training cache's QC) or no file is filled as the stacks are: the nearest
good frames within 12 h either side, carried by differential rotation to the film time and
blended linearly in time; with nothing within 12 h it holds the last good frame.
"""

from __future__ import annotations

import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from derotate import Disk
from frames import GAP_MAX, fill

from solarsight.art.extremes import degradation_by_day
from solarsight.data.aia_synoptic import EXCLUDE_MASK
from solarsight.data.shards import ShardStore
from solarsight.preprocessing.decode import decode_jp2, read_embedded_fits_keywords
from solarsight.preprocessing.intensity import bytes_to_dn_per_s

HEADER_BYTES = 65536  # read for a frame's QUALITY (its XML header), not the whole JP2


class Hires:
    """One channel's frames over [start, end) on the film clock (epoch, dt)."""

    def __init__(self, store: str, wl: int, epoch: pd.Timestamp, dt: pd.Timedelta,
                 start: pd.Timestamp, end: pd.Timestamp):
        self.store, self.wl, self.epoch, self.dt = ShardStore(store), wl, epoch, dt
        self.start, self.end = start, end
        self.index = self._index()
        self.deg = degradation_by_day(wl, start, end)

    def _index(self) -> pd.DataFrame:
        lo, hi = self.start - GAP_MAX, self.end + GAP_MAX
        parts = []
        for p in pd.period_range(lo.tz_localize(None), hi.tz_localize(None), freq="M"):
            shard = f"aia_{self.wl}_{p:%Y-%m}"
            if self.store.has_shard(shard):
                parts.append(pd.read_parquet(self.store.part_path(shard)))
        m = pd.concat(parts, ignore_index=True)
        m = m[(m["target"] >= lo) & (m["target"] < hi)].copy()
        m["k"] = ((m["target"] - self.epoch) / self.dt).round().astype(int)
        local, opened = threading.local(), []

        def quality(key: str) -> int:
            """QUALITY from the start of the member (a JP2's XML header ends within ~7 KB of
            its ~1.1 MB), not the whole file; the whole file if the header runs past it."""
            shard, member = key.split("/", 1)
            zips = local.__dict__.setdefault("zips", {})
            if shard not in zips:  # one handle per thread and shard
                zips[shard] = zipfile.ZipFile(self.store.shard_path(shard))
                opened.append(zips[shard])
            with zips[shard].open(member) as f:
                head = f.read(HEADER_BYTES)
            try:
                kw = read_embedded_fits_keywords(head)
            except ValueError:
                kw = read_embedded_fits_keywords(self.store.read(key))
            return int(kw.get("QUALITY", 0))

        try:
            with ThreadPoolExecutor(16) as pool:
                m["quality"] = list(pool.map(quality, m["key"]))
        finally:
            for z in opened:
                z.close()
        m["good"] = (m["quality"] & EXCLUDE_MASK) == 0
        return m.set_index("k").sort_index()[["key", "time", "quality", "good"]]

    def good(self, k: int) -> bool:
        return k in self.index.index and bool(self.index.at[k, "good"])

    def observed(self, k: int, size: int) -> tuple[np.ndarray, Disk, pd.Timestamp]:
        """(DN/s at size px, Disk, observation time) of the frame filed under k."""
        row = self.index.loc[k]
        data = self.store.read(row["key"])
        kw = read_embedded_fits_keywords(data)
        n = int(kw.get("NAXIS1", 4096))
        b = decode_jp2(data, reduce=1)
        dn = cv2.resize(bytes_to_dn_per_s(b, self.wl).astype(np.float32), (size, size),
                        interpolation=cv2.INTER_AREA)
        # reduced pixel j sits at full pixel 2j (decode_jp2); FITS rows count from the bottom
        cx, cy = (float(kw["CRPIX1"]) - 1) / 2, (n - float(kw["CRPIX2"])) / 2
        r = float(kw["RSUN_OBS"]) / float(kw["CDELT1"]) / 2
        s = size / b.shape[0]
        t = pd.Timestamp(row["time"])
        dn /= np.float32(self.deg[t.normalize()])
        return dn, Disk(size, (cx + .5) * s - .5, (cy + .5) * s - .5, r * s), t

    def frame(self, k: int, size: int) -> tuple[np.ndarray, Disk, pd.Timestamp, str]:
        """(log10 DN/s, Disk, time for the outlines, how) for film frame k."""
        if self.good(k):
            dn, disk, t = self.observed(k, size)
            return np.log10(np.maximum(dn, 1e-3)), disk, t, "observed"
        t = self.epoch + k * self.dt
        near = []
        for step in (-1, 1):
            j = k + step
            while abs(j - k) * self.dt <= GAP_MAX:
                if self.good(j):
                    near.append(j)
                    break
                j += step
        if not near:
            j = k - 1
            while not self.good(j):
                j -= 1
            dn, disk, ft = self.observed(j, size)
            return np.log10(np.maximum(dn, 1e-3)), disk, ft, "held"
        out, disk = fill(t, [self.observed(j, size) for j in near], np.float32)
        return np.log10(np.maximum(out, 1e-3)).astype(np.float32), disk, t, "filled"
