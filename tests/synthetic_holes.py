"""Synthetic coronal holes for tracking tests: spherical caps fixed in Carrington coordinates,
drawn on the disk with the real B0 and L0 of each frame's time, so they rotate as real holes
do. Frames are indexed by day ``k`` (a float: 0.5 is noon of day 0)."""

from functools import cache

import numpy as np
import pandas as pd

from solarsight.preprocessing.geometry import disk_coordinates, to_heliographic
from solarsight.tracking import Frame
from solarsight.tracking.sources import observer_angles

SIZE = 256
FEATURES = ("coronal_hole", "coronal_hole_nssc")
THRESHOLDS = {f: 0.5 for f in FEATURES}
T0 = pd.Timestamp("2020-03-01 00:00", tz="UTC")


def when(k: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(hours=round(24 * k))


@cache
def angles(k: float) -> tuple[float, float]:
    b0, l0 = observer_angles([when(k)])
    return float(b0[0]), float(l0[0])


def lon_at(cmd: float, k: float = 0) -> float:
    """The Carrington longitude at central-meridian distance ``cmd`` at day ``k``."""
    return (angles(k)[1] + cmd) % 360


def probabilities(k: float, blobs, size: int = SIZE) -> np.ndarray:
    """Caps (lat, Carrington lon, radius; degrees) at probability 1 in both conventions, or
    (lat, lon, radius, p) at probability p."""
    b0, l0 = angles(k)
    lat, cmd = to_heliographic(*disk_coordinates(size), b0)
    p = np.zeros((2, size, size), np.float32)
    for blob in blobs:
        blat, blon, radius = (np.radians(v) for v in blob[:3])
        value = blob[3] if len(blob) > 3 else 1.0
        cos_d = (np.sin(lat) * np.sin(blat)
                 + np.cos(lat) * np.cos(blat) * np.cos(cmd - (blon - np.radians(l0))))
        p[:, np.nan_to_num(cos_d, nan=-1) >= np.cos(radius)] = value
    return p


def frame(k: float, blobs, *, dark=None, offset_minutes: float = 0, **kwargs) -> Frame:
    """Frame at day ``k`` with the model outlining ``blobs``; with ``dark`` (blobs), a 193 Å
    image that is quiet Sun (byte 180) except where those blobs are (byte 60).
    ``offset_minutes`` moves the observation away from the requested time (as a 00:00 request
    answered by a 23:58 frame)."""
    b0, l0 = angles(k)
    image = None
    if dark is not None:
        disk = probabilities(k, [(90.0, 0.0, 180.0)])[0] > 0
        image = np.where(probabilities(k, dark)[0] > 0, 60, np.where(disk, 180, 0))
        image = image.astype(np.uint8)
    requested = when(k)
    kwargs.setdefault("requested", requested)
    return Frame(date=f"{requested:%Y-%m-%d}",
                 time=requested + pd.Timedelta(minutes=offset_minutes),
                 probabilities=probabilities(k, blobs), features=FEATURES,
                 thresholds=THRESHOLDS, b0_deg=b0, l0_deg=l0, image=image, **kwargs)


def pair(k: float, separation: float, cmd: float = -50.0):
    """Two equal holes ``separation`` degrees apart in longitude, centred at ``cmd`` on day 0."""
    return [(0.0, lon_at(cmd - separation / 2), 7.0), (0.0, lon_at(cmd + separation / 2), 7.0)]


def scenario():
    """Two holes that merge and separate, a third that comes and goes, a missing day; with
    images."""
    sep = {**dict.fromkeys(range(5), 24), **dict.fromkeys(range(5, 8), 8),
           **dict.fromkeys(range(8, 14), 24)}
    extra = (-25.0, lon_at(-10), 8.0)
    return [frame(k, pair(k, sep[k]) + ([extra] if 4 <= k <= 9 else []),
                  dark=pair(k, sep[k]) + [extra])  # images carry state across a save too
            for k in range(14) if k != 11]


ARCHIVE_CONFIG = dict(max_merge_days=3, cap_absent_days=6, max_gap_days=7)


def archive_like():
    """Daily frames with what the archive has: missing dates, degraded and unusable days,
    faint days, a merge that expires, a split that rejoins, a polar cap that is absent across
    gaps and ends, a gap longer than ``max_gap_days``, and observation times on the previous
    UT date. Use with ``TrackingConfig(**ARCHIVE_CONFIG)``."""
    big, small = (0.0, lon_at(-62), 9.0), (0.0, lon_at(-42), 6.0)
    grown = (0.0, lon_at(-46), 10.0)        # the small hole grows into the big one on day 3
    fader = (-20.0, lon_at(-60), 8.0)       # faint on days 5-6, missed from day 7: disappears
    cap = (-90.0, 0.0, 25.0)                # south cap, absent from day 9
    sep = {12: 8, 13: 8, 14: 22, 15: 8, 16: 8}  # a pair that splits and rejoins

    def twins(k):
        s = sep.get(k, 8)
        return [(0.0, lon_at(-40 - s / 2, 12), 7.0), (0.0, lon_at(-40 + s / 2, 12), 7.0)]

    late = (15.0, lon_at(-30, 30), 8.0)     # first seen after the long gap
    frames = []
    for k in [*range(0, 11), *range(12, 18), 19, 20, *range(30, 36)]:  # 11, 18, 21-29 missing
        blobs = []
        if k < 12:
            blobs += [big, small] if k < 3 else [big, grown]
        if k <= 4:
            blobs.append(fader)
        elif k <= 6:
            blobs.append((*fader, 0.4))
        if k < 9:
            blobs.append(cap)
        if 12 <= k <= 20:
            blobs += twins(k)
        if k >= 30:
            blobs.append(late)
        kwargs = {}
        if k == 2:
            kwargs["channels"] = 3        # degraded
        if k == 13:
            kwargs["has_193"] = False     # degraded
        if k == 19:
            kwargs["channels"] = 1        # unusable
        frames.append(frame(k, blobs, dark=blobs if k % 4 else None,
                            offset_minutes=-2 if k % 3 else 1, **kwargs))
    return frames


HOURLY_CONFIG = dict(max_merge_days=1, rejoin_days=1, max_gap_days=1, cap_absent_days=1,
                     max_misses=1, max_unseen=2)


def hourly_mix():
    """Frames every 2 hours over 6 days with a 30-hour gap, for ``TrackingConfig(
    **HOURLY_CONFIG)``: a pair that flickers between one and two holes, a merge that outlasts
    ``max_merge_days``, a hole that goes faint and is missed, degraded and unusable frames, a
    stale frame (a new request answered by the previous image), a repeated request, and a
    south polar cap that goes missing."""
    big, small = (0.0, lon_at(-62), 9.0), (0.0, lon_at(-42), 6.0)
    grown = (0.0, lon_at(-46), 10.0)
    fader = (-20.0, lon_at(-50), 8.0)
    cap = (-90.0, 0.0, 25.0)
    hours = [h for h in range(0, 6 * 24, 2) if not 70 <= h < 100]  # gap: hours 70-98
    frames = []
    for h in hours:
        k = h / 24
        blobs = [big, small] if h < 20 else [big, grown]
        if h < 30:
            blobs.append(fader)
        elif h < 40:
            blobs.append((*fader, 0.4))
        if h < 50:
            blobs.append(cap)
        if h >= 100:  # a pair that flickers between joined and apart: splits that rejoin
            s = 8 if (h // 4) % 3 else 24
            blobs += [(10.0, lon_at(-35 - s / 2, 4), 7.0), (10.0, lon_at(-35 + s / 2, 4), 7.0)]
            s = 8 if 108 <= h < 116 else 24  # two holes that join for 8 hours and separate
            blobs += [(-30.0, lon_at(-5 - s / 2, 4), 6.0), (-30.0, lon_at(-5 + s / 2, 4), 6.0)]
        kwargs = {}
        if h in (12, 106):
            kwargs["channels"] = 3
        if h == 46:
            kwargs["channels"] = 1
        frames.append(frame(k, blobs, dark=blobs if h % 6 else None, **kwargs))
        if h == 24:  # a new request answered by the same image
            frames.append(frame(25 / 24, blobs, offset_minutes=-60))
        if h == 110:  # the same request again
            frames.append(frame(k, blobs))
    return frames
