"""What archive listings share: one row per file (name, time, wavelength) and picking the file
nearest each wanted time. Used by aia_synoptic (JSOC) and helioviewer_archive (Helioviewer's
static JP2 tree)."""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["name", "time", "wavelength"]


def listing_frame(rows) -> pd.DataFrame:
    """Rows of (name, UTC time, wavelength) as a listing; duplicates dropped."""
    out = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("name")
    out["time"] = pd.to_datetime(out["time"], utc=True)
    out["wavelength"] = out["wavelength"].astype(int)
    return out.reset_index(drop=True)


def _nearest_index(times: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """For each wanted time, the index of the nearest of the sorted ``times``: on a tie the
    earlier time, and of equal times the first. O((n + m) log n), no n x m matrix."""
    right = np.clip(np.searchsorted(times, wanted, side="left"), 0, len(times) - 1)
    left = np.clip(right - 1, 0, len(times) - 1)
    k = np.where(np.abs(times[right] - wanted) < np.abs(times[left] - wanted), right, left)
    return np.searchsorted(times, times[k], side="left")  # first of equal times


def nearest(files: pd.DataFrame, targets, tolerance: pd.Timedelta) -> pd.DataFrame:
    """Per wavelength, the file nearest each target time within ``tolerance`` (no duplicates).
    Adds a ``target`` column (the target each file was chosen for; the first if several)."""
    targets = pd.DatetimeIndex(targets)
    if targets.tz is None:
        targets = targets.tz_localize("UTC")
    chosen = []
    for _, group in files.groupby("wavelength"):
        group = group.sort_values("time").reset_index(drop=True)
        tt = pd.to_datetime(group["time"], utc=True).dt.tz_convert(None).to_numpy()
        if not len(tt) or not len(targets):
            continue
        tv = targets.tz_convert(None).to_numpy()
        k = _nearest_index(tt, tv)
        ok = np.abs(tt[k] - tv) <= tolerance.to_timedelta64()
        pick = group.iloc[k[ok]].copy()
        pick["target"] = targets[ok]
        chosen.append(pick.drop_duplicates("name"))
    if not chosen:
        return pd.DataFrame(columns=[*COLUMNS, "target"])
    return pd.concat(chosen).sort_values(["time", "wavelength"], ignore_index=True)
