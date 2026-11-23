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
        k = np.abs(tt[None, :] - tv[:, None]).argmin(axis=1)
        ok = np.abs(tt[k] - tv) <= tolerance.to_timedelta64()
        pick = group.iloc[k[ok]].copy()
        pick["target"] = targets[ok]
        chosen.append(pick.drop_duplicates("name"))
    if not chosen:
        return pd.DataFrame(columns=[*COLUMNS, "target"])
    return pd.concat(chosen).sort_values(["time", "wavelength"], ignore_index=True)
