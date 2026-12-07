"""Where the tracker's days come from: the stored daily predictions of the archive sweep, or
``Detection`` objects from ``solarsight.detect``."""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.tracking.tracker import Frame

WAVELENGTHS = (94, 131, 171, 193, 211, 304, 335)


def observer_angles(times) -> tuple[np.ndarray, np.ndarray]:
    """B0 and L0 (degrees) at each UTC time, vectorised."""
    from astropy.time import Time
    from sunpy.coordinates import sun

    stamps = pd.to_datetime(pd.Series(list(times)), utc=True).dt.tz_convert(None).to_numpy()
    t = Time(stamps)
    return (np.atleast_1d(sun.B0(t).to_value("deg")).astype(float),
            np.atleast_1d(sun.L0(t).to_value("deg")).astype(float))


class StoredPredictions:
    """``predictions_<run>.npy`` of a daily cache (``scripts/daily_inference.py``): uint8
    probability × 255, in the order of its sidecar's ``sample_ids``, with the cache's
    ``samples.parquet`` for times, requested dates and channel availability, and its
    ``images.npy`` for the 193 Å frames (``images=False`` to leave them out)."""

    def __init__(self, cache: str | Path, run: str, *, images: bool = True):
        self.cache = Path(cache)
        self.images = np.load(self.cache / "images.npy", mmap_mode="r") if images else None
        wavelengths = json.loads((self.cache / "preprocess_config.json").read_text())[
            "wavelengths"]
        self.channel_193 = wavelengths.index(193)
        path = self.cache / f"predictions_{run}.npy"
        self.meta = json.loads(path.with_suffix(".json").read_text())
        self.array = np.load(path, mmap_mode="r")
        samples = pd.read_parquet(self.cache / "samples.parquet").set_index("sample_id")
        samples = samples.loc[self.meta["sample_ids"]].reset_index()
        samples["position"] = np.arange(len(samples))
        samples["date"] = pd.to_datetime(samples["requested_date"], utc=True).dt.strftime(
            "%Y-%m-%d")
        self.samples = samples.sort_values("date").reset_index(drop=True)
        self.features = tuple(self.meta["features"])
        self.thresholds = dict(self.meta["thresholds"])
        self.source = {"predictions": path.name, "run": self.meta.get("run"),
                       "epoch": self.meta.get("epoch")}

    def rows(self, start=None, end=None) -> pd.DataFrame:
        """The samples ``frames`` yields, in the same order."""
        rows = self.samples
        if start is not None:
            rows = rows[rows["date"] >= f"{pd.Timestamp(start):%Y-%m-%d}"]
        if end is not None:
            rows = rows[rows["date"] <= f"{pd.Timestamp(end):%Y-%m-%d}"]
        return rows

    def frames(self, start=None, end=None) -> Iterator[Frame]:
        rows = self.rows(start, end)
        if not len(rows):
            return
        b0, l0 = observer_angles(rows["time"])
        available = rows[[f"available_{w}" for w in WAVELENGTHS]].to_numpy()
        for k, row in enumerate(rows.itertuples(index=False)):
            image = None
            if self.images is not None and row.available_193:
                image = np.asarray(self.images[row.sample_index, self.channel_193])
            yield Frame(date=row.date, time=pd.Timestamp(row.time),
                        requested=pd.Timestamp(row.requested_date),
                        probabilities=self.array[row.position].astype(np.float32) / 255,
                        features=self.features, thresholds=self.thresholds,
                        b0_deg=float(b0[k]), l0_deg=float(l0[k]),
                        channels=int(available[k].sum()), has_193=bool(row.available_193),
                        image=image)


def detection_frame(detection) -> Frame:
    """A ``Detection`` as a tracker frame, keyed by its requested time."""
    used = [w for w, v in detection.channels.items() if v == "used"]
    requested = pd.Timestamp(detection.requested)
    requested = (requested.tz_localize("UTC") if requested.tzinfo is None
                 else requested.tz_convert("UTC"))
    return Frame(date=f"{requested:%Y-%m-%d}", time=detection.time, requested=requested,
                 probabilities=detection.probabilities, features=tuple(detection.features),
                 thresholds=dict(detection.thresholds), b0_deg=detection.b0_deg,
                 l0_deg=detection.l0_deg, channels=len(used), has_193=193 in used,
                 image=detection.image)
