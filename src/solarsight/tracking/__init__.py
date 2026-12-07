"""Coronal-hole tracking: one ID per hole, from the day it is first seen to the day it leaves
the disk, merges or fades.

    import solarsight

    tracks = solarsight.track("2024-12-01", "2024-12-31")
    tracks.on("2024-12-19")             # that day's holes, with their IDs
    tracks.history("CH-20241212-01")    # one hole, day by day
    tracks.plot("CH-20241212-01")

``tracker`` holds the rules, ``objects`` what one hole is, ``grid`` the Carrington cells
outlines are compared on, ``store`` the tables, ``sources`` where days come from. These are
tracks of model predictions, not observations.
"""

from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path

import pandas as pd

from solarsight.config import TrackingConfig
from solarsight.tracking.store import Tracks
from solarsight.tracking.tracker import Frame, Tracker

CHUNK_DAYS = 32  # days fetched and predicted at a time (a day holds ~3 MB in memory)


def track(start, end, *, model=None, store: str | Path | None = None,
          tolerance: timedelta | None = None, offline: bool = False,
          config: TrackingConfig | None = None, batch_size: int = 8,
          workers: int = 1) -> Tracks:
    """Detect coronal holes once a day from ``start`` to ``end`` (inclusive, at ``start``'s
    time of day) and follow them. Days without usable frames are gaps. Arguments as in
    ``solarsight.detect``; ``config`` sets the tracking rules."""
    from solarsight.inference import DEFAULT_TOLERANCE, Model, detect, load_model
    from solarsight.tracking.sources import detection_frame

    times = list(pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="1D",
                               tz=None if pd.Timestamp(start).tzinfo else "UTC"))
    model = model if isinstance(model, Model) else load_model(**({} if model is None
                                                                 else {"model": model}))
    tracker = Tracker(config, source={"model": model.name})
    for k in range(0, len(times), CHUNK_DAYS):
        for detection in detect(times[k:k + CHUNK_DAYS], model=model, store=store,
                                tolerance=tolerance or DEFAULT_TOLERANCE, offline=offline,
                                batch_size=batch_size, workers=workers):
            tracker.update(detection_frame(detection))
    return tracker.result()


def run(frames: Iterable[Frame], *, config: TrackingConfig | None = None,
        source: dict | None = None) -> Tracker:
    """A tracker fed ``frames`` in order."""
    tracker = Tracker(config, source=source)
    for frame in frames:
        tracker.update(frame)
    return tracker


__all__ = ["Frame", "Tracker", "Tracks", "TrackingConfig", "run", "track"]
