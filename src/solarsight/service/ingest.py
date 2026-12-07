"""One pass of the live service: fetch the AIA frames for each requested time the catalogue
hasn't tried yet, run the model, track, and record the run (``tracking.database``). No image
is kept: frames go to a temporary directory that is removed after each run.

The requests start after the last one the catalogue tried, whatever came of it, so an hour
without data is not retried forever. While more than ``BACKFILL_AFTER`` behind, they step a
day at a time at 00:00 UT, the archive's cadence, so tracks continue across a downtime
instead of ending in a data gap; then hourly, up to the hour ``latency`` ago.
"""

import fcntl
import logging
import os
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import pandas as pd

from solarsight.tracking.database import Catalogue, Run, run_for
from solarsight.tracking.sources import detection_frame

log = logging.getLogger("solarsight.service")

BACKFILL_AFTER = pd.Timedelta(hours=36)


def _utc(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def next_requests(last: pd.Timestamp | None, now, *, latency=pd.Timedelta(hours=1),
                  limit: int = 12) -> list[pd.Timestamp]:
    """The times to request next, oldest first: after ``last`` (the newest tried), daily at
    00:00 while more than ``BACKFILL_AFTER`` behind the target, then hourly up to the target,
    the hour ``latency`` before ``now``; at most ``limit``. A new catalogue starts at the
    target."""
    target = (_utc(now) - pd.Timedelta(latency)).floor("h")
    if last is None:
        return [target]
    t, out = _utc(last), []
    while len(out) < limit:
        if target - t > BACKFILL_AFTER:
            t = t.normalize() + pd.Timedelta(days=1)
        else:
            t = t.floor("h") + pd.Timedelta(hours=1)
        if t > target:
            break
        out.append(t)
    return out


def origin_of(requested: pd.Timestamp, now, latency) -> str:
    target = (_utc(now) - pd.Timedelta(latency)).floor("h")
    return "backfill" if target - requested > BACKFILL_AFTER else "hourly"


def channel_frames(observation, detection) -> list[dict]:
    """Per channel of the observation: whether the model used it, the Helioviewer image id,
    and the header values that place it (read before the frames are deleted)."""
    from solarsight.data.frame_store import FrameStore

    store, out = FrameStore(observation.store), []
    for w, status in sorted(detection.channels.items()):
        entry = {"wavelength": w, "status": "used" if status == "used" else status[:200]}
        if w in observation.frames:
            stored = store.load(observation.frames[w])
            if stored is not None:
                h = stored.header
                entry.update(image_id=stored.image_id, date_obs=h.date_obs.isoformat(),
                             width=h.width, height=h.height, crpix1=h.crpix1, crpix2=h.crpix2,
                             cdelt1=h.cdelt1, crota2=h.crota2, r_sun=h.r_sun_pixels)
        out.append(entry)
    return out


@contextmanager
def exclusive(path: Path):
    """An exclusive lock on ``path``, or None if another process holds it."""
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def ingest(db: str | Path, *, now=None, model=None, limit: int = 12,
           latency: timedelta = timedelta(hours=1), tolerance: timedelta = timedelta(minutes=30),
           fetch: Callable | None = None) -> list[Run]:
    """Fetch, detect, track and record each time ``next_requests`` gives; the runs written.
    ``model``: a ``Model`` or what ``load_model`` takes (default ``$SOLARSIGHT_MODEL`` or
    "coronal-holes"), loaded only when there is something to do. ``fetch``: replaces
    ``solarsight.fetch`` (tests). Returns [] at once if another ingest holds the lock."""
    from solarsight import inference

    db = Path(db)
    now = _utc(now if now is not None else pd.Timestamp.now(tz="UTC"))
    fetch = fetch or inference.fetch
    with exclusive(db.with_name(db.name + ".lock")) as lock:
        if lock is None:
            log.info("another ingest is running")
            return []
        catalogue = Catalogue(db)
        try:
            requests = next_requests(catalogue.last_requested(), now, latency=latency,
                                     limit=limit)
            if not requests:
                return []
            if not isinstance(model, inference.Model):
                model = inference.load_model(
                    model or os.environ.get("SOLARSIGHT_MODEL", inference.DEFAULT_MODEL),
                    device=os.environ.get("SOLARSIGHT_DEVICE", "cpu"))
            tracker = catalogue.load()
            runs = []
            for requested in requests:
                origin = origin_of(requested, now, latency)
                run = _one(catalogue, tracker, model, requested, origin, tolerance, fetch)
                if run is None:  # the network failed: try this time again next pass
                    break
                runs.append(run)
                log.info("%s %s: %s%s", origin, f"{requested:%Y-%m-%d %H:%M}", run.status,
                         f" ({run.message})" if run.message else "")
                if run.status == "error":
                    break  # the tracker may be half-updated; the next pass reloads it
            return runs
        finally:
            catalogue.close()


def _one(catalogue, tracker, model, requested, origin, tolerance, fetch) -> Run | None:
    with tempfile.TemporaryDirectory(prefix="solarsight-frames-",
                                     ignore_cleanup_errors=True) as tmp:
        try:
            observation = fetch(requested, store=tmp, tolerance=tolerance)
        except LookupError as error:
            run = Run(requested=requested, status="no_data", origin=origin, model=model.name,
                      message=str(error)[:500])
            catalogue.record(tracker, run)
            return run
        except Exception as error:  # noqa: BLE001 - a network failure: retry next pass
            log.warning("fetching %s failed: %r", requested, error)
            return None
        try:
            detection = model.predict(observation)
            frames = channel_frames(observation, detection)
            frame = detection_frame(detection)
            tracker.update(frame)
            run = run_for(tracker, frame, origin=origin, model=model.name,
                          channel_frames=frames)
        except Exception as error:  # noqa: BLE001 - recorded, so it isn't retried forever
            log.exception("detecting or tracking %s failed", requested)
            run = Run(requested=requested, status="error", origin=origin, model=model.name,
                      message=repr(error)[:500])
            catalogue.record(None, run)
            return run
        catalogue.record(tracker, run)
        return run


def create(db: str | Path, *, model=None) -> Catalogue:
    """A new, empty catalogue for the model's features (when no seed was copied in)."""
    from solarsight import inference
    from solarsight.config import TrackingConfig
    from solarsight.tracking import Tracker

    if not isinstance(model, inference.Model):
        model = inference.load_model(
            model or os.environ.get("SOLARSIGHT_MODEL", inference.DEFAULT_MODEL), device="cpu")
    return Catalogue.create(db, Tracker(TrackingConfig(), source={"model": model.name}),
                            features=model.features)
