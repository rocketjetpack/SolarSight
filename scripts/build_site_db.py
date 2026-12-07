"""Build the live site's seed catalogue: the archive's daily predictions tracked into SQLite,
with outlines and the Helioviewer image of every channel, for the service to continue hourly.

    python scripts/build_site_db.py                                  # whole archive
    python scripts/build_site_db.py --check outputs/tracks/scss_nssc_heads_s42_v1
    python scripts/build_site_db.py --reload-from 2026-01-01 --check ...   # as the service

Reads <daily>/predictions_<run>.npy (scripts/daily_inference.py) and the frame store's
sidecars (image ids and headers; no image is decoded). ``--check`` compares the catalogue's
tables with a parquet catalogue of the same predictions (scripts/track_holes.py).
``--reload-from`` reloads the tracker from the database before every frame from that date,
as the hourly service does, which tests that path on real data. Tracks of model
predictions, not observations.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from solarsight.config import TrackingConfig
from solarsight.data.frame_store import FrameStore
from solarsight.tracking import Tracker
from solarsight.tracking.database import Catalogue, run_for
from solarsight.tracking.sources import WAVELENGTHS, StoredPredictions
from solarsight.tracking.store import TABLES

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--daily", type=Path, default=Path("data/processed/daily_v2"))
parser.add_argument("--run", default="scss_nssc_heads_s42")
parser.add_argument("--frames", type=Path, default=Path("data/raw/helioviewer"))
parser.add_argument("--db", type=Path, default=Path("outputs/service/solarsight-seed.sqlite"))
parser.add_argument("--start")
parser.add_argument("--end")
parser.add_argument("--reload-from", help="reload the tracker before every frame from this date")
parser.add_argument("--check", type=Path, help="parquet catalogue to compare the tables with")
parser.add_argument("--batch", type=int, default=200, help="frames per transaction")
args = parser.parse_args()


def channel_frames(store: FrameStore, row) -> list[dict]:
    out = []
    for w in WAVELENGTHS:
        path = getattr(row, f"frame_{w}")
        stored = store.load(path) if getattr(row, f"available_{w}") and path else None
        if stored is None:
            out.append({"wavelength": w, "status": "missing"})
            continue
        h = stored.header
        out.append({"wavelength": w, "status": "used", "image_id": stored.image_id,
                    "date_obs": h.date_obs.isoformat(), "width": h.width, "height": h.height,
                    "crpix1": h.crpix1, "crpix2": h.crpix2, "cdelt1": h.cdelt1,
                    "crota2": h.crota2, "r_sun": h.r_sun_pixels})
    return out


if args.db.exists():
    raise SystemExit(f"{args.db} exists: remove it or choose another --db")
source = StoredPredictions(args.daily, args.run)
store = FrameStore(args.frames)
model = f"{source.meta.get('run')} epoch {source.meta.get('epoch')} (archive predictions)"
Catalogue.create(args.db, Tracker(TrackingConfig(), source=source.source),
                 features=source.features).close()
catalogue = Catalogue(args.db)
tracker = catalogue.load()
rows = source.rows(args.start, args.end)
began = time.time()
pending = 0
for row, frame in tqdm(zip(rows.itertuples(index=False), source.frames(args.start, args.end),
                           strict=True), total=len(rows), unit="day"):
    if args.reload_from and frame.date >= args.reload_from:
        catalogue.commit()
        catalogue.close()
        catalogue = Catalogue(args.db)
        tracker = catalogue.load()
    tracker.update(frame)
    if tracker.outcome == "done":
        continue
    run = run_for(tracker, frame, origin="archive", model=model,
                  channel_frames=channel_frames(store, row))
    pending += 1
    catalogue.record(tracker, run, commit=pending % args.batch == 0)
catalogue.commit()
counts = dict(catalogue.db.execute("SELECT status, count(*) FROM runs GROUP BY status"))
catalogue.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
print(catalogue.tracks())
print(f"{len(rows)} days in {time.time() - began:.0f} s; runs {counts}; "
      f"{args.db.stat().st_size / 1e6:.0f} MB at {args.db}")
if args.check:
    exported = catalogue.export()
    for name in TABLES:
        want = pd.read_parquet(args.check / f"{name}.parquet")
        pd.testing.assert_frame_equal(exported[name], want, check_dtype=False,
                                      check_exact=True, obj=name)
    print(f"tables equal to {args.check}")
catalogue.close()
