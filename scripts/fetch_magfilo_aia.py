"""Fetch the 7 AIA EUV frames co-temporal with every MAGFiLO filament observation.

MAGFiLO labels filaments on GONG H-alpha images. A filament class for the SolarSight model
needs AIA inputs at the same moment, so this fetches the Helioviewer frame nearest each GONG
observation time for each AIA EUV channel. Every manifest line names the label set, feature,
GONG file and time, and the purpose (see data.label_frames).

Run from the repository root, after scripts/convert_magfilo.py:

    python scripts/fetch_magfilo_aia.py --limit 3     # a trial on the first 3 observations
    python scripts/fetch_magfilo_aia.py               # everything (resumable)
    python scripts/fetch_magfilo_aia.py --summary     # coverage of what is already fetched

Frames go to data/raw/helioviewer/ (shared, so existing frames are reused); outcomes go to
data/manifests/magfilo_helioviewer.jsonl.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

from solarsight.data.daily_frames import AIA_EUV_WAVELENGTHS
from solarsight.data.frame_store import FrameStore
from solarsight.data.label_frames import LabelRequest, fetch_label_frames, summarise_label_manifest
from solarsight.models.filaments import FilamentObservation

PURPOSE = ("AIA EUV inputs co-temporal with MAGFiLO filament labels drawn on GONG H-alpha: "
           "pairs each labelled GONG frame with the nearest AIA frame per channel, for "
           "training and evaluating a filament class. The labels stay on the GONG frame; "
           "map them to AIA with the polygons' disk-normalised coordinates.")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--annotations", type=Path, default=Path("data/annotations/filaments/magfilo"))
parser.add_argument("--wavelengths", type=int, nargs="+", default=list(AIA_EUV_WAVELENGTHS))
parser.add_argument("--workers", type=int, default=3)
parser.add_argument("--tolerance-minutes", type=float, default=10.0)
parser.add_argument("--retry-failed", action="store_true")
parser.add_argument("--limit", type=int, help="only the first N observations (by time)")
parser.add_argument("--summary", action="store_true", help="print coverage and exit")
parser.add_argument("--store", type=Path, default=Path("data/raw/helioviewer"))
parser.add_argument("--manifest", type=Path,
                    default=Path("data/manifests/magfilo_helioviewer.jsonl"))
args = parser.parse_args()

if not args.summary:
    observations = sorted(
        (FilamentObservation.model_validate_json(p.read_text())
         for p in args.annotations.glob("*.json")),
        key=lambda o: o.timestamp,
    )
    if args.limit:
        observations = observations[: args.limit]
    requests = [LabelRequest(dataset=o.dataset, feature="filament", instrument=o.instrument,
                             label_file=o.file_name, label_time=o.timestamp, purpose=PURPOSE)
                for o in observations]
    stats = fetch_label_frames(
        requests, args.wavelengths, FrameStore(args.store), args.manifest,
        workers=args.workers, tolerance=timedelta(minutes=args.tolerance_minutes),
        retry_failed=args.retry_failed,
    )
    print(f"[labels] finished: downloaded {stats.downloaded}, reused {stats.reused}, "
          f"skipped {stats.skipped}, failed {stats.failed} (no frame {stats.no_frame})",
          flush=True)
print(json.dumps(summarise_label_manifest(args.manifest, args.wavelengths), indent=2))
