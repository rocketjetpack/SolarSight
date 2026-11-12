"""Fetch and store Helioviewer JP2 frames for every converted SCSS-Net annotation.

Run from the repository root after scripts/convert_scss_net.py:

    python scripts/fetch_scss_net_images.py              # all 7 AIA EUV wavelengths
    python scripts/fetch_scss_net_images.py --limit 3    # a short trial
    python scripts/fetch_scss_net_images.py --verify     # check stored data, no fetching

The run is resumable: interrupt it at any time and run it again to continue.
Frames go to data/raw/helioviewer/ and the annotation-to-frame links to
data/manifests/scss_net_helioviewer.jsonl.
"""

import argparse
import sys
from pathlib import Path

from solarsight.data.frame_store import FrameStore
from solarsight.data.helioviewer import HelioviewerClient
from solarsight.data.scss_net_images import (
    AIA_EUV_WAVELENGTHS,
    fetch_annotation_images,
    load_manifest,
    summarize_manifest,
    verify_manifest,
)
from solarsight.models.annotations import SolarAnnotation

ANNOTATION_ROOT = Path("data/annotations")
STORE_ROOT = Path("data/raw/helioviewer")
MANIFEST_PATH = Path("data/manifests/scss_net_helioviewer.jsonl")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--wavelengths",
    type=int,
    nargs="+",
    default=list(AIA_EUV_WAVELENGTHS),
    help="AIA wavelengths in angstrom (default: all 7 EUV channels)",
)
parser.add_argument("--limit", type=int, help="only the first N annotations (by timestamp)")
parser.add_argument(
    "--retry-failed",
    action="store_true",
    help="also retry tasks rejected for having no frame within the time tolerance",
)
parser.add_argument(
    "--verify",
    action="store_true",
    help="check every stored frame (decodes each one) and the manifest; no fetching",
)
args = parser.parse_args()

# Load and validate every annotation before making any request.
annotation_paths = [
    path
    for directory in ("ar", "ch")
    for path in sorted((ANNOTATION_ROOT / directory).glob("*.json"))
]
if not annotation_paths:
    sys.exit(
        f"No annotations found under {ANNOTATION_ROOT}; run scripts/convert_scss_net.py first."
    )

annotations = sorted(
    (
        SolarAnnotation.model_validate_json(path.read_text(encoding="utf-8"))
        for path in annotation_paths
    ),
    key=lambda annotation: (annotation.observation.timestamp, annotation.source.original_file),
)
if args.limit is not None:
    annotations = annotations[: args.limit]

store = FrameStore(STORE_ROOT)

if args.verify:
    problems = store.verify() + verify_manifest(load_manifest(MANIFEST_PATH), store)
    for problem in problems:
        print(problem)
    print(f"Verification found {len(problems)} problem(s).")
    sys.exit(1 if problems else 0)

print(f"Annotations: {len(annotations)}  wavelengths: {args.wavelengths}")

try:
    stats = fetch_annotation_images(
        annotations,
        args.wavelengths,
        HelioviewerClient(),
        store,
        MANIFEST_PATH,
        retry_failed=args.retry_failed,
        progress=sys.stderr.isatty(),
    )
    print(
        f"This run: downloaded {stats.downloaded}, reused {stats.reused}, "
        f"skipped {stats.skipped}, failed {stats.failed}"
    )
finally:
    # Summarize the whole manifest, including after an interruption.
    print()
    for line in summarize_manifest(load_manifest(MANIFEST_PATH), annotations, args.wavelengths):
        print(line)
