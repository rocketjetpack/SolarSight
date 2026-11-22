"""Build the preprocessed SCSS-Net training cache from stored Helioviewer frames.

Run from the repository root after scripts/fetch_scss_net_images.py:

    python scripts/preprocess_scss_net.py --limit 20 --workers 8   # trial run
    python scripts/preprocess_scss_net.py --workers 16              # full build
    python scripts/preprocess_scss_net.py --report-only             # QC figures only
    python scripts/preprocess_scss_net.py --refit-normalization     # new intensity settings
    python scripts/preprocess_scss_net.py --apply-review            # new exclusions / reviews

Review flagged frames with:  streamlit run app/frame_review.py

A trial run (--limit) writes to data/processed/<name>_trial and never touches
the real splits file. QC figures go to outputs/qc/<name>/.
"""

import argparse
import json
import sys
from pathlib import Path

from solarsight.config import PreprocessConfig, load_config
from solarsight.preprocessing.cache import apply_review, build_cache, refit_normalization
from solarsight.preprocessing.report import write_qc_report

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", type=Path, default=Path("configs/preprocess.yaml"))
parser.add_argument("--limit", type=int, help="only the first N samples (trial run)")
parser.add_argument("--workers", type=int, default=1, help="parallel decode/registration workers")
parser.add_argument("--overwrite", action="store_true", help="replace an existing cache")
parser.add_argument("--report-only", action="store_true", help="only regenerate QC figures")
parser.add_argument(
    "--refit-normalization",
    action="store_true",
    help="recompute normalisation constants of an existing cache from its histograms, "
    "using the config's intensity settings (no frames are re-registered)",
)
parser.add_argument(
    "--apply-review",
    action="store_true",
    help="re-apply exclusion rules and frame-review decisions to an existing cache "
    "(no frames are re-registered)",
)
parser.add_argument("--skip-report", action="store_true", help="do not generate QC figures")
args = parser.parse_args()

config = load_config(args.config, PreprocessConfig)
if args.limit is not None:
    config = config.model_copy(update={"name": f"{config.name}_trial"})

cache_dir = config.paths.output_root / config.name
qc_dir = config.paths.qc_dir / config.name

if args.apply_review:
    result = apply_review(cache_dir, config)
    print(json.dumps(result, indent=2))
elif args.refit_normalization:
    result = refit_normalization(cache_dir, config)
    print(f"Normalisation refitted; harmonised channels: {result['harmonized_channels']}")
elif not args.report_only:
    try:
        cache_dir = build_cache(
            config,
            limit=args.limit,
            workers=args.workers,
            overwrite=args.overwrite or args.limit is not None,
            progress=sys.stderr.isatty(),
        )
    except FileExistsError as exc:
        sys.exit(f"{exc}. Use --overwrite to rebuild.")
    print(f"Cache written to {cache_dir}")

report = json.loads((cache_dir / "report.json").read_text(encoding="utf-8"))
print(json.dumps({k: report[k] for k in ("samples", "frames", "frames_excluded")}, indent=2))
for split, counts in report["splits"].items():
    print(f"  {split:<10} {counts}")
print(f"  frame flags: {report['frame_flags']}")
print(f"  labels: {report['labels']}")
rejected = report["ingest_rejected_annotations_not_used"]
print(f"  ingest-rejected annotations (not used): {len(rejected)}")

if not args.skip_report:
    write_qc_report(cache_dir, qc_dir)
    print(f"QC figures written to {qc_dir}")
