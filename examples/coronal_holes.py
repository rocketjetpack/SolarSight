"""Coronal holes for one date and time, or for every step of a range: the SolarSight
quick start as a script.

    python examples/coronal_holes.py 2024-12-19T00:00
    python examples/coronal_holes.py 2024-12-01 --to 2024-12-31 --out ch_december

For each time it fetches the AIA image nearest that time in each of the 7 EUV channels from
Helioviewer (reusing images already downloaded) and runs the model. It writes:
- <out>/<time>.png: AIA 193 Å with both outlines;
- <out>/holes.csv: one row per hole;
- <out>/summary.csv: one row per time and convention.

The outlines are model predictions, not observations.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import solarsight  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("time", help="UTC date and time, e.g. 2024-12-19T00:00")
parser.add_argument("--to", help="last time of a range (inclusive)")
parser.add_argument("--every", default="1D", help="step of a range (pandas offset, e.g. 6h)")
parser.add_argument("--out", type=Path, default=Path("coronal_holes"))
parser.add_argument("--store", help="frame store (default ~/.cache/solarsight/frames)")
parser.add_argument("--offline", action="store_true", help="use only stored frames")
parser.add_argument("--tolerance", default="1h", help="furthest a frame may be from the time")
parser.add_argument("--device", help="cuda or cpu (default: cuda when available)")
args = parser.parse_args()

times = (pd.date_range(args.time, args.to, freq=args.every, tz="UTC") if args.to
         else [pd.Timestamp(args.time, tz="UTC")])
model = solarsight.load_model(device=args.device)
results = solarsight.detect(list(times), model=model, store=args.store, offline=args.offline,
                            tolerance=pd.Timedelta(args.tolerance))

args.out.mkdir(parents=True, exist_ok=True)
holes, summary = [], []
for result in results:
    print(result)
    stem = f"{result.time:%Y-%m-%dT%H%M}"
    ax = result.plot()
    ax.figure.savefig(args.out / f"{stem}.png", dpi=120, bbox_inches="tight")
    plt.close(ax.figure)
    holes.append(result.holes().assign(time=result.time))
    summary.append(result.summary().reset_index().assign(time=result.time,
                                                         overlap=result.overlap))
if results:
    pd.concat(holes).to_csv(args.out / "holes.csv", index=False)
    pd.concat(summary).to_csv(args.out / "summary.csv", index=False)
print(f"{len(results)} of {len(times)} times; wrote {args.out}/")
