"""Would neighbouring days help the coronal-hole model? A check that needs no training.

Uses a run's stored daily predictions (scripts/daily_inference.py) and the differential-rotation
code of the rotation films (art/rotation/derotate.py). Three parts:

A. For every coronal-hole test frame (SCSS-Net and NSSC), the daily predictions of days
   t-3..t+3 are rotated to the label's time, their probabilities averaged, and the result
   thresholded at the output's own threshold and scored against the label: whole disk and by
   zone (centre, east/west limb, polar). Compared with the nearest single day rotated the same
   way, with 95% intervals from a bootstrap over calendar months.
B. As A for windows t, t±1, t±2, but each window's threshold is chosen on the validation
   frames (averaging changes how probabilities are spread, so the single-day threshold would
   be unfair to it).
C. Day-to-day consistency: on consecutive NSSC days, yesterday's mask rotated to today against
   today's, for the NSSC labels and for the model, with the Howard differential rotation, with
   rigid rotation at the Carrington rate, and without rotation.

Run from the repository root:

    python scripts/check_temporal_context.py --run scss_nssc_heads_s42

Writes outputs/analysis/temporal_context/{per_frame.csv, summary.json}.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "art" / "rotation"))
import derotate  # noqa: E402
from derotate import Disk, carry, remap, view  # noqa: E402

from solarsight.analysis.diagnostics import load_run  # noqa: E402
from solarsight.data.dataset import ScssNetDataset  # noqa: E402
from solarsight.preprocessing.geometry import canonical_center, canonical_radius  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--run", default="scss_nssc_heads_s42",
                    help="a run with outputs coronal_hole and coronal_hole_nssc")
parser.add_argument("--daily", type=Path, default=Path("data/processed/daily_v2"))
parser.add_argument("--pairs", type=int, default=200, help="consecutive-day pairs for part C")
parser.add_argument("--out", type=Path, default=Path("outputs/analysis/temporal_context"))
args = parser.parse_args()

LABEL_SETS = {"scss": Path("data/processed/scss_net_v2"), "nssc": Path("data/processed/nssc_v2")}
OUTPUT = {"scss": "coronal_hole", "nssc": "coronal_hole_nssc"}
WINDOWS = {"day 0": [0], "t±1": [-1, 0, 1], "t±2": [-2, -1, 0, 1, 2],
           "t±3": [-3, -2, -1, 0, 1, 2, 3], "t-3..t (past only)": [-3, -2, -1, 0]}
THRESHOLDS = np.round(np.arange(0.2, 0.81, 0.05), 2)
CARRINGTON_SYNODIC = 360 / 27.2753  # deg/day
args.out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

run = load_run(Path("runs") / args.run)
features = list(run.data_config.features)
meta = json.loads((args.daily / f"predictions_{args.run}.json").read_text())
probs = np.load(args.daily / f"predictions_{args.run}.npy", mmap_mode="r")
daily = pd.read_parquet(args.daily / "samples.parquet").set_index("sample_id").loc[
    meta["sample_ids"]]
daily_time = pd.to_datetime(daily["time"], utc=True)
day_index = {pd.Timestamp(d).date(): i for i, d in
             enumerate(pd.to_datetime(daily["requested_date"], utc=True))}

size = run.data_config.image_size
disk = Disk(size, canonical_center(size), canonical_center(size), canonical_radius(size))
x, y = disk.coords()
r = np.hypot(x, y)
ZONES = {"whole disk": r <= 1, "centre (r <= 0.8)": r <= 0.8,
         "east/west limb (r > 0.8, |y| < 0.6)": (r > 0.8) & (r <= 1) & (np.abs(y) < 0.6),
         "polar (|y| >= 0.8)": (r <= 1) & (np.abs(y) >= 0.8)}


def iou(a, b, on):
    union = ((a | b) & on).sum()
    return np.nan if union == 0 else ((a & b) & on).sum() / union


def month_bootstrap(diff, months, n=2000):
    labels = np.unique(months)
    member = [np.flatnonzero(months == m) for m in labels]
    boot = [np.nanmean(diff[np.concatenate([member[j] for j in
                                            rng.integers(0, len(labels), len(labels))])])
            for _ in range(n)]
    return [float(v) for v in np.percentile(boot, [2.5, 97.5])]


def dataset(name, split):
    config = run.data_config.model_copy(
        update={"cache": LABEL_SETS[name], "features": ["coronal_hole"], "extra_caches": []})
    return ScssNetDataset(LABEL_SETS[name], split, config)


# Training days of the run's caches: no neighbour day used may be one.
train_ordinals = np.array(sorted({
    d.toordinal() for cache in LABEL_SETS.values()
    for d in pd.to_datetime(pd.read_parquet(cache / "samples.parquet").query("split == 'train'")
                            ["time"], utc=True).dt.date}))


def frames(name, split):
    """Per labelled frame: label, disk mask, month, and the daily predictions of t-3..t+3
    rotated to the label time (NaN where a point was behind the limb)."""
    ds = dataset(name, split)
    times = ds.reader.samples.set_index("sample_id")["time"]
    out = features.index(OUTPUT[name])
    for k in range(len(ds)):
        item = ds[k]
        on = item["loss_mask"][0].numpy() > 0
        if not on.any():
            continue  # labelled for active regions only
        t = pd.Timestamp(times[item["sample_id"]])
        nearest = daily_time.index[np.argmin(np.abs((daily_time - t).dt.total_seconds()))]
        day0 = pd.Timestamp(daily.loc[nearest, "requested_date"]).date()
        grid = view((x, y), t)
        carried = {}
        for offset in range(-3, 4):
            day = day0 + pd.Timedelta(days=offset)
            if day in day_index:
                j = np.searchsorted(train_ordinals, day.toordinal())
                gap = min(abs(int(train_ordinals[q]) - day.toordinal())
                          for q in (j - 1, j) if 0 <= q < len(train_ordinals))
                if gap == 0:
                    raise SystemExit(f"{day} is a training day of {args.run}")
                i = day_index[day]
                carried[offset] = remap(probs[i, out].astype(np.float32) / 255,
                                        carry(grid, disk, daily_time.iloc[i]), np.nan)
        yield {"sample_id": item["sample_id"], "month": item["sample_id"][:7], "on": on,
               "label": (item["target"][0].numpy() >= 0.5) & on, "carried": carried,
               "threshold": run.thresholds[OUTPUT[name]]}


def window_mean(carried, offsets):
    p = np.nanmean(np.stack([carried[o] for o in offsets if o in carried]), axis=0)
    return np.where(np.isfinite(p), p, np.nan_to_num(carried[0]))  # seen on no other day


summary = {"run": args.run, "A_own_threshold": {}, "B_thresholds_from_validation": {},
           "C_day_to_day": {}}
rows = []
for name in LABEL_SETS:
    # A and B (test), B's thresholds from validation.
    best = {}
    val = [f for f in frames(name, "validation")]
    for window in ("day 0", "t±1", "t±2"):
        scores = {th: np.nanmean([iou(window_mean(f["carried"], WINDOWS[window]) >= th,
                                      f["label"], f["on"]) for f in val]) for th in THRESHOLDS}
        best[window] = float(max(scores, key=scores.get))
    for f in frames(name, "test"):
        row = {"label_set": name, "sample_id": f["sample_id"], "month": f["month"]}
        for window, offsets in WINDOWS.items():
            p = window_mean(f["carried"], offsets)
            for zone, z in ZONES.items():
                row[f"A | {window} | {zone}"] = iou(p >= f["threshold"], f["label"], f["on"] & z)
            if window in best:
                row[f"B | {window}"] = iou(p >= best[window], f["label"], f["on"])
        rows.append(row)
    table = pd.DataFrame([r for r in rows if r["label_set"] == name])
    months = table["month"].to_numpy()
    part_a = {}
    for zone in ZONES:
        base = table[f"A | day 0 | {zone}"].to_numpy(float)
        part_a[zone] = {"day 0": float(np.nanmean(base))}
        for window in list(WINDOWS)[1:]:
            diff = table[f"A | {window} | {zone}"].to_numpy(float) - base
            part_a[zone][window] = {"difference": float(np.nanmean(diff)),
                                    "ci95": month_bootstrap(diff, months)}
    base = table["B | day 0"].to_numpy(float)
    part_b = {"thresholds": best, "day 0": float(np.nanmean(base))}
    for window in ("t±1", "t±2"):
        diff = table[f"B | {window}"].to_numpy(float) - base
        part_b[window] = {"iou": float(np.nanmean(table[f"B | {window}"])),
                          "difference": float(np.nanmean(diff)),
                          "ci95": month_bootstrap(diff, months)}
    summary["A_own_threshold"][name] = {"frames": len(table), **part_a}
    summary["B_thresholds_from_validation"][name] = part_b
pd.DataFrame(rows).to_csv(args.out / "per_frame.csv", index=False)

# C: day-to-day consistency of NSSC labels and of the model on consecutive days.
howard = derotate._rate_table()
rigid = (howard[0], np.full_like(howard[1], CARRINGTON_SYNODIC))
samples = pd.read_parquet(LABEL_SETS["nssc"] / "samples.parquet")
samples = samples[samples["split"].isin(["train", "validation", "test"])].copy()
samples["t"] = pd.to_datetime(samples["time"], utc=True)
samples = samples.sort_values("t").reset_index(drop=True)
samples["day"] = samples["t"].dt.floor("D")
consecutive = [i for i in range(1, len(samples))
               if (samples["day"][i] - samples["day"][i - 1]).days == 1]
splits = {s: dataset("nssc", s) for s in ("train", "validation", "test")}
position = {s: dict(zip(d.sample_ids, range(len(d)))) for s, d in splits.items()}
inner = r <= 0.9
out = features.index(OUTPUT["nssc"])
threshold = run.thresholds[OUTPUT["nssc"]]
consistency = {f"{who}, {mode}": [] for who in ("labels", "model")
               for mode in ("Howard", "rigid", "no rotation")}
for i in rng.choice(consecutive, min(args.pairs, len(consecutive)), replace=False):
    a, b = samples.iloc[i - 1], samples.iloc[i]
    ids = [f"daily_{d:%Y_%m_%d}" for d in (a["day"], b["day"])]
    if not all(s in meta["sample_ids"] for s in ids):
        continue
    label_a = splits[a["split"]][position[a["split"]][a["sample_id"]]]["target"][0].numpy()
    label_b = splits[b["split"]][position[b["split"]][b["sample_id"]]]["target"][0].numpy() >= 0.5
    model_a = probs[meta["sample_ids"].index(ids[0]), out].astype(np.float32) / 255
    model_b = probs[meta["sample_ids"].index(ids[1]), out] >= threshold * 255
    for mode in ("Howard", "rigid", "no rotation"):
        derotate._rate_table = (lambda t=(rigid if mode == "rigid" else howard): t)
        w = carry(view((x, y), b["t"]), disk, b["t"] if mode == "no rotation" else a["t"])
        consistency[f"labels, {mode}"].append(
            iou(label_b, np.nan_to_num(remap(label_a.astype(np.float32), w, np.nan)) >= 0.5, inner))
        consistency[f"model, {mode}"].append(
            iou(model_b, np.nan_to_num(remap(model_a, w, np.nan)) >= threshold, inner))
summary["C_day_to_day"] = {k: {"median": float(np.nanmedian(v)), "mean": float(np.nanmean(v)),
                               "pairs": int(np.isfinite(v).sum())}
                           for k, v in consistency.items()}
(args.out / "summary.json").write_text(json.dumps(summary, indent=2))

for name in LABEL_SETS:
    a = summary["A_own_threshold"][name]
    print(f"\n=== {name} test frames ({a['frames']}), output {OUTPUT[name]}")
    print("A. own threshold; difference from the single nearest day [95% month bootstrap]")
    for zone in ZONES:
        print(f"  {zone:38s} day 0 {a[zone]['day 0']:.3f}" + "".join(
            f" | {w} {a[zone][w]['difference']:+.3f} [{a[zone][w]['ci95'][0]:+.3f}, "
            f"{a[zone][w]['ci95'][1]:+.3f}]" for w in list(WINDOWS)[1:]))
    b = summary["B_thresholds_from_validation"][name]
    print(f"B. thresholds from validation {b['thresholds']}: day 0 {b['day 0']:.3f}" + "".join(
        f" | {w} {b[w]['iou']:.3f} ({b[w]['difference']:+.4f} [{b[w]['ci95'][0]:+.4f}, "
        f"{b[w]['ci95'][1]:+.4f}])" for w in ("t±1", "t±2")))
print("\nC. day-to-day agreement on consecutive NSSC days (IoU, r <= 0.9)")
for k, v in summary["C_day_to_day"].items():
    print(f"  {k:22s} median {v['median']:.3f}  mean {v['mean']:.3f}  ({v['pairs']} pairs)")
print(f"\nwrote {args.out}/per_frame.csv, summary.json")
