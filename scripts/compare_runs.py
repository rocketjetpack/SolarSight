"""Compare training runs in the terminal.

    python scripts/compare_runs.py                  # summary table of all runs
    python scripts/compare_runs.py unet_7ch_imagenet --detail   # one run in full

Runs are ranked by validation mean IoU (the selection metric); test numbers are
shown for reference and shouldn't be used to pick a model. Each run is scored on its own
test set: an SCSS-Net run's CH column and an NSSC run's are on different labels. To score
runs on both label sets, use scripts/cross_evaluate.py.
"""

import argparse
import json
import math
from pathlib import Path

import yaml

FEATURES = {"coronal_hole": "CH", "coronal_hole_nssc": "CHn", "active_region": "AR"}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("runs", nargs="*", help="run names (default: all)")
parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
parser.add_argument("--detail", action="store_true", help="print every section of metrics.json")
args = parser.parse_args()


def fmt(value, digits=3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "  -  "
    return f"{value:.{digits}f}"


def mean(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    return sum(values) / len(values) if values else float("nan")


dirs = [args.runs_dir / r for r in args.runs] if args.runs else sorted(args.runs_dir.glob("*"))
rows = []
for run in dirs:
    metrics_path, config_path = run / "metrics.json", run / "config.yaml"
    if not metrics_path.exists() or not config_path.exists():
        continue
    metrics = json.loads(metrics_path.read_text())
    config = yaml.safe_load(config_path.read_text())
    features = metrics["features"]
    val = metrics["validation"]["chosen"]
    test = metrics["test"]["chosen"]
    rows.append({
        "run": run.name,
        "encoder": f"{config['model']['encoder_name']}"
                   f"{'' if config['model']['encoder_weights'] else ' (scratch)'}",
        "channels": ",".join(map(str, config["data"]["use_wavelengths"] or ["all"])),
        "size": config["data"]["image_size"],
        "epochs": f"{metrics['best_epoch']}/{metrics['epochs_run']}",
        "val": mean(val["disk"][f]["iou"] for f in features),
        **{f"val_{FEATURES.get(f, f)}": val["disk"][f]["iou"] for f in features},
        **{f"test_{FEATURES.get(f, f)}": test["disk"][f]["iou"] for f in features},
        **{f"testc_{FEATURES.get(f, f)}": test["central"][f]["iou"] for f in features},
        **{f"dice_{FEATURES.get(f, f)}": test["disk"][f]["dice"] for f in features},
        "metrics": metrics,
    })

if not rows:
    raise SystemExit(f"No finished runs (with metrics.json) under {args.runs_dir}")

rows.sort(key=lambda r: -r["val"] if not math.isnan(r["val"]) else math.inf)
columns = [
    ("run", "run", 28), ("encoder", "encoder", 20), ("channels", "channels", 22),
    ("size", "px", 5), ("epochs", "best/ran", 8), ("val", "val mIoU", 8),
    ("val_CH", "val CH", 7), ("val_CHn", "val CHn", 7), ("val_AR", "val AR", 7),
    ("test_CH", "test CH", 8), ("test_CHn", "test CHn", 8), ("test_AR", "test AR", 8),
    ("testc_CH", "ctr CH", 7), ("testc_AR", "ctr AR", 7),
    ("dice_CH", "Dice CH", 8), ("dice_AR", "Dice AR", 8),
]
print("IoU = overlap/union, mean over images, on the disk (ctr = central disk, mu > 0.4),")
print("at thresholds chosen on validation. Ranked by validation mean IoU.\n")
print("  ".join(title.ljust(width) for _, title, width in columns))
print("  ".join("-" * width for _, _, width in columns))
for row in rows:
    cells = []
    for key, _, width in columns:
        value = row.get(key)
        text = fmt(value) if isinstance(value, float) else str(value if value is not None else "-")
        cells.append(text[:width].ljust(width))
    print("  ".join(cells))

if args.detail:
    for row in rows:
        m = row["metrics"]
        print(f"\n=== {row['run']} ===")
        print("thresholds chosen on validation:", m["thresholds_chosen_on_validation"])
        for split in ("validation", "test"):
            for region in ("disk", "central"):
                print(f"\n{split} / {region} (chosen thresholds)")
                print("  feature         images  IoU    Dice   IoU(pool) prec   recall area-ratio")
                for feature, s in m[split]["chosen"][region].items():
                    print(f"  {feature:<15} {s['images']:>6}  {fmt(s['iou'])}  {fmt(s['dice'])}  "
                          f"{fmt(s['iou_pooled'])}     {fmt(s['precision'])}  {fmt(s['recall'])}  "
                          f"{fmt(s['area_ratio'])}")
        print("\ntest IoU by year:")
        for year, by_feature in m["test_by_year"].items():
            print(f"  {year}: " + "  ".join(
                f"{FEATURES.get(f, f)} {fmt(v['iou'])} (n={v['images']})"
                for f, v in by_feature.items()))
        print("\ntest channel ablation (disk IoU):")
        for name, entry in m["test_channel_ablation"].items():
            print(f"  {name:<16} " + "  ".join(f"{FEATURES.get(f, f)} {fmt(v['iou'])}"
                                             for f, v in entry["disk"].items()))
