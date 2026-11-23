"""Run a trained U-Net on every date of the daily cache; store its probabilities.

Writes <cache>/predictions_<name>.npy: uint8 (N, features, S, S), probability x 255, in the
cache's sample order, plus <cache>/predictions_<name>.json (runs, thresholds, features).
These are the model's predictions on unlabelled dates, not labels.

With several --run (same features and image size), the stored probability is the mean of the
runs' probabilities (one pass, all models per batch) and the threshold is the mean of their
chosen thresholds, as in scripts/check_filament_*.py; --name is then required.

    python scripts/daily_inference.py --run runs/unet_7ch_scratch
    python scripts/daily_inference.py --name filament_1024_ensemble --run \\
        runs/filament_unet_scratch_1024 runs/filament_1024_lr5e4_s43 runs/filament_1024_lr5e4_s44
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from solarsight.analysis.diagnostics import ensemble, load_run, predict
from solarsight.data.dataset import ScssNetDataset

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, default=Path("data/processed/daily_v1"))
parser.add_argument("--run", type=Path, nargs="+", default=[Path("runs/unet_7ch_scratch")])
parser.add_argument("--name", help="output name (default: the run's directory name)")
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--num-workers", type=int, default=8)
args = parser.parse_args()

if len(args.run) > 1 and not args.name:
    parser.error("--name is required with several --run")
name = args.name or args.run[0].name
device = "cuda" if torch.cuda.is_available() else "cpu"
runs = [load_run(r, device=device) for r in args.run]
run = runs[0]
features = list(run.data_config.features)
model, thresholds = ensemble(runs)
# Inference needs no labels: build the dataset with a feature the cache knows (the daily cache
# has no filament column), and without label-region masks; the model's outputs keep the run's
# own feature names.
import pandas as pd  # noqa: E402

known = set(pd.read_parquet(args.cache / "samples.parquet").columns)
dataset_features = [f for f in features if f"has_{f}" in known] or ["coronal_hole"]
dataset = ScssNetDataset(args.cache, "daily", run.data_config.model_copy(
    update={"features": dataset_features, "label_max_cmd_deg": {}}))
n, size = len(dataset), run.data_config.image_size
out = args.cache / f"predictions_{name}.npy"
probs = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8,
                                  shape=(n, len(features), size, size))
ids = []
for item in predict(model, dataset, device, batch_size=args.batch_size,
                    num_workers=args.num_workers):
    probs[item["position"]] = np.rint(item["probabilities"] * 255).astype(np.uint8)
    ids.append(item["sample_id"])
    if len(ids) % 500 == 0:
        print(f"{len(ids)}/{n}", flush=True)
probs.flush()
meta = {"run": str(args.run[0]) if len(runs) == 1 else [str(r) for r in args.run],
        "epoch": run.epoch if len(runs) == 1 else [r.epoch for r in runs],
        "ensemble": "mean probability" if len(runs) > 1 else None, "features": features,
        "thresholds": thresholds, "image_size": size, "sample_ids": ids,
        "note": "model predictions on unlabelled dates (not labels); bf16 autocast as in "
                "the run's evaluation"}
(args.cache / f"predictions_{name}.json").write_text(json.dumps(meta, indent=2))
print("wrote", out, n, "dates")
