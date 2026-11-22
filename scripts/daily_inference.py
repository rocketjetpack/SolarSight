"""Run a trained U-Net on every date of the daily cache; store its probabilities.

Writes <cache>/predictions_<run>.npy: uint8 (N, features, S, S), probability x 255, in the
cache's sample order, plus <cache>/predictions_<run>.json (run, thresholds, features).
These are the model's predictions on unlabelled dates, not labels.

    python scripts/daily_inference.py --run runs/unet_7ch_scratch
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from solarsight.analysis.diagnostics import load_run, predict
from solarsight.data.dataset import ScssNetDataset

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, default=Path("data/processed/daily_v1"))
parser.add_argument("--run", type=Path, default=Path("runs/unet_7ch_scratch"))
parser.add_argument("--batch-size", type=int, default=16)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
run = load_run(args.run, device=device)
dataset = ScssNetDataset(args.cache, "daily", run.data_config)
n, size = len(dataset), run.data_config.image_size
features = list(run.data_config.features)
out = args.cache / f"predictions_{args.run.name}.npy"
probs = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8,
                                  shape=(n, len(features), size, size))
ids = []
for item in predict(run.model, dataset, device, batch_size=args.batch_size):
    probs[item["position"]] = np.rint(item["probabilities"] * 255).astype(np.uint8)
    ids.append(item["sample_id"])
    if len(ids) % 500 == 0:
        print(f"{len(ids)}/{n}", flush=True)
probs.flush()
meta = {"run": str(args.run), "epoch": run.epoch, "features": features,
        "thresholds": run.thresholds, "image_size": size, "sample_ids": ids,
        "note": "model predictions on unlabelled dates (not labels); bf16 autocast as in "
                "the run's evaluation"}
(args.cache / f"predictions_{args.run.name}.json").write_text(json.dumps(meta, indent=2))
print("wrote", out, n, "dates")
