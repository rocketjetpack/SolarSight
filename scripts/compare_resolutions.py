"""Compare runs trained at different resolutions on a common evaluation grid.

A run's metrics.json is computed at its own training size, so 512 and 1024 px runs are scored
against differently rasterised labels and their numbers are not directly comparable. This
evaluates every run at each requested grid size: probabilities from the model's own input size
are resampled to the grid (area averaging down, bilinear up), and the labels are rasterised at
the grid size. The boundary tolerance is given in arcseconds and converted to pixels per grid.
Each run's validation-chosen threshold (metrics.json) is used.

Run from the repository root:

    python scripts/compare_resolutions.py --runs filament_unet_scratch_v2 filament_unet_scratch_1024

Writes outputs/resolution_comparison/<split>.json and prints a table.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from solarsight.analysis.diagnostics import arcsec_per_pixel, load_run
from solarsight.config import DataConfig, load_config
from solarsight.data.dataset import ScssNetDataset
from solarsight.training.metrics import SegmentationMetrics

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--runs", nargs="+", required=True)
parser.add_argument("--grids", type=int, nargs="+", default=[512, 1024])
parser.add_argument("--split", default="test")
parser.add_argument("--tolerance-arcsec", type=float, default=4.8, help="1 px at 512")
parser.add_argument("--data-config", type=Path, default=Path("configs/data_filament.yaml"))
parser.add_argument("--out", type=Path, default=Path("outputs/resolution_comparison"))
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
base = load_config(args.data_config, DataConfig)


def resample(prob: np.ndarray, size: int) -> np.ndarray:
    if prob.shape[-1] == size:
        return prob
    interp = cv2.INTER_AREA if prob.shape[-1] > size else cv2.INTER_LINEAR
    return np.stack([cv2.resize(p, (size, size), interpolation=interp) for p in prob])


@torch.no_grad()
def probabilities(run, split):
    """Per sample, the model's probabilities at its own training size."""
    cfg = base.model_copy(update={"image_size": run.data_config.image_size})
    ds = ScssNetDataset(cfg.cache, split, cfg)
    run.model.eval()
    out = []
    for batch in DataLoader(ds, batch_size=8, num_workers=8):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = run.model(batch["image"].to(device))
        out += list(torch.sigmoid(logits.float()).cpu().numpy())
    return out


results = {}
for name in args.runs:
    run = load_run(f"runs/{name}", device=device)
    feature = run.data_config.features[0]
    threshold = run.thresholds[feature]
    probs = probabilities(run, args.split)
    results[name] = {"train_size": run.data_config.image_size, "threshold": threshold}
    for grid in args.grids:
        cfg = base.model_copy(update={"image_size": grid})
        ds = ScssNetDataset(cfg.cache, args.split, cfg)
        tol = max(1, round(args.tolerance_arcsec / arcsec_per_pixel(grid)))
        metrics = SegmentationMetrics([feature], [threshold], relaxed_tolerance_px=tol)
        for k in range(len(ds)):
            item = ds[k]
            p = torch.from_numpy(resample(probs[k], grid))[None]
            metrics.update(p, item["target"][None], item["loss_mask"][None], [item["sample_id"]],
                           [int(item["sample_id"][:4])])
        s = metrics.summary(threshold)[feature]
        results[name][f"grid_{grid}"] = {"tolerance_px": tol, **{
            k: s[k] for k in ("images", "iou", "relaxed_precision", "relaxed_recall",
                              "relaxed_f1", "relaxed_f1_pooled")}}
        print(f"{name} (trained {run.data_config.image_size}) on {grid} px, tol {tol} px: "
              f"IoU {s['iou']:.3f}  tolerant P {s['relaxed_precision']:.3f} "
              f"R {s['relaxed_recall']:.3f} F1 {s['relaxed_f1']:.3f} "
              f"(pooled {s['relaxed_f1_pooled']:.3f})", flush=True)

args.out.mkdir(parents=True, exist_ok=True)
(args.out / f"{args.split}.json").write_text(json.dumps(results, indent=2))
