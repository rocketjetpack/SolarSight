"""Do coronal-hole models mistake filament channels for holes, and does a filament veto help?

Filaments were added to the project to cut false coronal-hole detections on filament channels
(ProjectReport §12.1-12.2: a quarter of the CH model's disputed area touches filaments and is
magnetically balanced). This asks, on the test frames of each CH label set:

1. Does training with filaments change how often a CH model calls filament channels CH?
   For each CH model, its detections (connected components >= 20 px at 512) are "matched"
   (overlap a labelled CH) or "disputed". The headline number is the share of the model's
   predicted CH area that is disputed AND touches a filament: false detections on filaments.
   Models compared: CH specialists (no filament training), the two-output SCSS+NSSC model,
   the general model (trained with filaments) and the general model with equal output weights.
2. Does a veto help? Remove every CH component that touches (or lies within 3 px of) a
   filament, then score the CH mask against the labels again. Markers: a fixed filament
   ensemble (the same for every CH model) and, for general models, their own filament output.

The filament marker is a model prediction, not a label: MAGFiLO frames have no CH labels and
CH frames have no filament labels. Everything is restricted to the disk within 70 deg of the
central meridian, where the filament models' labels exist; scores therefore differ from
metrics.json (whole disk), and only the differences between models and before/after a veto
are meant to be read.

    python scripts/check_ch_filament_confusion.py
Writes outputs/analysis/ch_filament_confusion/{per_model.csv, summary.json}.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from astropy.time import Time
from sunpy.coordinates import sun
from torch.utils.data import DataLoader

from solarsight.analysis.diagnostics import load_run
from solarsight.data.dataset import ScssNetDataset
from solarsight.models.unet import input_memory_format
from solarsight.preprocessing.geometry import central_meridian_distance, radius_grid

SEEDS = (42, 43, 44, 45, 46)
CONVENTIONS = {
    # convention: (cache, {arm: [(run, CH output name), ...]})
    "scss": ("data/processed/scss_net_v2", {
        "CH specialist (SCSS)": [("all7_ch" if s == 42 else f"all7_ch_s{s}", "coronal_hole")
                                 for s in SEEDS],
        "two-output (SCSS+NSSC)": [(f"scss_nssc_heads_s{s}", "coronal_hole") for s in SEEDS],
        "general": [(f"general_s{s}", "coronal_hole") for s in SEEDS],
        "general, equal weights": [(f"general_eq_s{s}", "coronal_hole") for s in (42, 43)],
    }),
    "nssc": ("data/processed/nssc_v2", {
        "CH specialist (NSSC)": [(f"nssc_ch_v2_s{s}", "coronal_hole") for s in SEEDS],
        "two-output (SCSS+NSSC)": [(f"scss_nssc_heads_s{s}", "coronal_hole_nssc") for s in SEEDS],
        "general": [(f"general_s{s}", "coronal_hole_nssc") for s in SEEDS],
        "general, equal weights": [(f"general_eq_s{s}", "coronal_hole_nssc") for s in (42, 43)],
    }),
}
MARKERS = {
    "tolerant-Dice filament ensemble": [f"filament_512_tdice_s{s}" for s in (42, 43, 44)],
    "Dice filament ensemble": [f"filament_512_lr5e4_s{s}" for s in (42, 43, 44)],
}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--split", default="test")
parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
parser.add_argument("--out", type=Path, default=Path("outputs/analysis/ch_filament_confusion"))
parser.add_argument("--min-area", type=int, default=20, help="component size floor (px at 512)")
parser.add_argument("--num-workers", type=int, default=8)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
names = sorted({run for _, arms in CONVENTIONS.values() for runs in arms.values()
                for run, _ in runs} | {r for runs in MARKERS.values() for r in runs})
runs = {name: load_run(args.runs_dir / name, device=device) for name in names}
reference = runs["general_s42"].data_config
input_keys = ("image_size", "input_max_radius", "fill_value", "geometry_channel",
              "availability_planes", "use_wavelengths")
for name, run in runs.items():
    if any(getattr(run.data_config, k) != getattr(reference, k) for k in input_keys):
        raise ValueError(f"{name}: inputs differ from general_s42's")
size = reference.image_size
disk = radius_grid(size) <= 1.0
marker_thresholds = {m: float(np.mean([runs[r].thresholds["filament"] for r in rs]))
                     for m, rs in MARKERS.items()}
near_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))  # within 3 px


@torch.no_grad()
def probabilities(run, image: torch.Tensor, outputs: list[str]) -> dict[str, np.ndarray]:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = run.model(image.to(memory_format=input_memory_format(run.model)))
    p = torch.sigmoid(logits.float()).cpu().numpy()
    features = list(run.data_config.features)
    return {o: p[:, features.index(o)] for o in outputs}


def veto(pred: np.ndarray, marker: np.ndarray) -> np.ndarray:
    """Drop every 8-connected component of ``pred`` that overlaps ``marker``."""
    n, comp = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
    hit = np.unique(comp[marker & pred])
    return pred & ~np.isin(comp, hit[hit > 0])


rows = []
for convention, (cache, arms) in CONVENTIONS.items():
    config = reference.model_copy(update={
        "cache": Path(cache), "features": ["coronal_hole"], "extra_caches": [],
        "label_max_cmd_deg": {}})
    dataset = ScssNetDataset(cache, args.split, config)
    samples = dataset.reader.samples.iloc[dataset.indices]
    times = pd.to_datetime(samples["time"], utc=True).dt.tz_convert(None)
    b0 = np.asarray(sun.B0(Time(times.to_numpy(), scale="utc")).to_value("deg")).reshape(-1)
    ch_models = [(arm, run, output) for arm, members in arms.items() for run, output in members]
    stats = {(run, output): [] for _, run, output in ch_models}
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=args.num_workers)
    position = 0
    for batch in loader:
        image = batch["image"].to(device)
        target = batch["target"][:, 0].numpy() >= 0.5
        mask = batch["loss_mask"][:, 0].numpy() > 0
        markers = {m: np.mean([probabilities(runs[r], image, ["filament"])["filament"]
                               for r in rs], axis=0) >= marker_thresholds[m]
                   for m, rs in MARKERS.items()}
        ch_probs, own = {}, {}
        for _, run, output in ch_models:
            outputs = [output] + (["filament"] if "filament" in runs[run].data_config.features
                                  else [])
            p = probabilities(runs[run], image, outputs)
            ch_probs[(run, output)] = p[output] >= runs[run].thresholds[output]
            if "filament" in p:
                own[run] = p["filament"] >= runs[run].thresholds["filament"]
        for n in range(image.shape[0]):
            k = position + n
            region = disk & (central_meridian_distance(size, float(b0[k])) <= 70)
            valid = mask[n] & region
            if not valid.any():
                continue  # no CH label for this frame
            label = target[n] & valid
            sample_markers = {m: markers[m][n] & region for m in markers}
            for _, run, output in ch_models:
                pred = ch_probs[(run, output)][n] & valid
                record = {"label": label.sum(), "pred": pred.sum(), "inter": (pred & label).sum()}
                count, comp = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
                fil = sample_markers["tolerant-Dice filament ensemble"]
                for name in ("disputed", "disputed_touching", "matched", "matched_touching"):
                    record[f"{name}_n"] = record[f"{name}_px"] = 0
                for c in range(1, count):
                    m = comp == c
                    area = int(m.sum())
                    if area < args.min_area:
                        continue
                    kind = "matched" if (m & label).any() else "disputed"
                    record[f"{kind}_n"] += 1
                    record[f"{kind}_px"] += area
                    if (m & fil).any():
                        record[f"{kind}_touching_n"] += 1
                        record[f"{kind}_touching_px"] += area
                candidates = dict(sample_markers)
                if run in own:
                    candidates["own filament output"] = own[run][n] & region
                for marker_name, marker in candidates.items():
                    near = cv2.dilate(marker.astype(np.uint8), near_kernel).astype(bool)
                    for rule, zone in (("touch", marker), ("within 3 px", near)):
                        kept = veto(pred, zone)
                        record[f"veto|{marker_name}|{rule}|pred"] = kept.sum()
                        record[f"veto|{marker_name}|{rule}|inter"] = (kept & label).sum()
                stats[(run, output)].append(record)
        position += image.shape[0]

    def iou(inter, label, pred):
        union = label + pred - inter
        keep = union > 0
        return float(np.mean(inter[keep] / union[keep]))

    for arm, run, output in ch_models:
        t = pd.DataFrame(stats[(run, output)])
        row = {"convention": convention, "arm": arm, "run": run, "output": output,
               "images": len(t), "iou": iou(t.inter, t.label, t.pred),
               "precision": t.inter.sum() / max(t.pred.sum(), 1),
               "recall": t.inter.sum() / max(t.label.sum(), 1)}
        total = t.pred.sum()
        row["false_on_filaments_share"] = t.disputed_touching_px.sum() / max(total, 1)
        row["disputed_share"] = t.disputed_px.sum() / max(total, 1)
        row["true_touching_share"] = t.matched_touching_px.sum() / max(total, 1)
        row["false_on_filaments_per_100_frames"] = 100 * t.disputed_touching_n.sum() / len(t)
        row["disputed_touching_of_disputed"] = (t.disputed_touching_px.sum()
                                                / max(t.disputed_px.sum(), 1))
        for column in [c for c in t.columns if c.startswith("veto|") and c.endswith("|pred")]:
            key = column[: -len("|pred")]
            inter, pred = t[f"{key}|inter"], t[column]
            row[f"{key}|delta_iou"] = iou(inter, t.label, pred) - row["iou"]
            row[f"{key}|delta_precision"] = inter.sum() / max(pred.sum(), 1) - row["precision"]
            row[f"{key}|delta_recall"] = inter.sum() / max(t.label.sum(), 1) - row["recall"]
        rows.append(row)
        print(f"{convention} {run:22s} IoU {row['iou']:.3f}  false-on-filament share "
              f"{row['false_on_filaments_share']:.3%}  veto(tdice, touch) dIoU "
              f"{row['veto|tolerant-Dice filament ensemble|touch|delta_iou']:+.4f}", flush=True)

table = pd.DataFrame(rows)
args.out.mkdir(parents=True, exist_ok=True)
table.to_csv(args.out / "per_model.csv", index=False)
numeric = [c for c in table.columns if c not in ("convention", "arm", "run", "output")]
summary = {"split": args.split, "marker_thresholds": marker_thresholds,
           "min_area_px": args.min_area, "arms": {}}
for (convention, arm), group in table.groupby(["convention", "arm"], sort=False):
    summary["arms"][f"{convention} | {arm}"] = {
        c: {"mean": float(group[c].mean()), "sd": float(group[c].std(ddof=1)) if len(group) > 1
            else None} for c in numeric}
(args.out / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"wrote {args.out}/per_model.csv and summary.json")
