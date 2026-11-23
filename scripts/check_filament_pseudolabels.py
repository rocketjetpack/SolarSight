"""How good would filament pseudo-labels on SCSS-Net frames be?

For every SCSS-Net frame with a held-out MAGFiLO observation (validation or test split, so
unseen by the filament models) within --max-gap hours: rotate the MAGFiLO annotators'
polygons (already aligned to AIA) from the GONG time to the SCSS frame's time with the Sun's
differential rotation (Howard model, synodic, sunpy), rasterise them on the 1024 px grid, and
compare with the filament ensemble's prediction on the SCSS frame. As a reference, the same
ensemble is scored against the unrotated polygons on the MAGFiLO observation's own AIA frame.
The difference isolates what the time gap and rotation cost.

Scores: boundary-tolerant precision, recall and F1 (2 px at 1024 = 4.8"), and IoU, within the
disk and 70 deg of the central meridian, against the pixels marked by at least half of the
annotators. Polygons with any vertex rotated behind the limb are dropped.

    python scripts/check_filament_pseudolabels.py
"""

import argparse
import json
from pathlib import Path

import astropy.units as u
import cv2
import numpy as np
import pandas as pd
import torch
from sunpy.coordinates import sun
from sunpy.sun.models import differential_rotation

from solarsight.analysis.diagnostics import load_run
from solarsight.config import DataConfig
from solarsight.data.dataset import ScssNetDataset
from solarsight.models.filaments import FilamentObservation
from solarsight.preprocessing.geometry import central_meridian_distance, radius_grid
from solarsight.preprocessing.labels import rasterize

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--runs", nargs="+", default=["runs/filament_unet_scratch_1024",
                                                   "runs/filament_1024_lr5e4_s43",
                                                   "runs/filament_1024_lr5e4_s44"])
parser.add_argument("--scss-cache", type=Path, default=Path("data/processed/scss_net_v2"))
parser.add_argument("--magfilo-cache", type=Path, default=Path("data/processed/magfilo_v1"))
parser.add_argument("--annotations", type=Path, default=Path("data/annotations/filaments/magfilo"))
parser.add_argument("--max-gap", type=float, default=12.0, help="hours")
parser.add_argument("--out", type=Path, default=Path("outputs/analysis/filament_pseudolabels"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
runs = [load_run(r, device=device) for r in args.runs]
size = runs[0].data_config.image_size
thr = float(np.mean([r.thresholds["filament"] for r in runs]))
tol = 2 if size == 1024 else 1
kernel = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)


def b0_deg(t) -> float:
    return float(sun.B0(pd.Timestamp(t).to_pydatetime()).to_value("deg"))


def rotate(poly: np.ndarray, b0_from: float, b0_to: float, hours: float):
    """Disk-normalised polygon (x west, y south) at one time -> at another; None if any vertex
    ends up behind the limb or starts off the disk."""
    x, y = poly[:, 0], -poly[:, 1]
    z2 = 1 - x**2 - y**2
    if np.any(z2 < 0):
        return None
    z = np.sqrt(z2)
    b = np.radians(b0_from)
    lat = np.arcsin(np.clip(y * np.cos(b) + z * np.sin(b), -1, 1))
    lon = np.arctan2(x, z * np.cos(b) - y * np.sin(b))
    dlon = differential_rotation(hours * u.hour, np.degrees(lat) * u.deg, model="howard",
                                 frame_time="synodic").to_value("rad")
    lon = lon + dlon
    b = np.radians(b0_to)
    X = np.cos(lat) * np.sin(lon)
    Y = np.sin(lat) * np.cos(b) - np.cos(lat) * np.cos(lon) * np.sin(b)
    Z = np.sin(lat) * np.sin(b) + np.cos(lat) * np.cos(lon) * np.cos(b)
    if np.any(Z <= 0):
        return None
    return np.column_stack([X, -Y])


def label_mask(obs: FilamentObservation, b0_from, b0_to, hours) -> np.ndarray:
    votes = []
    for inst in obs.instances:
        if inst.empty:
            continue
        polys = [rotate(np.array(f.polygon), b0_from, b0_to, hours) for f in inst.filaments]
        votes.append(rasterize([p.tolist() for p in polys if p is not None], size))
    return np.mean(votes, axis=0) >= 0.5 if votes else np.zeros((size, size), bool)


@torch.no_grad()
def ensemble(dataset: ScssNetDataset, position: int) -> np.ndarray:
    image = dataset[position]["image"][None].to(device)
    probs = []
    for r in runs:
        r.model.eval()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            probs.append(torch.sigmoid(r.model(image).float())[0, 0].cpu().numpy())
    return np.mean(probs, axis=0)


def scores(pred: np.ndarray, label: np.ndarray, region: np.ndarray) -> dict:
    p, t = pred & region, label & region
    near_t = cv2.dilate(t.astype(np.uint8), kernel).astype(bool)
    near_p = cv2.dilate(p.astype(np.uint8), kernel).astype(bool)
    rp = (p & near_t).sum() / p.sum() if p.sum() else np.nan
    rr = (t & near_p).sum() / t.sum() if t.sum() else np.nan
    f1 = 2 * rp * rr / (rp + rr) if (rp + rr) > 0 else 0.0
    union = (p | t).sum()
    return {"precision": float(rp), "recall": float(rr), "f1": float(f1),
            "iou": float((p & t).sum() / union) if union else np.nan,
            "label_px": int(t.sum()), "pred_px": int(p.sum())}


base = DataConfig.model_validate(json.loads(runs[0].data_config.model_dump_json()))
cfg = base.model_copy(update={"features": ["coronal_hole"], "label_max_cmd_deg": {}})
scss = pd.read_parquet(args.scss_cache / "samples.parquet")
scss = scss[scss.split.isin(["train", "validation", "test"])]
mag = pd.read_parquet(args.magfilo_cache / "samples.parquet")
mag = mag[mag.has_filament & ~mag.negative_filament & mag.split.isin(["validation", "test"])]
scss_ds = {sp: ScssNetDataset(args.scss_cache, sp, cfg) for sp in ("train", "validation", "test")}
mag_cfg = base.model_copy(update={"label_max_cmd_deg": {}})
mag_ds = {sp: ScssNetDataset(args.magfilo_cache, sp, mag_cfg) for sp in ("validation", "test")}
st = pd.to_datetime(scss.time, utc=True)
mt = pd.to_datetime(mag.time, utc=True)

rows = []
for i, srow in enumerate(scss.itertuples()):
    gaps = (mt - st.iloc[i]).abs().dt.total_seconds() / 3600
    j = int(np.argmin(gaps.to_numpy()))
    if gaps.iloc[j] > args.max_gap:
        continue
    mrow = mag.iloc[j]
    obs = FilamentObservation.model_validate_json(
        (args.annotations / f"{Path(mrow.label_file).stem}.json").read_text())
    t_s, t_g = st.iloc[i], mt.iloc[j]
    hours = (t_s - t_g).total_seconds() / 3600
    b_s, b_g = b0_deg(t_s), b0_deg(t_g)
    region_s = (radius_grid(size) <= 1.0) & (central_meridian_distance(size, b_s) <= 70)
    region_g = (radius_grid(size) <= 1.0) & (central_meridian_distance(size, b_g) <= 70)
    ds = scss_ds[srow.split]
    p_s = ensemble(ds, int(np.flatnonzero(ds.indices == srow.Index)[0])) >= thr
    mds = mag_ds[mrow.split]
    p_g = ensemble(mds, int(np.flatnonzero(mds.indices == mrow.name)[0])) >= thr
    on_scss = scores(p_s, label_mask(obs, b_g, b_s, hours), region_s)
    own = scores(p_g, label_mask(obs, b_g, b_g, 0.0), region_g)
    rows.append({"scss_sample": srow.sample_id, "magfilo_sample": mrow.sample_id,
                 "gap_hours": round(hours, 2), **{f"scss_{k}": v for k, v in on_scss.items()},
                 **{f"own_{k}": v for k, v in own.items()}})
    print(f"{srow.sample_id} <- {mrow.sample_id} ({hours:+.1f} h): F1 on SCSS frame "
          f"{on_scss['f1']:.3f}, on own frame {own['f1']:.3f}", flush=True)

t = pd.DataFrame(rows)
t.to_csv(args.out / "pairs.csv", index=False)
t["gap_bin"] = pd.cut(t.gap_hours.abs(), [0, 3, 6, 12], labels=["<=3 h", "3-6 h", "6-12 h"])
summary = {"runs": args.runs, "threshold": thr, "tolerance_px": tol, "pairs": int(len(t)),
           "by_gap": {str(b): {"pairs": int(len(g)),
                               "f1_scss_frame": float(g.scss_f1.mean()),
                               "f1_own_frame": float(g.own_f1.mean()),
                               "precision_scss": float(g.scss_precision.mean()),
                               "recall_scss": float(g.scss_recall.mean())}
                      for b, g in t.groupby("gap_bin", observed=True)},
           "all": {"f1_scss_frame": float(t.scss_f1.mean()),
                   "f1_own_frame": float(t.own_f1.mean())}}
(args.out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
