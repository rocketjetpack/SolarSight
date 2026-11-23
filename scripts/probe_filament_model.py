"""What does the filament model respond to? Three experiments on the MAGFiLO test split.

Model: the mean-probability ensemble of the three 1024 px filament runs (threshold: the mean
of their chosen thresholds). Scores are boundary-tolerant (2 px at 1024), micro-aggregated over
frames, inside each frame's loss region (disk, 70 deg of the central meridian), against pixels
marked by at least half of the annotators: the same rules as training.

1. Channel ablation. Drop one AIA channel (image -> fill value, availability plane -> 0, as in
   training, where each channel was dropped with probability 0.3, so this is in-distribution),
   or keep only one. Which wavelengths carry the filament?
2. Skill by latitude. Tolerant precision and recall per 15 deg band of |heliographic latitude|
   (label pixels for recall, predicted pixels for precision). Can the model be trusted near
   the poles (polar-crown filaments)?
3. Synthetic probes. In quiet-Sun places of test frames, imprint shapes carrying the per-channel
   contrast that labelled filaments have in these frames (mean inside the label minus mean in a
   ring 3-6 px outside, normalised units, pixel-weighted over all test frames), scaled by
   0-2x, and read the model's mean probability inside the shape:
   - ribbon: a gently curved band (length 120 px, width 4, 8 or 16 px), soft 1 px edges;
   - blob: a disk of the same area as each ribbon;
   - square: a 120 px dark square; probability on its 6 px boundary band vs its interior
     (an edge detector would fire on the band);
   - ribbon (8 px) with the contrast in one channel only, for each channel.
   Places: |CMD| <= 50 deg, r <= 0.8, no label or baseline prediction within 40 px. These
   are additions to real frames; a probe is a question to the model, not a solar feature.

Writes outputs/analysis/filament_model_probes/{summary.json,probes.csv,examples/}.

    python scripts/probe_filament_model.py
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sunpy.coordinates import sun

from solarsight.analysis.diagnostics import ensemble, load_run
from solarsight.data.dataset import ScssNetDataset
from solarsight.preprocessing.geometry import canonical_center, canonical_radius

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--runs", nargs="+", default=["runs/filament_unet_scratch_1024",
                                                   "runs/filament_1024_lr5e4_s43",
                                                   "runs/filament_1024_lr5e4_s44"])
parser.add_argument("--split", default="test")
parser.add_argument("--probe-frames", type=int, default=12)
parser.add_argument("--places", type=int, default=3)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--out", type=Path, default=Path("outputs/analysis/filament_model_probes"))
args = parser.parse_args()
(args.out / "examples").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

device = "cuda" if torch.cuda.is_available() else "cpu"
runs = [load_run(r, device=device) for r in args.runs]
model, thresholds = ensemble(runs)
model.eval()
thr = thresholds["filament"]
cfg = runs[0].data_config
size = cfg.image_size
TOL = 2 if size == 1024 else 1
kernel = np.ones((2 * TOL + 1, 2 * TOL + 1), np.uint8)
ds = ScssNetDataset(cfg.cache, args.split, cfg)
WAVES = [int(w) for w in ds.reader.wavelengths]
NC = len(WAVES)

# --- load the split once (float16 inputs) -------------------------------------------------
loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=8)
images = torch.empty((len(ds), 2 * NC + 1, size, size), dtype=torch.float16)
labels = np.zeros((len(ds), size, size), bool)
regions = np.zeros((len(ds), size, size), bool)
available, sample_ids = np.zeros((len(ds), NC), bool), []
for i, it in enumerate(loader):
    images[i] = it["image"][0].half()
    labels[i] = it["target"][0, 0].numpy() >= 0.5
    regions[i] = it["loss_mask"][0, 0].numpy() > 0
    available[i] = it["available"][0].numpy()
    sample_ids.append(it["sample_id"][0])
print(f"{len(ds)} {args.split} frames, inputs {tuple(images.shape)}", flush=True)


@torch.no_grad()
def probabilities(x: torch.Tensor, transform=None) -> np.ndarray:
    out = []
    for i in range(0, len(x), args.batch_size):
        batch = x[i:i + args.batch_size].to(device).float()
        if transform is not None:
            batch = transform(batch)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(batch)
        out.append(torch.sigmoid(logits.float())[:, 0].cpu().numpy())
    return np.concatenate(out)


def counts(pred: np.ndarray, label: np.ndarray, region: np.ndarray) -> np.ndarray:
    p, t = pred & region, label & region
    near_t = cv2.dilate(t.astype(np.uint8), kernel).astype(bool)
    near_p = cv2.dilate(p.astype(np.uint8), kernel).astype(bool)
    return np.array([(p & near_t).sum(), p.sum(), (t & near_p).sum(), t.sum()], np.float64)


def f1(c: np.ndarray) -> dict:
    precision = c[0] / c[1] if c[1] else np.nan
    recall = c[2] / c[3] if c[3] else np.nan
    return {"precision": float(precision), "recall": float(recall),
            "f1": float(2 * precision * recall / (precision + recall))
            if precision + recall > 0 else 0.0}


def score(transform) -> dict:
    probs = probabilities(images, transform)
    total = sum(counts(p >= thr, t, r) for p, t, r in zip(probs, labels, regions))
    return f1(total)


# --- 1. channel ablation ------------------------------------------------------------------
base_probs = probabilities(images)
ablation = {"all channels": f1(sum(counts(p >= thr, t, r)
                                   for p, t, r in zip(base_probs, labels, regions)))}
print("baseline", ablation["all channels"], flush=True)
def dropping(channels):
    def transform(batch):
        for c in channels:
            batch[:, c] = cfg.fill_value
            batch[:, NC + 1 + c] = 0.0
        return batch
    return transform


for c, w in enumerate(WAVES):
    ablation[f"drop {w}"] = score(dropping([c]))
    ablation[f"only {w}"] = score(dropping([k for k in range(NC) if k != c]))
    print(w, "drop", ablation[f"drop {w}"]["f1"], "only", ablation[f"only {w}"]["f1"], flush=True)

# --- 2. skill by latitude -----------------------------------------------------------------
c0, r0 = canonical_center(size), canonical_radius(size)
yy, xx = np.mgrid[0:size, 0:size]
X, Y = (xx - c0) / r0, -(yy - c0) / r0
Z = np.sqrt(np.clip(1 - X**2 - Y**2, 0, None))
bands = np.arange(0, 91, 15)
band_counts = np.zeros((len(bands) - 1, 4))
times = ds.reader.samples.iloc[ds.indices]["time"].to_numpy()
for k, (p, t, r) in enumerate(zip(base_probs, labels, regions)):
    b0 = np.radians(float(sun.B0(pd.Timestamp(times[k]).to_pydatetime()).to_value("deg")))
    lat = np.abs(np.degrees(np.arcsin(np.clip(Y * np.cos(b0) + Z * np.sin(b0), -1, 1))))
    pred = (p >= thr) & r
    lab = t & r
    near_t = cv2.dilate(lab.astype(np.uint8), kernel).astype(bool)
    near_p = cv2.dilate(pred.astype(np.uint8), kernel).astype(bool)
    idx = np.clip(np.digitize(lat, bands) - 1, 0, len(bands) - 2)
    for j in range(len(bands) - 1):
        m = idx == j
        band_counts[j] += [(pred & near_t & m).sum(), (pred & m).sum(),
                           (lab & near_p & m).sum(), (lab & m).sum()]
latitude = {f"{bands[j]}-{bands[j + 1]}": {**f1(band_counts[j]),
                                           "label_px": int(band_counts[j][3]),
                                           "pred_px": int(band_counts[j][1])}
            for j in range(len(bands) - 1)}
print("latitude", json.dumps(latitude), flush=True)

# --- 3. synthetic probes ------------------------------------------------------------------
inner, outer = np.ones((7, 7), np.uint8), np.ones((13, 13), np.uint8)
num, den = np.zeros(NC), np.zeros(NC)
for k, (t, r) in enumerate(zip(labels, regions)):
    lab = t & r
    if not lab.any():
        continue
    grown = cv2.dilate(t.astype(np.uint8), outer) > 0
    ring = grown & ~(cv2.dilate(t.astype(np.uint8), inner) > 0) & r & ~t
    img = images[k, :NC].float().numpy()
    avail = available[k]
    for c in range(NC):
        if avail[c] and ring.any():
            num[c] += (img[c][lab].mean() - img[c][ring].mean()) * lab.sum()
            den[c] += lab.sum()
contrast = num / np.maximum(den, 1)
print("filament contrast (normalised units):", dict(zip(WAVES, np.round(contrast, 3))), flush=True)


def ribbon(cx, cy, width, length=120, bend=300.0):
    """Soft mask of a band along a circular arc (radius `bend`) centred at (cx, cy)."""
    angle = rng.uniform(0, np.pi)
    ux, uy = np.cos(angle), np.sin(angle)
    ox, oy = cx - bend * uy, cy + bend * ux  # arc centre, perpendicular to the tangent
    d = np.hypot(xx - ox, yy - oy)
    along = np.arctan2(yy - oy, xx - ox) - np.arctan2(cy - oy, cx - ox)
    along = (along + np.pi) % (2 * np.pi) - np.pi
    inside_len = np.abs(along * bend) <= length / 2
    m = np.clip(width / 2 + 0.5 - np.abs(d - bend), 0, 1) * inside_len
    return m.astype(np.float32)


def blob(cx, cy, area):
    rad = np.sqrt(area / np.pi)
    return np.clip(rad + 0.5 - np.hypot(xx - cx, yy - cy), 0, 1).astype(np.float32)


def square(cx, cy, side=120):
    m = (np.abs(xx - cx) <= side / 2) & (np.abs(yy - cy) <= side / 2)
    return m.astype(np.float32)


places = []
order = rng.permutation([k for k in range(len(ds)) if labels[k].any()])[: args.probe_frames]
for k in order:
    b0 = np.radians(float(sun.B0(pd.Timestamp(times[k]).to_pydatetime()).to_value("deg")))
    lon = np.degrees(np.arctan2(X, Z * np.cos(b0) - Y * np.sin(b0)))
    busy = cv2.dilate(((base_probs[k] >= 0.1) | labels[k]).astype(np.uint8),
                      np.ones((81, 81), np.uint8)) > 0
    ok = (np.abs(lon) <= 50) & (np.hypot(X, Y) <= 0.8) & ~busy & regions[k]
    ys, xs = np.nonzero(ok)
    chosen = []
    for _ in range(500):
        if len(chosen) == args.places or not len(ys):
            break
        j = rng.integers(len(ys))
        cy, cx = int(ys[j]), int(xs[j])
        if all(np.hypot(cx - a, cy - b) > 200 for a, b in chosen):
            chosen.append((cx, cy))
    places += [(int(k), cx, cy) for cx, cy in chosen]
print(f"{len(places)} probe places in {len(order)} frames", flush=True)

variants = []
for w in (4, 8, 16):
    variants.append(("ribbon", w, None))
    variants.append(("blob", w, None))
variants.append(("square", 120, None))
for c in range(NC):
    variants.append(("ribbon", 8, c))
scales = [0.0, 0.5, 1.0, 1.5, 2.0]

rows, examples = [], []
for (k, cx, cy) in places:
    batch, meta = [], []
    for shape, w, only in variants:
        if shape == "ribbon":
            m = ribbon(cx, cy, w)
        elif shape == "blob":
            m = blob(cx, cy, ribbon(cx, cy, w).sum())
        else:
            m = square(cx, cy, w)
        delta = contrast if only is None else np.where(np.arange(NC) == only, contrast, 0.0)
        for s in scales:
            x = images[k].float().clone()
            add = torch.from_numpy(m[None] * (s * delta)[:, None, None].astype(np.float32))
            avail = torch.from_numpy(available[k].astype(np.float32))
            x[:NC] += add * avail[:, None, None]
            batch.append(x)
            meta.append((shape, w, only, s, m))
    probs = probabilities(torch.stack(batch))
    for p, (shape, w, only, s, m) in zip(probs, meta):
        core = m >= 0.99
        r = {"frame": sample_ids[k], "x": cx, "y": cy, "shape": shape, "size": w,
             "channel": "all" if only is None else WAVES[only], "scale": s,
             "mean_prob": float(p[core].mean()),
             "share_above_thr": float((p[core] >= thr).mean())}
        if shape == "square":
            band = core & ~(cv2.erode(core.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0)
            interior = cv2.erode(core.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            r["band_prob"], r["interior_prob"] = float(p[band].mean()), float(p[interior].mean())
        rows.append(r)
        if len(examples) < 8 and s == 1.0 and only is None and k == places[0][0]:
            examples.append((shape, w, p, m, k, cx, cy))

t = pd.DataFrame(rows)
t.to_csv(args.out / "probes.csv", index=False)
grouped = t.groupby(["shape", "size", "channel", "scale"]).agg(
    mean_prob=("mean_prob", "mean"), share_above_thr=("share_above_thr", "mean"),
    band_prob=("band_prob", "mean"), interior_prob=("interior_prob", "mean"),
    places=("mean_prob", "size")).reset_index()
print(grouped.to_string(), flush=True)

summary = {"runs": args.runs, "threshold": thr, "tolerance_px": TOL, "frames": len(ds),
           "channel_ablation": ablation, "latitude": latitude,
           "filament_contrast": dict(zip(map(str, WAVES), map(float, contrast))),
           "probes": grouped.replace({np.nan: None}).to_dict(orient="records"),
           "note": "ensemble of model predictions; probes are synthetic additions to real frames"}
(args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

c304 = WAVES.index(304)
for shape, w, p, m, k, cx, cy in examples:
    half = 100
    sl = (slice(max(cy - half, 0), cy + half), slice(max(cx - half, 0), cx + half))
    x = images[k, c304].float().numpy() + m * contrast[c304]
    left = (np.clip((x[sl] + 3) / 6, 0, 1) * 255).astype(np.uint8)
    right = (np.clip(p[sl], 0, 1) * 255).astype(np.uint8)
    pair = np.hstack([cv2.resize(left, (400, 400)), cv2.resize(right, (400, 400))])
    cv2.imwrite(str(args.out / "examples" / f"{shape}_{w}.png"), pair)
print("examples: 304 A with the probe (left), ensemble probability (right)")
