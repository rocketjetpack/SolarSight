"""Export real activations of a trained U-Net for the interactive explainer page.

Run from the repository root (after scripts/diagnose_runs.py, which supplies the
per-image scores used to pick frames):

    python scripts/export_unet_explainer.py
    python scripts/export_unet_explainer.py --run unet_7ch_scratch --samples 2015_05_28__23_59_54_84

Writes outputs/unet_explainer/{manifest.json, filters.json, img/...}. Every image
is an 8-bit grayscale PNG; the page colours it with the colormap named in the
manifest and converts pixel values back to physical units with the stored scales.
index.html in the same folder is the page itself (hand-written, not generated).
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import sunpy.visualization.colormaps  # noqa: F401  (registers the sdoaia colormaps)
import torch

from solarsight.analysis.diagnostics import load_run
from solarsight.analysis.evaluate import keep_only
from solarsight.data.dataset import build_dataset
from solarsight.preprocessing.geometry import radius_grid
from solarsight.visualization.activations import (
    ENCODER_STAGE_NAMES,
    capture,
    effective_receptive_field,
    first_layer_filters,
    input_attribution,
    logits_with_coarse_skips,
    parameter_counts,
    receptive_fields,
    stage_stats,
    top_channels,
)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--run", default="unet_7ch_scratch")
parser.add_argument("--samples", nargs="*", help="test sample ids (default: chosen automatically)")
parser.add_argument("--diagnostics", type=Path, default=Path("outputs/diagnostics/test"))
parser.add_argument("--out", type=Path, default=Path("outputs/unet_explainer"))
parser.add_argument("--maps", type=int, default=16, help="feature maps shown per stage")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
run = load_run(Path("runs") / args.run, device=device)
model = run.model.float()
data_config = run.data_config
features = list(data_config.features)
dataset = build_dataset(data_config, "test")
wavelengths = dataset.reader.wavelengths
size = data_config.image_size
SHORT = {"coronal_hole": "CH", "active_region": "AR"}
LOGIT_SCALE = 12.0  # logits are stored as 128 + 127 * clip(logit / 12)
TILE_MAX = 128  # feature-map tiles are downsampled to at most this size
ABLATIONS = {"193 Å only": [193], "171 Å only": [171], "211 Å only": [211],
             "171 + 193 + 211 Å": [171, 193, 211]}

img_root = args.out / "img"
img_root.mkdir(parents=True, exist_ok=True)


def save(path: Path, array: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", array.astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    assert ok
    path.write_bytes(buf.tobytes())
    return str(path.relative_to(args.out))


def to_byte(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((values - lo) / (hi - lo) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def resize(a: np.ndarray, n: int) -> np.ndarray:
    if a.shape[-1] == n:
        return a
    interp = cv2.INTER_AREA if a.shape[-1] > n else cv2.INTER_NEAREST
    return cv2.resize(a.astype(np.float32), (n, n), interpolation=interp)


def sheet(maps: list[np.ndarray], cols: int) -> np.ndarray:
    rows = int(np.ceil(len(maps) / cols))
    n = maps[0].shape[-1]
    out = np.zeros((rows * n, cols * n), np.uint8)
    for k, m in enumerate(maps):
        r, c = divmod(k, cols)
        out[r * n:(r + 1) * n, c * n:(c + 1) * n] = m
    return out


def iou(prob: np.ndarray, target: np.ndarray, mask: np.ndarray, threshold: float) -> float:
    m = mask > 0
    pred = (prob >= threshold) & m
    lab = (target > 0.5) & m
    union = (pred | lab).sum()
    return float((pred & lab).sum() / union) if union else float("nan")


def colormap(name: str) -> list[list[int]]:
    cmap = matplotlib.colormaps[name]
    return (np.array([cmap(i / 255)[:3] for i in range(256)]) * 255).round().astype(int).tolist()


# ---------------------------------------------------------------------------
# Choose frames


def choose_samples() -> list[tuple[str, str, str]]:
    """(sample_id, short title, why it was chosen)."""
    per_image = pd.read_csv(args.diagnostics / args.run / "per_image.csv")
    objects = pd.read_csv(args.diagnostics / args.run / "objects.csv")
    samples = dataset.reader.samples.loc[dataset.indices]
    picks = []

    scores = per_image.groupby("sample_id")["iou"].agg(["mean", "count"])
    both = scores[scores["count"] == 2]
    typical = (both["mean"] - both["mean"].median()).abs().idxmin()
    picks.append((typical, "A typical day",
                  f"Both features labelled and a mean IoU of {both.loc[typical, 'mean']:.2f}, "
                  f"the median among such test days. Model and labels mostly agree."))

    extra = objects[(objects["kind"] == "pred") & ~objects["matched"]
                    & (objects["feature"] == "coronal_hole")]
    big = extra.sort_values("area_arcsec2", ascending=False).iloc[0]
    if big["sample_id"] != typical:
        picks.append((big["sample_id"], "A dark lane nobody labelled",
                      f"The largest unlabelled coronal-hole detection in the test set "
                      f"({big['area_arcsec2']:,.0f} arcsec²). Is it a coronal hole, or a filament "
                      f"channel? The inputs alone can't settle that."))

    available = samples[[f"available_{w}" for w in wavelengths]].to_numpy()
    missing = samples[~available.all(axis=1) & available[:, wavelengths.index(193)]
                      & available[:, wavelengths.index(171)]]
    candidates = [s for s in missing["sample_id"] if s in scores.index and s not in
                  [p[0] for p in picks]]
    if candidates:
        sid = max(candidates, key=lambda s: scores.loc[s, "count"])
        row = samples[samples["sample_id"] == sid].iloc[0]
        gone = [w for w in wavelengths if not row[f"available_{w}"]]
        picks.append((sid, "A day with missing channels",
                      f"{', '.join(f'{w} Å' for w in gone)} failed quality control, so the model "
                      f"sees zeros there and an availability plane of 0. Channel dropout in "
                      f"training is what lets it cope."))
    return picks


if args.samples:
    chosen = [(s, s, "Chosen by hand.") for s in args.samples]
else:
    chosen = choose_samples()

# ---------------------------------------------------------------------------
# Model-level content

filters = first_layer_filters(model)  # (64, 15, 7, 7)
n_euv = len(wavelengths)
input_names = [f"{w} Å" for w in wavelengths] + ["μ"] + [f"avail. {w}" for w in wavelengths]
filter_norms = np.sqrt((filters ** 2).sum(axis=(2, 3)))  # (64, 15)
order = np.argsort(-filter_norms[:, :n_euv + 1].sum(axis=1))
(args.out / "filters.json").write_text(json.dumps({
    "inputs": input_names[:n_euv + 1],
    "order": order.tolist(),
    "weights": np.round(filters[:, :n_euv + 1], 4).tolist(),  # (64, 8, 7, 7)
    "norm_by_input": np.round(filter_norms.sum(axis=0), 4).tolist(),  # (15,)
    "input_names_all": input_names,
}))
save(img_root / "mu.png", to_byte(np.sqrt(np.clip(1 - radius_grid(size) ** 2, 0, None)), 0, 1))

params = parameter_counts(model)
rf = {r["stage"]: r for r in receptive_fields(model.encoder)}
arcsec_per_px = 960.0 / (0.390625 * size)

# ---------------------------------------------------------------------------
# Per-sample content

sample_entries = []
for key, (sample_id, title, story) in zip("abcdef", chosen):
    position = int(np.flatnonzero(dataset.reader.samples.loc[dataset.indices, "sample_id"]
                                  .to_numpy() == sample_id)[0])
    item = dataset[position]
    image = item["image"]
    target = item["target"].numpy()
    mask = item["loss_mask"].numpy()
    available = item["available"].numpy()
    out_dir = img_root / key
    entry = {
        "key": key, "sample_id": sample_id, "title": title, "story": story,
        "date": f"{sample_id[:4]}-{sample_id[5:7]}-{sample_id[8:10]} "
                f"{sample_id[12:14]}:{sample_id[15:17]} UT",
        "available": {str(w): bool(a) for w, a in zip(wavelengths, available)},
        "labelled": {f: bool(mask[i].any()) for i, f in enumerate(features)},
    }

    # Inputs: z in [-3, 3] -> 0..255.
    entry["inputs"] = {str(w): save(out_dir / f"input_{w}.png",
                                    to_byte(image[c].numpy(), -3, 3))
                       for c, w in enumerate(wavelengths)}

    trace = capture(model, image)
    logits = trace.logits[0].cpu().numpy()
    probs = 1 / (1 + np.exp(-logits))

    # Encoder and decoder stages.
    def stage_entry(name, act, kind):
        act = act[0]
        picks = top_channels(act, k=args.maps)
        native = act.shape[-1]
        tile = min(native, TILE_MAX)
        tiles, scales = [], []
        for ch in picks:
            m = act[ch].float().cpu().numpy()
            disk = radius_grid(native) <= 1.0
            hi = float(np.percentile(m[disk], 99.5)) or float(m.max()) or 1.0
            scales.append(round(hi, 4))
            tiles.append(to_byte(resize(m, tile), 0, hi))
        cols = 4
        return {
            "name": name, "kind": kind, "file": save(out_dir / f"{name}.png", sheet(tiles, cols)),
            "tile": tile, "cols": cols, "channels_shown": picks, "scales": scales,
            **stage_stats(act),
        }

    entry["encoder"] = [stage_entry(n, a, "encoder")
                        for n, a in zip(ENCODER_STAGE_NAMES, trace.encoder[1:])]
    entry["decoder"] = [stage_entry(f"decoder{i + 1}", a, "decoder")
                        for i, a in enumerate(trace.decoder)]

    # Head: logits, probabilities, labels (0 = not scored, 128 = background, 255 = feature).
    entry["head"] = {}
    noskip = torch.sigmoid(logits_with_coarse_skips(model, trace))[0].cpu().numpy()
    for f, feature in enumerate(features):
        label_img = np.where(mask[f] > 0, np.where(target[f] > 0.5, 255, 128), 0)
        threshold = run.thresholds[feature]
        entry["head"][feature] = {
            "logit": save(out_dir / f"logit_{SHORT[feature]}.png",
                          to_byte(logits[f], -LOGIT_SCALE, LOGIT_SCALE)),
            "prob": save(out_dir / f"prob_{SHORT[feature]}.png", to_byte(probs[f], 0, 1)),
            "label": save(out_dir / f"label_{SHORT[feature]}.png", label_img),
            "noskip": save(out_dir / f"noskip_{SHORT[feature]}.png", to_byte(noskip[f], 0, 1)),
            "threshold": threshold,
            "iou": iou(probs[f], target[f], mask[f], threshold),
            "iou_noskip": iou(noskip[f], target[f], mask[f], threshold),
            "logit_range": [float(logits[f][radius_grid(size) <= 1].min()),
                            float(logits[f][radius_grid(size) <= 1].max())],
        }

    # Channel ablation (other channels treated as missing, as in metrics.json).
    entry["ablation"] = {}
    for name, keep in ABLATIONS.items():
        kept = keep_only(image[None], keep, wavelengths, data_config)[0]
        with torch.no_grad():
            p = torch.sigmoid(model(kept[None].to(device)))[0].cpu().numpy()
        entry["ablation"][name] = {
            "wavelengths": keep,
            "files": {feature: save(out_dir / f"ablate_{'_'.join(map(str, keep))}_"
                                              f"{SHORT[feature]}.png", to_byte(p[f], 0, 1))
                      for f, feature in enumerate(features)},
            "iou": {feature: iou(p[f], target[f], mask[f], run.thresholds[feature])
                    for f, feature in enumerate(features)},
        }

    # Gradient x input for the predicted region of each feature (EUV channels + mu).
    disk = radius_grid(size) <= 1.0
    entry["attribution"] = {}
    for f, feature in enumerate(features):
        region = (probs[f] >= run.thresholds[feature]) & disk
        if not region.any():
            continue
        attr = input_attribution(model, image, f, torch.from_numpy(region))[: n_euv + 1]
        scale = float(np.percentile(np.abs(attr[:, disk]), 99.7)) or 1.0
        tiles = [to_byte(resize(a, 256), -scale, scale) for a in attr]
        importance = np.abs(attr[:, disk]).sum(axis=1)
        entry["attribution"][feature] = {
            "file": save(out_dir / f"attr_{SHORT[feature]}.png", sheet(tiles, 4)),
            "tile": 256, "cols": 4, "scale": scale, "inputs": input_names[: n_euv + 1],
            "importance": (importance / importance.sum()).round(4).tolist(),
            "region_px": int(region.sum()),
        }

    # Effective receptive fields at three output pixels.
    points = []
    for f, feature in enumerate(features):
        pred = ((probs[f] >= run.thresholds[feature]) & disk).astype(np.uint8)
        n, ids, stats, cents = cv2.connectedComponentsWithStats(pred, connectivity=8)
        if n > 1:
            k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            ys, xs = np.nonzero(ids == k)
            j = int(np.argmin((ys - cents[k][1]) ** 2 + (xs - cents[k][0]) ** 2))
            points.append({"feature": f, "label": f"inside the largest predicted {SHORT[feature]}",
                           "row": int(ys[j]), "col": int(xs[j])})
    anything = np.zeros((size, size), np.uint8)
    for f, feature in enumerate(features):
        anything |= (probs[f] >= 0.1).astype(np.uint8)
    quiet = cv2.distanceTransform((1 - anything).astype(np.uint8), cv2.DIST_L2, 5)
    quiet[radius_grid(size) > 0.7] = 0
    r, c = np.unravel_index(np.argmax(quiet), quiet.shape)
    points.append({"feature": 0, "label": "quiet Sun, far from any feature",
                   "row": int(r), "col": int(c)})
    erf_tiles = []
    for p in points:
        e = effective_receptive_field(model, image, p["feature"], (p["row"], p["col"]))
        e = np.log10(e / e.max() + 1e-4)  # 4 decades, 0 at the peak
        erf_tiles.append(to_byte(resize(e, 256), -4, 0))
    entry["erf"] = {"file": save(out_dir / "erf.png", sheet(erf_tiles, len(erf_tiles))),
                    "tile": 256, "cols": len(erf_tiles), "decades": 4, "points": points}
    sample_entries.append(entry)
    print(f"[{key}] {sample_id}: {title}", flush=True)

# ---------------------------------------------------------------------------
# Manifest

metrics = run.metrics or {}
manifest = {
    "run": run.name, "epoch": run.epoch, "image_size": size,
    "arcsec_per_px": arcsec_per_px, "features": features,
    "short": SHORT, "wavelengths": wavelengths, "logit_scale": LOGIT_SCALE,
    "thresholds": run.thresholds,
    "test_iou": {f: metrics.get("test", {}).get("chosen", {}).get("disk", {}).get(f, {})
                 .get("iou") for f in features},
    "model": {
        "encoder": run.model_config["encoder_name"],
        "encoder_weights": run.model_config.get("encoder_weights"),
        "in_channels": run.model_config["in_channels"],
        "parameters": params, "total_parameters": int(sum(params.values())),
        "receptive_fields": rf,
    },
    "colormaps": {
        "gray": colormap("gray"), "magma": colormap("magma"), "diverging": colormap("RdBu_r"),
        **{str(w): colormap(f"sdoaia{w}") for w in wavelengths},
    },
    "samples": sample_entries,
}
def finite(obj):
    """NaN/inf (e.g. IoU of a feature not annotated that day) -> null; JSON has no NaN."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [finite(v) for v in obj]
    return obj


(args.out / "manifest.json").write_text(json.dumps(finite(manifest), allow_nan=False))
total = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
files = sum(1 for p in args.out.rglob("*") if p.is_file())
print(f"wrote {files} files, {total / 1e6:.1f} MB to {args.out}")
