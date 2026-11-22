"""Stage 1 (Immerse): look inside the reference U-Net, stage by stage, before deciding anything.

For three curated days (typical; contested dark lane; missing 131 Å channel):
- per-stage statistics: shape, activation count, zero fraction, dead channels, percentiles
- every channel of every stage tiled at 1:1 (one activation = one pixel), per-stage tone
- per-stage activation energy (L2 over channels) and a 3-component PCA colouring

Run: .venv/bin/python art/passage/immerse.py
"""

import json

import numpy as np
import torch

from solarsight.analysis.diagnostics import load_run
from solarsight.art import review, tone
from solarsight.art.sources import SolarArchive, activations
from solarsight.art.studio import Studio

SAMPLES = {
    "typical": "2013_10_15__23_59_54_84",
    "dark-lane": "2015_05_28__23_59_54_84",
    "missing-131": "2013_09_11__23_59_47_34",
}
ENCODER = ["input", "stem", "layer1", "layer2", "layer3", "layer4"]
DECODER = ["decoder1", "decoder2", "decoder3", "decoder4", "decoder5"]


def stages(trace):
    out = [(n, t[0].float().cpu().numpy()) for n, t in zip(ENCODER, trace.encoder)]
    out += [(n, t[0].float().cpu().numpy()) for n, t in zip(DECODER, trace.decoder)]
    out.append(("logits", trace.logits[0].float().cpu().numpy()))
    return out


def mosaic(act: np.ndarray, gap: int = 0, order: np.ndarray | None = None) -> np.ndarray:
    """All C maps of a (C, h, w) stage tiled in a near-square grid at 1:1."""
    c, h, w = act.shape
    cols = int(np.ceil(np.sqrt(c)))
    rows = int(np.ceil(c / cols))
    out = np.zeros((rows * (h + gap) - gap, cols * (w + gap) - gap), np.float32)
    idx = order if order is not None else np.arange(c)
    for k, ch in enumerate(idx):
        r, q = divmod(k, cols)
        out[r * (h + gap):r * (h + gap) + h, q * (w + gap):q * (w + gap) + w] = act[ch]
    return out


def pca_rgb(act: np.ndarray) -> np.ndarray:
    c, h, w = act.shape
    x = act.reshape(c, -1).T.astype(np.float64)
    x -= x.mean(0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    k = min(3, vt.shape[0])
    pcs = np.zeros((h * w, 3))
    pcs[:, :k] = x @ vt[:k].T
    pcs = pcs.reshape(h, w, 3)
    lo, hi = np.percentile(pcs, [1, 99], axis=(0, 1))
    return np.clip((pcs - lo) / (hi - lo + 1e-9), 0, 1)


def nearest(img: np.ndarray, size: int) -> np.ndarray:
    k = size // img.shape[0]
    return np.kron(img, np.ones((k, k) + (1,) * (img.ndim - 2))) if k > 1 else img


archive = SolarArchive()
run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
studio = Studio("passage")
with studio.run("immerse", seed=0) as run:
    report = {}
    for key, sid in SAMPLES.items():
        run.data(sid, run="unet_7ch_scratch", note=key)
        trace = activations(run_m, sid)
        rows = []
        energy_imgs, pca_imgs, labels = [], [], []
        for name, act in stages(trace):
            c, h, w = act.shape
            flat = act.reshape(c, -1)
            dead = int((np.abs(flat).max(1) == 0).sum())
            rows.append({
                "stage": name, "shape": [c, h, w], "count": int(act.size),
                "zero_frac": float((act == 0).mean()), "dead_channels": dead,
                "min": float(act.min()), "p50": float(np.median(act)),
                "p99": float(np.percentile(act, 99)), "max": float(act.max()),
            })
            # 1:1 mosaic of every channel, one tone curve for the whole stage
            m = mosaic(act, gap=1)
            if act.min() >= 0:
                t = tone.asinh_stretch(m, softening=0.05, low=0, high=99.7)
            else:
                t = tone.percentile_clip(m, 0.5, 99.5)
            run.save_png(f"{key}/mosaic_{len(rows):02d}_{name}.png", t.image)
            e = np.sqrt((act.astype(np.float64) ** 2).sum(0))
            energy_imgs.append(nearest(tone.percentile_clip(e, 1, 99.5).image, 512))
            pca_imgs.append(nearest(pca_rgb(act), 512))
            labels.append(f"{name} {c}x{h}x{w}")
        review.contact_sheet(energy_imgs, labels, columns=6).save(run.path(f"{key}/energy.png"))
        review.contact_sheet(pca_imgs, labels, columns=6).save(run.path(f"{key}/pca.png"))
        report[key] = rows
    (run.path("stats.json")).write_text(json.dumps(report, indent=2))
    for r in report["typical"]:
        print(f"{r['stage']:9s} {str(r['shape']):16s} n={r['count']:>9,d} zero={r['zero_frac']:.2f} "
              f"dead={r['dead_channels']:3d} p50={r['p50']:.3f} p99={r['p99']:.3f} max={r['max']:.2f}")
    print("total activations:", sum(r["count"] for r in report["typical"]))
