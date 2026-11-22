"""The Dial, stage-5 sketch: twelve network stages as twelve hours around one disk.

Every U-Net stage is registered to the same disk, so wedge k of the Sun can show what the
network holds there at stage k (nearest upsampling: the stage's real grid). Which single
map stands for a stage is the open question:

- energy:   L2 norm over channels (how active the stage is there)
- pc1:      first principal component over channels (what the stage mostly represents)
- agrees:   the one channel that best agrees with the final coronal-hole probability

Run (repo root): PYTHONPATH=art/passage .venv/bin/python art/turning/sketch_dial.py
"""

import cv2
import numpy as np
import torch

from passage import stages_from_trace
from solarsight.analysis.diagnostics import load_run
from solarsight.art import color, review, tone
from solarsight.art.sources import activations, sigmoid
from solarsight.art.studio import Studio
from solarsight.preprocessing.geometry import canonical_center, canonical_radius

DAYS = {"dark-lane": "2015_05_28__23_59_54_84", "typical": "2013_10_15__23_59_54_84"}
SIZE = 1024


def stage_maps(stages, kind: str, prob_ch: np.ndarray) -> list[np.ndarray]:
    out = []
    for st in stages:
        a = st.act.astype(np.float64)
        c, h, w = a.shape
        x = a.reshape(c, -1)
        if kind == "energy":
            m = np.sqrt((x ** 2).sum(0))
        elif kind == "pc1":
            xc = x - x.mean(1, keepdims=True)
            _, _, vt = np.linalg.svd(xc.T, full_matrices=False)
            m = xc.T @ vt[0]
            if np.corrcoef(m, np.sqrt((x ** 2).sum(0)))[0, 1] < 0:
                m = -m
        else:  # agrees
            p = cv2.resize(prob_ch, (w, h), interpolation=cv2.INTER_AREA).ravel()
            xs = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
            ps = (p - p.mean()) / (p.std() + 1e-9)
            corr = xs @ ps / len(ps)
            k = int(np.argmax(np.abs(corr)))
            m = x[k] * np.sign(corr[k])
        out.append(m.reshape(h, w))
    return out


def dial(maps: list[np.ndarray], size: int = SIZE, offset_deg: float = 0.0) -> np.ndarray:
    """Composite: wedge k (30 degrees, clockwise from 12 o'clock) shows stage k."""
    c0, R = canonical_center(size), canonical_radius(size)
    yy, xx = np.mgrid[0:size, 0:size]
    theta = (np.degrees(np.arctan2(xx - c0, -(yy - c0))) - offset_deg) % 360
    idx = (theta // (360 / len(maps))).astype(int)
    disk = np.hypot(xx - c0, yy - c0) <= R
    out = np.zeros((size, size), np.float32)
    for k, m in enumerate(maps):
        up = cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)
        dm = cv2.resize(disk.astype(np.uint8), (m.shape[1], m.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
        lo, hi = np.percentile(m[dm] if dm.any() else m, [1, 99.5])
        t = tone.percentile_clip(up, limits=(lo, hi)).image
        sel = idx == k
        out[sel] = t[sel]
    return np.where(disk, out, np.nan)


run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
ink = {"dark": ["#08070a", (0.45, 0.03, 60), "#f3ead8"],
       "paper": ["#f2ece0", (0.55, 0.03, 60), "#141218"]}
grounds = {"dark": np.array([0.03, 0.027, 0.04]), "paper": np.array([0.95, 0.925, 0.88])}
with Studio("turning").run("sketch-maps", seed=0) as run:
    imgs, labels = [], []
    for day, sid in DAYS.items():
        run.data(sid, run="unet_7ch_scratch", note=day)
        trace = activations(run_m, sid)
        stages = stages_from_trace(trace)
        prob_ch = sigmoid(trace.logits[0, 0].float().cpu().numpy())
        for kind in ("energy", "pc1", "agrees"):
            d = dial(stage_maps(stages, kind, prob_ch))
            for g in ("dark", "paper"):
                rgb = color.apply_ramp(np.nan_to_num(d), color.ramp(ink[g], 1024))
                rgb[np.isnan(d)] = grounds[g]
                imgs.append(rgb)
                labels.append(f"{day} | {kind} | {g}")
    review.contact_sheet(imgs, labels, columns=4).save(run.path("sheet.png"))
