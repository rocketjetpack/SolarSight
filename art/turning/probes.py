"""Linear read-outs ("probes", after Alain & Bengio 2016) of the network's final answer.

For each of the twelve stages, a ridge regression from that stage's channels at each
on-disk position to the network's own final logits (area-averaged to the stage's grid).
Every probe predicts the same two numbers (coronal-hole and active-region logits), so all
stages share one scale: what the network already 'knows' about each place, at that depth.
Probes are an analysis lens fitted to the network, not part of it.

Run once (repo root) to fit and cache:
  PYTHONPATH=art/passage:art/turning .venv/bin/python art/turning/probes.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from passage import STAGES, stages_from_trace
from solarsight.preprocessing.geometry import disk_mask

CACHE = Path("outputs/art/turning/probes.npz")


def _features(act: np.ndarray, region: np.ndarray) -> np.ndarray:
    """(N, C+1): channels at the region's positions plus a constant term."""
    c = act.shape[0]
    x = act.reshape(c, -1)[:, region.ravel()].T.astype(np.float64)
    return np.hstack([x, np.ones((x.shape[0], 1))])


def _target(logits: np.ndarray, h: int, w: int, region: np.ndarray) -> np.ndarray:
    y = np.stack([cv2.resize(l, (w, h), interpolation=cv2.INTER_AREA) for l in logits])
    return y.reshape(y.shape[0], -1)[:, region.ravel()].T.astype(np.float64)


def fit(run_m, archive, sample_ids, ridge: float = 1e-2) -> dict[str, np.ndarray]:
    from solarsight.art.sources import activations

    xtx: dict[str, np.ndarray] = {}
    xty: dict[str, np.ndarray] = {}
    for sid in sample_ids:
        trace = activations(run_m, sid)
        stages = stages_from_trace(trace)
        logits = trace.logits[0].float().cpu().numpy()
        for st in stages:
            c, h, w = st.act.shape
            region = disk_mask(h, 0.98)
            x = _features(st.act, region)
            y = _target(logits, h, w, region)
            xtx[st.name] = xtx.get(st.name, 0) + x.T @ x
            xty[st.name] = xty.get(st.name, 0) + x.T @ y
    weights = {}
    for name in STAGES:
        a = xtx[name]
        lam = ridge * np.trace(a) / a.shape[0]
        weights[name] = np.linalg.solve(a + lam * np.eye(a.shape[0]), xty[name])
    return weights


def apply(stages, weights: dict[str, np.ndarray]) -> list[np.ndarray]:
    """(2, h, w) probe logits per stage (coronal hole, active region)."""
    out = []
    for st in stages:
        c, h, w = st.act.shape
        x = np.vstack([st.act.reshape(c, -1).astype(np.float64), np.ones((1, h * w))])
        out.append((weights[st.name].T @ x).reshape(2, h, w).astype(np.float32))
    return out


def load() -> dict[str, np.ndarray]:
    data = np.load(CACHE)
    return {k: data[k] for k in data.files if k in STAGES}


if __name__ == "__main__":
    from solarsight.analysis.diagnostics import load_run
    from solarsight.art.sources import SolarArchive

    archive = SolarArchive()
    rng = np.random.default_rng(0)
    train = archive.sample_ids(split="train")
    train = [i for i in train if all(archive.row(i)[f"available_{w}"] for w in archive.wavelengths)]
    picks = sorted(rng.choice(train, 60, replace=False).tolist())
    run_m = load_run("runs/unet_7ch_scratch", device="cuda" if torch.cuda.is_available() else "cpu")
    weights = fit(run_m, archive, picks)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **weights, fit_samples=np.array(picks))
    # How much of the final answer each layer already holds: R^2 on 10 held-out train days.
    held = [i for i in train if i not in picks][:10]
    from solarsight.art.sources import activations

    ss_res = {n: 0.0 for n in STAGES}
    ss_tot = {n: 0.0 for n in STAGES}
    for sid in held:
        trace = activations(run_m, sid)
        stages = stages_from_trace(trace)
        logits = trace.logits[0].float().cpu().numpy()
        for st, pred in zip(stages, apply(stages, weights)):
            c, h, w = st.act.shape
            region = disk_mask(h, 0.98)
            y = _target(logits, h, w, region)
            p = pred.reshape(2, -1)[:, region.ravel()].T
            ss_res[st.name] += float(((y - p) ** 2).sum())
            ss_tot[st.name] += float(((y - y.mean(0)) ** 2).sum())
    for n in STAGES:
        print(f"{n:9s} R^2 = {1 - ss_res[n] / ss_tot[n]:.3f}")
