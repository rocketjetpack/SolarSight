"""What the coronal-hole / active-region network sees and does on one day, for the film.

Runs runs/unet_7ch_scratch (ResNet-34 U-Net, 512 px, 15 input planes) on one sample of the
daily cache, in float32 on the CPU, keeping every stage's output (solarsight.visualization.
activations.capture). The probabilities match the stored daily predictions to ~0.01 (those
ran in bf16). Cached as an .npz next to the cache's other products:

- ``inputs`` (7, 512, 512): the seven channel planes the network receives, scaled to [0, 1]
  for display (each from its 0.5 and 99.5 percentiles on the disk, beyond 1.1 R as given);
- ``mu`` (512, 512): the geometry plane; ``available`` (7,): the availability planes' values;
- ``stage_<name>`` (k, h, w): the k most varied feature maps of each stage (spatial std over
  the disk, as the explainer page ranks them), each scaled to [0, 1] by its 99.5 percentile;
- ``probs`` (2, 512, 512): sigmoid of the logits (coronal hole, active region).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUN = Path("runs/unet_7ch_scratch")
CACHE = Path("data/processed/daily_v1")
ENCODER = ("stem", "layer1", "layer2", "layer3", "layer4")
DECODER = ("decoder1", "decoder2", "decoder3", "decoder4", "decoder5")
TOP_K = 6


def _scale(x: np.ndarray, on: np.ndarray, lo_q: float, hi_q: float) -> np.ndarray:
    lo, hi = np.percentile(x[on], [lo_q, hi_q]) if on.any() else (x.min(), x.max())
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def capture_day(sample_id: str, out_dir: Path = CACHE / "explain") -> dict[str, np.ndarray]:
    path = out_dir / f"{sample_id}.npz"
    if path.exists():
        return dict(np.load(path))
    import torch

    from solarsight.analysis.diagnostics import load_run
    from solarsight.data.dataset import ScssNetDataset
    from solarsight.preprocessing.geometry import radius_grid
    from solarsight.visualization.activations import capture, top_channels

    run = load_run(RUN, device="cpu")
    cfg = run.data_config
    ds = ScssNetDataset(CACHE, "daily", cfg.model_copy(
        update={"features": ["coronal_hole"], "label_max_cmd_deg": {}}))
    ids = [ds.reader.samples.iloc[int(i)].sample_id for i in ds.indices]
    x = ds[ids.index(sample_id)]["image"]
    trace = capture(run.model.float(), x)
    n = len(ds.reader.wavelengths)
    out: dict[str, np.ndarray] = {"wavelengths": np.asarray(ds.reader.wavelengths)}
    x = x.numpy()
    on = radius_grid(x.shape[-1]) <= 1.0
    out["inputs"] = np.stack([_scale(x[j], on, 0.5, 99.5) for j in range(n)])
    out["mu"] = x[n].astype(np.float32)
    out["available"] = x[n + 1:, 0, 0].astype(np.float32)
    for name, act in [*zip(ENCODER, trace.encoder[1:]), *zip(DECODER, trace.decoder)]:
        a = act[0]
        idx = top_channels(a, TOP_K)
        on_s = radius_grid(a.shape[-1]) <= 1.0
        maps = a[idx].float().numpy()
        out[f"stage_{name}"] = np.stack([_scale(m, on_s, 0.0, 99.5) for m in maps])
        out[f"channels_{name}"] = np.asarray([a.shape[0], a.shape[-1]])
    out["probs"] = torch.sigmoid(trace.logits[0]).numpy().astype(np.float32)
    out["features"] = np.asarray(cfg.features)
    thresholds = json.loads((CACHE / "predictions_unet_7ch_scratch.json").read_text())
    out["thresholds"] = np.asarray([thresholds["thresholds"][f] for f in cfg.features])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out
