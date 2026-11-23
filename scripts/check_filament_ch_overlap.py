"""Do the coronal-hole model's disputed detections sit on filaments?

On the SCSS-Net validation and test frames (unseen by the CH/AR model in training):
- the CH/AR model (default runs/unet_7ch_scratch) gives coronal-hole detections; each
  connected component is "matched" if it overlaps a labelled coronal hole (the rule used by
  analysis.diagnostics) and "disputed" otherwise;
- filament models (default: the three 512 px seeds) give filament probabilities, averaged; a
  pixel is filament where the mean is at or above the runs' mean chosen threshold.
Everything is restricted to the disk within 70 deg of the central meridian, where the
filament labels the filament models learned from exist.

Reports: filament share of labelled coronal-hole area; for matched and disputed detections,
the share touching a filament or lying within 3 or 6 px (512 grid) of one, and the share of
their area that is filament. Writes outputs/analysis/filament_ch_overlap/summary.json,
components.csv and a gallery of disputed detections that touch filaments.

All masks are model predictions except the coronal-hole labels (SCSS-Net).

    python scripts/check_filament_ch_overlap.py
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sunpy.coordinates import sun

from solarsight.analysis.diagnostics import load_run, predict
from solarsight.config import DataConfig
from solarsight.data.dataset import ScssNetDataset
from solarsight.preprocessing.geometry import central_meridian_distance, radius_grid

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--chs-run", default="runs/unet_7ch_scratch")
parser.add_argument("--filament-runs", nargs="+", default=[f"runs/filament_512_lr5e4_s{s}"
                                                            for s in (42, 43, 44)])
parser.add_argument("--splits", nargs="+", default=["validation", "test"])
parser.add_argument("--out", type=Path, default=Path("outputs/analysis/filament_ch_overlap"))
parser.add_argument("--gallery", type=int, default=12)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
chs = load_run(args.chs_run, device=device)
fils = [load_run(r, device=device) for r in args.filament_runs]
fil_thr = float(np.mean([r.thresholds["filament"] for r in fils]))
ch_thr = chs.thresholds["coronal_hole"]
cache = chs.data_config.cache
size = chs.data_config.image_size
if any(r.data_config.image_size != size for r in fils):
    raise ValueError("filament runs must use the CH/AR run's image size")
kernel = {d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)) for d in (3, 6)}
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "gallery").mkdir(exist_ok=True)

rows, totals, gallery = [], {"ch_label_px": 0.0, "ch_label_fil_px": 0.0}, []
for split in args.splits:
    cfg = DataConfig.model_validate(json.loads(chs.data_config.model_dump_json()))
    ds = ScssNetDataset(cache, split, cfg)
    fil_cfg = cfg.model_copy(update={"features": ["coronal_hole"], "label_max_cmd_deg": {}})
    fil_probs = [np.stack([it["probabilities"][0] for it in predict(r.model, ScssNetDataset(
        cache, split, fil_cfg), device)]) for r in fils]
    fil_mean = np.mean(fil_probs, axis=0)
    for k, item in enumerate(predict(chs.model, ds, device)):
        row = ds.reader.samples.iloc[int(ds.indices[k])]
        if not row["has_coronal_hole"]:
            continue
        b0 = float(sun.B0(pd.Timestamp(row["time"]).to_pydatetime()).to_value("deg"))
        region = (radius_grid(size) <= 1.0) & (central_meridian_distance(size, b0) <= 70)
        valid = (item["loss_mask"][0] > 0) & region
        label = (item["target"][0] >= 0.5) & valid
        pred = (item["probabilities"][0] >= ch_thr) & valid
        fil = (fil_mean[k] >= fil_thr) & region
        near = {d: cv2.dilate(fil.astype(np.uint8), kernel[d]).astype(bool) for d in kernel}
        totals["ch_label_px"] += label.sum()
        totals["ch_label_fil_px"] += (label & fil).sum()
        n, comp = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
        for c in range(1, n):
            m = comp == c
            area = int(m.sum())
            if area < 20:  # specks
                continue
            matched = bool((m & label).any())
            r = {"split": split, "sample_id": row["sample_id"], "component": c, "area_px": area,
                 "matched": matched, "touches_filament": bool((m & fil).any()),
                 "within_3px": bool((m & near[3]).any()), "within_6px": bool((m & near[6]).any()),
                 "filament_share": float((m & fil).sum() / area)}
            rows.append(r)
            if not matched and r["touches_filament"]:
                gallery.append((r["filament_share"] * area, split, k, row["sample_id"], c,
                                item["image"], m, label, fil))

table = pd.DataFrame(rows)
table.to_csv(args.out / "components.csv", index=False)


def describe(t: pd.DataFrame) -> dict:
    w = t.area_px
    return {"components": int(len(t)), "pixels": int(w.sum()),
            "touch_filament": float(t.touches_filament.mean()),
            "within_3px": float(t.within_3px.mean()), "within_6px": float(t.within_6px.mean()),
            "filament_share_of_area": float((t.filament_share * w).sum() / max(w.sum(), 1))}


summary = {
    "chs_run": args.chs_run, "filament_runs": args.filament_runs, "splits": args.splits,
    "ch_threshold": ch_thr, "filament_threshold": fil_thr,
    "filament_share_of_labelled_ch_area": totals["ch_label_fil_px"] / max(totals["ch_label_px"], 1),
    "matched": describe(table[table.matched]), "disputed": describe(table[~table.matched]),
    "note": "components >= 20 px at 512; region: disk within 70 deg of the central meridian; "
            "matched = overlaps a labelled CH; filaments are model predictions",
}
(args.out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

wavelengths = chs.data_config.use_wavelengths or [94, 131, 171, 193, 211, 304, 335]
c193, c304 = wavelengths.index(193), wavelengths.index(304)
for g, (_, split, k, sid, c, image, m, label, fil) in enumerate(sorted(gallery, key=lambda x: -x[0])
                                                              [: args.gallery]):
    ys, xs = np.nonzero(m)
    cy, cx = int(ys.mean()), int(xs.mean())
    half = 48
    y0, x0 = max(cy - half, 0), max(cx - half, 0)
    sl = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
    tiles = []
    for ch in (c193, c304):
        base = np.clip((np.asarray(image[ch])[sl] + 3) / 6, 0, 1)
        rgb = (np.repeat(base[..., None], 3, axis=2) * 255).astype(np.uint8)
        for mask, colour in ((label[sl], (0, 200, 255)), (m[sl], (255, 210, 0)),
                             (fil[sl], (60, 255, 120))):
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, colour, 1)
        tiles.append(cv2.resize(rgb, (288, 288), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(str(args.out / "gallery" / f"{g:02d}_{sid}_c{c}.png"),
                cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
print(f"gallery: {min(len(gallery), args.gallery)} of {len(gallery)} disputed detections touching "
      f"filaments (193 A left, 304 A right; label cyan, CH prediction yellow, filament green)")
