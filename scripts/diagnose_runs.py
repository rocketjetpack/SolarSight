"""Diagnose trained runs beyond plain IoU: boundary tolerance, objects, statistics.

Run from the repository root:

    python scripts/diagnose_runs.py --runs all
    python scripts/diagnose_runs.py --runs unet_7ch_scratch --split validation

Writes, under --out (default outputs/diagnostics/<split>/):

- <run>/diagnostics.json  per feature: IoU with bootstrap CI, band-ignored IoU,
                          surface Dice and boundary IoU at each tolerance, error
                          decomposition, object recall/precision, plateau noise
- <run>/per_image.csv     one row per (sample, feature)
- <run>/objects.csv       one row per connected component (label or prediction),
                          with an empty ``verdict`` column for manual review
- <run>/gallery/*.png     crops of large unmatched predictions ("extra") and
                          missed labels, numbered to match objects.csv gallery_id
- summary.csv             one row per (run, feature)
- pairwise.csv            paired bootstrap differences between runs, per feature
- figures/*.png           cross-run figures used in notes/TrainingStatus.md
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from solarsight.analysis.diagnostics import (  # noqa: E402
    DEFAULT_TAUS,
    SPOCA_MIN_AREA_ARCSEC2,
    arcsec_per_pixel,
    load_run,
    paired_bootstrap,
    plateau_noise,
    predict,
    score_image,
    summarize_feature,
)
from solarsight.data.dataset import build_dataset  # noqa: E402

GALLERY_CHANNELS = {"coronal_hole": (193, 211, 304), "active_region": (171, 193, 94),
                    "filament": (304, 171, 193)}
LABEL_COLOR = {"coronal_hole": (0, 230, 255), "active_region": (255, 60, 230),
               "filament": (60, 255, 120)}
LABEL_COLOR_NAME = {"coronal_hole": "cyan", "active_region": "magenta", "filament": "green"}
PRED_COLOR = (255, 220, 0)
OBJECT_COLOR = (255, 40, 40)
ROWS_PER_SHEET = 10

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--runs", nargs="+", default=["all"], help="run names, or 'all'")
parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
parser.add_argument("--split", default="test", choices=["test", "validation"])
parser.add_argument("--out", type=Path, help="default: outputs/diagnostics/<split>")
parser.add_argument("--taus", type=float, nargs="+", default=list(DEFAULT_TAUS),
                    help="tolerances in 512-grid pixels (~4.8 arcsec each)")
parser.add_argument("--gallery-max", type=int, default=40,
                    help="max gallery objects per run, feature and kind")
parser.add_argument("--num-workers", type=int, default=8)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
out_root = args.out or Path("outputs/diagnostics") / args.split
taus = tuple(args.taus)
names = (sorted(p.parent.name for p in args.runs_dir.glob("*/best.pt"))
         if args.runs == ["all"] else args.runs)


# ---------------------------------------------------------------------------
# Gallery rendering


def _display(z: np.ndarray) -> np.ndarray:
    return (np.clip((z + 3.0) / 6.0, 0, 1) * 255).astype(np.uint8)


def _outline(rgb: np.ndarray, mask: np.ndarray, color, thickness: int = 1) -> None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, contours, -1, color, thickness)


def _crop_panel(z, label, pred, obj_mask, box, scale, feature, available) -> np.ndarray:
    x0, y0, x1, y1 = box
    if not available:
        panel = np.full(((y1 - y0) * scale, (x1 - x0) * scale, 3), 40, np.uint8)
        cv2.putText(panel, "missing", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return panel
    big = lambda a: cv2.resize(a[y0:y1, x0:x1].astype(np.uint8), None, fx=scale, fy=scale,  # noqa: E731
                               interpolation=cv2.INTER_NEAREST)
    gray = big(_display(z))
    rgb = np.repeat(gray[:, :, None], 3, axis=2).copy()
    _outline(rgb, big(label), LABEL_COLOR[feature], 1)
    _outline(rgb, big(pred), PRED_COLOR, 1)
    _outline(rgb, big(obj_mask), OBJECT_COLOR, 2)
    return rgb


def render_gallery(run, dataset, rows: pd.DataFrame, probabilities: dict, feature: str,
                   kind: str, out_dir: Path) -> None:
    """Sheets of ROWS_PER_SHEET objects: full-disk context + 3 channel crops each."""
    if rows.empty:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    f = list(run.data_config.features).index(feature)
    wavelengths = dataset.reader.wavelengths
    threshold = run.thresholds[feature]
    size = run.data_config.image_size
    s = size / 512
    for sheet, start in enumerate(range(0, len(rows), ROWS_PER_SHEET)):
        chunk = rows.iloc[start:start + ROWS_PER_SHEET]
        fig, axes = plt.subplots(len(chunk), 4, figsize=(12, 3.1 * len(chunk)), squeeze=False)
        for axrow, (_, obj) in zip(axes, chunk.iterrows()):
            item = dataset[int(obj["position"])]
            image = item["image"].numpy()
            valid = item["loss_mask"][f].numpy() > 0
            label = (item["target"][f].numpy() >= 0.5) & valid
            pred = (probabilities[int(obj["position"])][f].astype(np.float32) >= threshold) & valid
            ids = cv2.connectedComponents((label if kind == "missed" else pred).astype(np.uint8),
                                          connectivity=8)[1]
            obj_mask = ids == int(obj["component"])
            half = int(max(28 * s, 0.6 * max(obj["bbox_w"], obj["bbox_h"]) + 10 * s))
            cx, cy = int(obj["x"]), int(obj["y"])
            box = (max(cx - half, 0), max(cy - half, 0), min(cx + half, size),
                   min(cy + half, size))
            scale = max(1, int(round(200 / (2 * half))))
            # Context: full disk of the first gallery channel with the crop box.
            c0 = wavelengths.index(GALLERY_CHANNELS[feature][0])
            ctx = np.repeat(_display(image[c0])[:, :, None], 3, axis=2).copy()
            _outline(ctx, label, LABEL_COLOR[feature], max(1, int(s)))
            _outline(ctx, pred, PRED_COLOR, max(1, int(s)))
            cv2.rectangle(ctx, box[:2], (box[2] - 1, box[3] - 1), OBJECT_COLOR, max(2, int(2 * s)))
            axrow[0].imshow(ctx)
            axrow[0].set_title(f"#{int(obj['gallery_id'])}  {obj['sample_id']}", fontsize=9)
            for ax, wavelength in zip(axrow[1:], GALLERY_CHANNELS[feature]):
                c = wavelengths.index(wavelength)
                ax.imshow(_crop_panel(image[c], label, pred, obj_mask, box, scale, feature,
                                      bool(item["available"][c])))
                ax.set_title(f"{wavelength} Å", fontsize=9)
            axrow[1].set_xlabel(
                f"area {obj['area_arcsec2']:.0f} arcsec²   μ {obj['mu']:.2f}   "
                f"p_max {obj['prob_max']:.2f}   gap {obj['distance_to_other_px']:.0f} px",
                fontsize=8)
            for ax in axrow:
                ax.set_xticks([])
                ax.set_yticks([])
        what = "unlabelled detections" if kind == "extra" else "missed labels"
        color = LABEL_COLOR_NAME[feature]
        fig.suptitle(f"{run.name} — {feature} — {what}  (label {color}, prediction yellow, "
                     f"object red)", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / len(chunk)))
        fig.savefig(out_dir / f"{feature}_{kind}_{sheet + 1:02d}.png", dpi=80)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Per run


def diagnose(name: str) -> tuple[pd.DataFrame, dict]:
    run = load_run(args.runs_dir / name, device=device)
    dataset = build_dataset(run.data_config, args.split)
    features = list(run.data_config.features)
    wavelengths = dataset.reader.wavelengths
    run_dir = out_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {len(dataset)} {args.split} samples at {run.data_config.image_size} px, "
          f"thresholds {run.thresholds}", flush=True)

    records, objects, probabilities = [], [], {}
    for item in predict(run.model, dataset, device, batch_size=run.train_config.batch_size,
                        num_workers=args.num_workers,
                        mixed_precision=run.train_config.mixed_precision):
        probabilities[item["position"]] = item["probabilities"].astype(np.float16)
        channels = {w: item["image"][c] for c, w in enumerate(wavelengths)
                    if item["available"][c]}
        for f, feature in enumerate(features):
            if not item["loss_mask"][f].any():
                continue
            record, objs = score_image(item["probabilities"][f], item["target"][f],
                                       item["loss_mask"][f], run.thresholds[feature], taus,
                                       channels=channels)
            meta = {"sample_id": item["sample_id"], "year": int(item["sample_id"][:4]),
                    "feature": feature, "position": item["position"]}
            records.append({**meta, **record})
            objects += [{**meta, **o} for o in objs]

    per_image = pd.DataFrame(records)
    objs = pd.DataFrame(objects)
    objs["gallery_id"] = -1
    objs["verdict"] = ""
    per_image.to_csv(run_dir / "per_image.csv", index=False)

    result = {"run": name, "split": args.split, "image_size": run.data_config.image_size,
              "arcsec_per_px": arcsec_per_pixel(run.data_config.image_size),
              "taus_reference_px": list(taus),
              "taus_arcsec": [t * arcsec_per_pixel(512) for t in taus],
              "thresholds": run.thresholds, "checkpoint_epoch": run.epoch,
              "plateau": plateau_noise(run.run_dir / "history.csv", features,
                                       window=run.train_config.stop_window),
              "features": {}}
    for feature in features:
        rows = per_image[per_image["feature"] == feature]
        feature_objs = objs[objs["feature"] == feature]
        summary = summarize_feature(rows, feature_objs, feature, taus)
        if run.metrics is not None:
            split_key = "test" if args.split == "test" else "validation"
            summary["iou_metrics_json"] = run.metrics[split_key]["chosen"]["disk"][feature]["iou"]
        result["features"][feature] = summary

        # Gallery: the largest unmatched objects above the SPoCA minimum size.
        minimum = SPOCA_MIN_AREA_ARCSEC2.get(feature, 0.0)  # SPoCA has no filament class
        for kind, side in (("extra", "pred"), ("missed", "label")):
            pick = feature_objs[(feature_objs["kind"] == side) & ~feature_objs["matched"]
                                & (feature_objs["area_arcsec2"] >= minimum)]
            pick = pick.sort_values("area_arcsec2", ascending=False).head(args.gallery_max)
            start = int(objs["gallery_id"].max()) + 1
            objs.loc[pick.index, "gallery_id"] = range(start, start + len(pick))
            render_gallery(run, dataset, objs.loc[pick.index], probabilities, feature, kind,
                           run_dir / "gallery")

    objs.to_csv(run_dir / "objects.csv", index=False)
    (run_dir / "diagnostics.json").write_text(json.dumps(result, indent=2))
    del run
    torch.cuda.empty_cache()
    return per_image.assign(run=name), result


# ---------------------------------------------------------------------------
# Cross-run outputs


def summary_rows(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, result in results.items():
        for feature, s in result["features"].items():
            dec = s["error_decomposition"]["2"] if "2" in s["error_decomposition"] else {}
            rows.append({
                "run": name, "feature": feature, "images": s["images"],
                "image_size": result["image_size"],
                "iou": s["iou"], "iou_lo": s["iou_ci95"][0], "iou_hi": s["iou_ci95"][1],
                "iou_metrics_json": s.get("iou_metrics_json", np.nan),
                **{f"band_iou@{t}": v["mean"] for t, v in s["band_iou"].items()},
                **{f"surface_dice@{t}": v["mean"] for t, v in s["surface_dice"].items()},
                **{f"boundary_iou@{t}": v["mean"] for t, v in s["boundary_iou"].items()},
                "hd95_arcsec_median": s["hd95_px_median"] * result["arcsec_per_px"],
                "object_recall": s["objects"]["above_spoca_min"]["recall"],
                "object_precision": s["objects"]["above_spoca_min"]["precision"],
                "object_recall_all": s["objects"]["all"]["recall"],
                "object_precision_all": s["objects"]["all"]["precision"],
                **{f"err_{k}@2": v for k, v in dec.items()},
                "plateau_std": result["plateau"].get(f"val_iou_std_last_{feature}", np.nan),
                "selection_optimism": result["plateau"]["selection_optimism"],
            })
    return pd.DataFrame(rows)


def pairwise_rows(per_image: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature, group in per_image.groupby("feature"):
        scored = group[(group["tp"] + group["fp"] + group["fn"]) > 0]
        runs = sorted(scored["run"].unique())
        for metric in ("iou", "band_iou@2", "surface_dice@2"):
            table = scored.pivot(index="sample_id", columns="run", values=metric)
            for i, a in enumerate(runs):
                for b in runs[i + 1:]:
                    rows.append({"feature": feature, "metric": metric, "a": a, "b": b,
                                 **paired_bootstrap(table[a], table[b])})
    return pd.DataFrame(rows)


def figures(summary: pd.DataFrame, per_image: pd.DataFrame, results: dict, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    feats = ["coronal_hole", "active_region"]
    short = {"coronal_hole": "CH", "active_region": "AR", "filament": "FIL"}

    # 1. Tolerance curves.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, feature in zip(axes, feats):
        sub = summary[summary["feature"] == feature]
        for _, row in sub.iterrows():
            x = [0] + [t * 4.8 for t in taus]
            ax.plot(x, [row["iou"]] + [row[f"band_iou@{t:g}"] for t in taus], "-o", ms=3,
                    label=row["run"])
        ax.set_title(f"{short[feature]}: IoU ignoring a band ±τ around the label edge")
        ax.set_xlabel("τ (arcsec)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean per-image IoU")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "band_iou_vs_tau.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, feature in zip(axes, feats):
        sub = summary[summary["feature"] == feature]
        for _, row in sub.iterrows():
            ax.plot([t * 4.8 for t in taus], [row[f"surface_dice@{t:g}"] for t in taus], "-o",
                    ms=3, label=row["run"])
        ax.set_title(f"{short[feature]}: surface Dice (outline agreement within τ)")
        ax.set_xlabel("τ (arcsec)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean per-image surface Dice")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "surface_dice_vs_tau.png", dpi=110)
    plt.close(fig)

    # 2. Error decomposition at tau = 2.
    cats = ["fp_object", "fp_boundary", "fp_other", "fn_object", "fn_boundary", "fn_other"]
    colors = ["#c0392b", "#f1948a", "#fadbd8", "#1f618d", "#85c1e9", "#d6eaf8"]
    labels = ["FP: unlabelled object", "FP: boundary band", "FP: other",
              "FN: missed object", "FN: boundary band", "FN: other"]
    sub = summary.dropna(subset=["err_fp_object@2"]).sort_values(["feature", "run"])
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(sub) + 1.5))
    left = np.zeros(len(sub))
    ylabels = [f"{short[f]}  {r}" for f, r in zip(sub["feature"], sub["run"])]
    for cat, color, lab in zip(cats, colors, labels):
        values = sub[f"err_{cat}@2"].to_numpy()
        ax.barh(ylabels, values, left=left, color=color, label=lab)
        left += values
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of all error pixels (FP + FN), τ = 9.6 arcsec")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.3 / len(sub)))
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(fig_dir / "error_decomposition.png", dpi=110)
    plt.close(fig)

    # 3. IoU with bootstrap intervals, plain vs band-ignored.
    sub = summary.sort_values(["feature", "iou"])
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(sub) + 1.2))
    y = np.arange(len(sub))
    ax.errorbar(sub["iou"], y, xerr=[sub["iou"] - sub["iou_lo"], sub["iou_hi"] - sub["iou"]],
                fmt="o", color="#34495e", capsize=3,
                label="plain IoU (95% CI, bootstrap over weeks)")
    ax.plot(sub["band_iou@2"], y, "D", color="#e67e22", label="IoU ignoring ±9.6″ band")
    ax.set_yticks(y, [f"{short[f]}  {r}" for f, r in zip(sub["feature"], sub["run"])])
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel(f"mean per-image IoU ({args.split})")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "iou_intervals.png", dpi=110)
    plt.close(fig)

    # 4. Object recall / precision by size for every run.
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for col, feature in enumerate(feats):
        for name, result in results.items():
            if feature not in result["features"]:
                continue
            tables = result["features"][feature]["objects_by_size"]
            for row, kind in enumerate(("recall", "precision")):
                bins = tables[kind]
                axes[row, col].plot(list(bins), [b[kind] for b in bins.values()], "-o", ms=3,
                                    label=name)
        for row, kind in enumerate(("recall", "precision")):
            ax = axes[row, col]
            ax.set_title(f"{short[feature]} object {kind} by area (arcsec²)")
            ax.axvline(1 if feature == "active_region" else 2, color="gray", ls=":", lw=1)
            ax.tick_params(axis="x", labelsize=7)
            ax.grid(alpha=0.3)
    axes[0, 1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir / "objects_by_size.png", dpi=110)
    plt.close(fig)

    # 5. Per-image IoU vs labelled area for the multi-feature reference runs.
    ref = per_image[per_image["run"].isin(["unet_7ch_scratch"])]
    if not ref.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for feature, color in zip(feats, ["#17a589", "#a93226"]):
            rows = ref[ref["feature"] == feature]
            rows = rows[rows["label_px"] > 0]
            area = rows["label_px"] * arcsec_per_pixel(512) ** 2
            ax.scatter(area, rows["iou"], s=12, alpha=0.6, color=color, label=short[feature])
        ax.set_xscale("log")
        ax.set_xlabel("labelled area in image (arcsec²)")
        ax.set_ylabel("per-image IoU")
        ax.set_title("unet_7ch_scratch: images with little labelled area score worst")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "iou_vs_label_area.png", dpi=110)
        plt.close(fig)


all_per_image, results = [], {}
for name in names:
    frame, result = diagnose(name)
    all_per_image.append(frame)
    results[name] = result
per_image = pd.concat(all_per_image, ignore_index=True)
summary = summary_rows(results)
summary.to_csv(out_root / "summary.csv", index=False)
pairwise_rows(per_image).to_csv(out_root / "pairwise.csv", index=False)
figures(summary, per_image, results, out_root / "figures")

check = (summary["iou"] - summary["iou_metrics_json"]).abs().max()
print(f"\nmax |IoU recomputed - metrics.json| = {check:.2e}")
cols = ["run", "feature", "iou", "iou_lo", "iou_hi", "band_iou@2", "surface_dice@2",
        "object_recall", "object_precision", "err_fp_object@2", "err_fn_object@2", "plateau_std"]
with pd.option_context("display.width", 200, "display.precision", 3):
    print(summary[cols].to_string(index=False))
print(f"\nWrote {out_root}")
