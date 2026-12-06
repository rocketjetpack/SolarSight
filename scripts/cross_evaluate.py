"""Score coronal-hole models on every label set's test split (SCSS-Net and NSSC).

A run's metrics.json scores it only on the test split of the labels it was trained on, so
runs trained on different label sets can't be compared from those files. This script scores
every run on every label set, with each run's own input settings (the caches must share one
normalisation, which is checked), and reports:

- test IoU, whole disk and central disk, at two thresholds: the one the run chose on its own
  validation split (what it would be used with), and the one best on the target label set's
  validation split (removes a difference in how large the label sets draw holes);
- test IoU by year, at the run's own threshold;
- paired differences between runs on each label set, with 95% intervals from a bootstrap
  over calendar months (neighbouring days show the same holes, so days aren't independent);
- the test frames both label sets label for coronal holes (same frame time within an hour),
  scored against each label set, and how well the two label sets agree on those frames;
- leakage: test samples on a training day of the run, or within two days of one (a fine-tuned
  run's training days include those of the run it started from, see --init-from; a combined
  run's, those of every cache it trained on).

A run trained on several caches at once (DataConfig.extra_caches) with one coronal-hole output
per label set (e.g. coronal_hole and coronal_hole_nssc) is scored once per output, as
``run:output``; with one shared output it is scored as ``run``.

Run from the repository root:

    python scripts/cross_evaluate.py --runs all7_ch nssc_ch_s42 nssc_ch_s43

Writes outputs/cross_eval/cross_eval_<timestamp>.json (plus .per_image.csv: each scored run's
per-image test IoU on each label set) and prints the tables.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from solarsight.analysis.diagnostics import load_run
from solarsight.analysis.evaluate import evaluate
from solarsight.data.dataset import ScssNetDataset
from solarsight.data.dataset import input_constants as constants_of
from solarsight.preprocessing.geometry import mu_grid
from solarsight.training.metrics import CENTRAL_MU, REGIONS, summarize_counts

FEATURE = "coronal_hole"
DEFAULT_LABEL_SETS = {"scss": "data/processed/scss_net_v2", "nssc": "data/processed/nssc_v2"}
MATCH_HOURS = 1.0  # test samples of two label sets within this are the same frame
NEAR_DAYS = 2.0  # a test sample this close to a training sample shows the same holes
BOOTSTRAP = 2000

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--runs", nargs="+", required=True, help="run names under --runs-dir")
parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
parser.add_argument("--label-sets", nargs="+", metavar="NAME=CACHE",
                    help="label sets to score on (default: scss and nssc)")
parser.add_argument("--out", type=Path, help="JSON output (default: outputs/cross_eval/...)")
parser.add_argument("--num-workers", type=int, help="data-loader workers (default: the run's)")
parser.add_argument("--batch-size", type=int, default=16)
args = parser.parse_args()

label_sets = dict(DEFAULT_LABEL_SETS)
if args.label_sets:
    label_sets = dict(item.split("=", 1) for item in args.label_sets)
label_sets = {name: Path(cache) for name, cache in label_sets.items()}
device = "cuda" if torch.cuda.is_available() else "cpu"


def seconds(times: pd.Series) -> np.ndarray:
    """UTC times as integer seconds."""
    return times.dt.tz_convert(None).to_numpy().astype("datetime64[s]").astype(np.int64)


def samples(cache: Path) -> pd.DataFrame:
    table = pd.read_parquet(cache / "samples.parquet")
    table["t"] = pd.to_datetime(table["time"], utc=True)
    return table


def input_constants(cache: Path) -> dict:
    return constants_of(json.loads((cache / "preprocess_config.json").read_text()))


def label_set_of(cache: Path) -> str | None:
    for name, path in label_sets.items():
        if path.resolve() == Path(cache).resolve():
            return name
    return None


def run_caches(data: dict) -> list[Path]:
    """The caches a run trained on (its data config as saved in config.yaml)."""
    return [Path(data["cache"])] + [Path(e["cache"]) for e in data.get("extra_caches", [])]


def training_samples(run_dir: Path) -> pd.DataFrame:
    """Training samples of a run (from every cache it trained on) and of every run it was
    fine-tuned from (init_from)."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    table = pd.concat([samples(c).query("split == 'train'") for c in run_caches(config["data"])],
                      ignore_index=True)
    parent = (config.get("init_from") or {}).get("run")
    if parent:
        table = pd.concat([table, training_samples(Path(parent))], ignore_index=True)
    return table


def leakage(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Test samples on a training day, or within NEAR_DAYS of a training sample."""
    train_times = np.sort(seconds(train["t"]))
    test_times = seconds(test["t"])
    position = np.searchsorted(train_times, test_times)
    gaps = []
    for t, p in zip(test_times, position):
        near = [abs(t - train_times[i]) for i in (p - 1, p) if 0 <= i < len(train_times)]
        gaps.append(min(near) / 86400 if near else np.inf)
    gaps = np.array(gaps)
    same_day = set(train["t"].dt.date) & set(test["t"].dt.date)
    return {"test_samples": len(test),
            "on_a_training_day": int(test["t"].dt.date.isin(same_day).sum()),
            f"within_{NEAR_DAYS:g}_days": int((gaps <= NEAR_DAYS).sum()),
            "nearest_training_sample_days": float(gaps.min()) if len(gaps) else None}


def matched_frames(a: pd.DataFrame, b: pd.DataFrame) -> list[tuple[str, str, float]]:
    """(sample_id in a, sample_id in b, hours apart) for each sample of a with a sample of b
    within MATCH_HOURS (the nearest one)."""
    b = b.sort_values("t")
    b_times = seconds(b["t"])
    pairs = []
    for sample_id, t in zip(a["sample_id"], seconds(a["t"])):
        p = np.searchsorted(b_times, t)
        near = [i for i in (p - 1, p) if 0 <= i < len(b_times)]
        if not near:
            continue
        i = min(near, key=lambda i: abs(b_times[i] - t))
        hours = (b_times[i] - t) / 3600
        if abs(hours) <= MATCH_HOURS:
            pairs.append((sample_id, b["sample_id"].iloc[i], float(hours)))
    return pairs


def per_image_iou(metrics, threshold: float, region: str = "disk") -> pd.Series:
    k = metrics._threshold_index(threshold)
    values = {}
    for row in metrics.rows:
        if row["feature"] != FEATURE or row["region"] != region:
            continue
        tp, fp, fn = row["counts"][k]
        if tp + fp + fn > 0:
            values[row["sample_id"]] = tp / (tp + fp + fn)
    return pd.Series(values, dtype=float)


def paired_difference(a: pd.Series, b: pd.Series, rng: np.random.Generator) -> dict:
    """Mean of a - b over the images both score, with a 95% interval from resampling months."""
    common = a.index.intersection(b.index)
    diff = (a[common] - b[common]).to_numpy()
    months = np.array([s[:7] for s in common])  # sample ids start YYYY_MM
    groups = [diff[months == m] for m in np.unique(months)]
    sums = np.array([g.sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    draws = rng.integers(0, len(groups), size=(BOOTSTRAP, len(groups)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(diff.mean()), "low": float(low), "high": float(high),
            "images": int(len(diff)), "months": int(len(groups))}


# ---------------------------------------------------------------------------------------------

constants = {name: input_constants(cache) for name, cache in label_sets.items()}
tables = {name: samples(cache) for name, cache in label_sets.items()}
datasets: dict[tuple, ScssNetDataset] = {}


class OneOutput(torch.nn.Module):
    """One output channel of a multi-output model, as a single-output model."""

    def __init__(self, model: torch.nn.Module, index: int):
        super().__init__()
        self.model, self.index = model, index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)[:, self.index : self.index + 1]


def dataset(name: str, split: str, config) -> ScssNetDataset:
    config = config.model_copy(update={"cache": label_sets[name], "features": [FEATURE],
                                       "extra_caches": []})
    key = (name, split, config.model_dump_json())
    if key not in datasets:
        datasets[key] = ScssNetDataset(label_sets[name], split, config)
    return datasets[key]


report = {"label_sets": {k: str(v) for k, v in label_sets.items()}, "runs": {},
          "created_at": datetime.now().isoformat(timespec="seconds")}
per_image = {}  # (run, label set) -> per-image test IoU at the run's own threshold
first_data_config = None


def score_output(scored: str, output: str, model: torch.nn.Module, own_threshold: float,
                 epoch: int, trained_on: str, own_cache: Path, own_constants: dict,
                 own_train: pd.DataFrame, data_config, train_config) -> None:
    """Score one coronal-hole output of a run on every label set; adds report["runs"][scored]."""
    entry = {"trained_on": trained_on, "output": output, "epoch": epoch,
             "own_threshold": own_threshold, "label_sets": {}}
    for name in label_sets:
        if constants[name] != own_constants:
            raise SystemExit(f"{scored}: {label_sets[name]} normalises inputs differently "
                             f"from {own_cache}; its inputs wouldn't be what the run saw")
        val = evaluate(model, dataset(name, "validation", data_config), train_config,
                       device, batch_size=args.batch_size)
        test = evaluate(model, dataset(name, "test", data_config), train_config,
                        device, batch_size=args.batch_size)
        target_threshold = val.best_thresholds()[FEATURE]
        result = {
            "target_validation_threshold": target_threshold,
            "leakage": leakage(own_train, tables[name].query("split == 'test'")),
        }
        for label, threshold in (("own", own_threshold), ("target_validation", target_threshold),
                                 ("t0.5", 0.5)):
            result[f"test_{label}"] = {
                region: test.summary(threshold, region=region)[FEATURE] for region in REGIONS}
        result["test_by_year_own"] = {
            str(year): test.summary(own_threshold, year=year)[FEATURE] for year in test.years()}
        entry["label_sets"][name] = result
        entry["_test_metrics_" + name] = test  # for the shared frames; dropped before saving
        per_image[scored, name] = per_image_iou(test, own_threshold)
        print(f"{scored} on {name}: test IoU {result['test_own']['disk']['iou']:.3f} "
              f"(threshold {own_threshold}), {result['test_target_validation']['disk']['iou']:.3f}"
              f" (threshold {target_threshold})", flush=True)
    report["runs"][scored] = entry

for run_name in args.runs:
    run = load_run(args.runs_dir / run_name, device=device)
    first_data_config = first_data_config or run.data_config
    features = list(run.data_config.features)
    outputs = [f for f in features if f.startswith(FEATURE)]
    if not outputs:
        raise SystemExit(f"{run_name}: features {features}; no {FEATURE} output to score")
    train_config = run.train_config
    if args.num_workers is not None:
        train_config = train_config.model_copy(update={"num_workers": args.num_workers})
    caches = run_caches(json.loads(run.data_config.model_dump_json()))
    own_cache = caches[0]
    trained_on = "+".join(label_set_of(c) or str(c) for c in caches)
    own_constants = input_constants(own_cache)
    own_train = training_samples(args.runs_dir / run_name)
    for output in outputs:
        scored = run_name if len(outputs) == 1 else f"{run_name}:{output}"
        model = run.model
        if len(features) > 1:
            model = OneOutput(run.model, features.index(output))
        score_output(scored, output, model, run.thresholds[output], run.epoch, trained_on,
                     own_cache, own_constants, own_train, run.data_config, train_config)
    del run
    torch.cuda.empty_cache()
scored_runs = list(report["runs"])

# Frames both label sets cover: scores against each set, and the sets' agreement.
names = list(label_sets)
shared = {}
if len(names) == 2:
    a_name, b_name = names
    labelled = f"split == 'test' and has_{FEATURE}"  # frames scored for this feature
    pairs = matched_frames(tables[a_name].query(labelled), tables[b_name].query(labelled))
    shared = {"pairs": len(pairs),
              "hours_apart_max": max((abs(h) for *_, h in pairs), default=None),
              "runs": {}, "label_agreement": {}}
    for run_name, entry in report["runs"].items():
        shared["runs"][run_name] = {}
        for name, ids in ((a_name, [p[0] for p in pairs]), (b_name, [p[1] for p in pairs])):
            sub = entry["_test_metrics_" + name].subset(ids)
            threshold = entry["own_threshold"]
            shared["runs"][run_name][name] = {
                region: sub.summary(threshold, region=region)[FEATURE] for region in REGIONS}
    # Agreement of the label sets with each other (b's labels scored against a's), on the
    # pixels both score; the first run's data config only decides the grid size.
    sets = {n: dataset(n, "test", first_data_config) for n in names}
    position = {n: {sid: k for k, sid in enumerate(
        d.reader.samples["sample_id"].to_numpy()[d.indices])} for n, d in sets.items()}
    central = None
    counts = {region: [] for region in REGIONS}
    for a_id, b_id, _ in pairs:
        a_item = sets[a_name][position[a_name][a_id]]
        b_item = sets[b_name][position[b_name][b_id]]
        if central is None:
            central = torch.from_numpy(mu_grid(a_item["target"].shape[-1]) > CENTRAL_MU)
        reference = a_item["target"][0] >= 0.5
        other = b_item["target"][0] >= 0.5
        both = (a_item["loss_mask"][0] > 0) & (b_item["loss_mask"][0] > 0)
        for region in REGIONS:
            m = both & central if region == "central" else both
            counts[region].append([int((other & reference & m).sum()),
                                   int((other & ~reference & m).sum()),
                                   int((~other & reference & m).sum())])
    shared["label_agreement"] = {
        "reference": a_name, "scored": b_name,
        **{region: summarize_counts(np.array(c).reshape(-1, 3)) for region, c in counts.items()}}
report["shared_test_frames"] = shared

rng = np.random.default_rng(0)
report["paired_differences"] = {}
for name in label_sets:
    diffs = {}
    for i, first in enumerate(scored_runs):
        for second in scored_runs[i + 1:]:
            diffs[f"{first} - {second}"] = paired_difference(
                per_image[first, name], per_image[second, name], rng)
    report["paired_differences"][name] = diffs

for entry in report["runs"].values():
    for key in [k for k in entry if k.startswith("_")]:
        del entry[key]
out = args.out or Path("outputs/cross_eval") / f"cross_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2))
# Per-image test IoU (disk, each run's own threshold) behind the paired differences, for
# analyses across runs such as seed spreads (scripts/compare_seeds.py).
pd.DataFrame(
    [{"run": run, "label_set": name, "sample_id": sample_id, "iou": value}
     for (run, name), series in per_image.items() for sample_id, value in series.items()]
).to_csv(out.with_suffix(".per_image.csv"), index=False)

# ---------------------------------------------------------------------------------------------
# Tables

width = max(len(r) for r in scored_runs) + 2


def row(label, cells):
    return f"{label:<{width}}" + "".join(f"{c:>26}" for c in cells)


print("\nTest IoU, mean per image (own threshold / threshold best on the label set's validation)")
for region in REGIONS:
    print(f"\n{region}")
    print(row("run", [f"{n} labels" for n in names] + ["trained on"]))
    for run_name, entry in report["runs"].items():
        cells = []
        for name in names:
            r = entry["label_sets"][name]
            cells.append(f"{r['test_own'][region]['iou']:.3f} / "
                         f"{r['test_target_validation'][region]['iou']:.3f} "
                         f"({entry['own_threshold']:.1f}/{r['target_validation_threshold']:.1f})")
        print(row(run_name, cells + [entry["trained_on"]]))

print("\nWhole disk, own threshold: precision / recall / median area ratio (predicted / labelled)")
print(row("run", [f"{n} labels" for n in names]))
for run_name, entry in report["runs"].items():
    print(row(run_name, [
        "{precision:.2f} / {recall:.2f} / {area_ratio:.2f}".format(
            **entry["label_sets"][n]["test_own"]["disk"]) for n in names]))

print("\nTest IoU by year, whole disk, own threshold (images)")
years = sorted({y for e in report["runs"].values() for n in names
                for y in e["label_sets"][n]["test_by_year_own"]})
columns = [(r, n) for r in scored_runs for n in names]
column_width = max(26, max(len(f"{r} {n}") for r, n in columns) + 2)
print(f"{'year':<6}" + "".join(f"{r + ' ' + n:>{column_width}}" for r, n in columns))
for year in years:
    cells = []
    for r, n in columns:
        s = report["runs"][r]["label_sets"][n]["test_by_year_own"].get(year)
        cells.append(f"{s['iou']:.3f} ({s['images']})" if s else "-")
    print(f"{year:<6}" + "".join(f"{c:>{column_width}}" for c in cells))

print("\nPaired differences in test IoU (whole disk, own thresholds), 95% interval over months")
for name, diffs in report["paired_differences"].items():
    for pair, d in diffs.items():
        print(f"  {name} labels  {pair:<{2 * width + 3}} {d['mean']:+.3f} "
              f"[{d['low']:+.3f}, {d['high']:+.3f}]  ({d['images']} images, {d['months']} months)")

if shared:
    print(f"\nShared test frames: {shared['pairs']} (within {MATCH_HOURS:g} h; "
          f"max {shared['hours_apart_max']:.2f} h apart)")
    print(row("", [f"vs {n} labels ({region})" for region in REGIONS for n in names]))
    for run_name, scores in shared["runs"].items():
        print(row(run_name, [f"{scores[n][region]['iou']:.3f}" for region in REGIONS
                             for n in names]))
    agreement = shared["label_agreement"]
    print(f"Label sets against each other ({agreement['scored']} scored against "
          f"{agreement['reference']}): " + "; ".join(
              f"{region} IoU {agreement[region]['iou']:.3f}, area ratio "
              f"{agreement[region]['area_ratio']:.2f}" for region in REGIONS))

print("\nLeakage: test samples on a training day of the run / within "
      f"{NEAR_DAYS:g} days of one / nearest (days)")
for run_name, entry in report["runs"].items():
    print(row(run_name, ["{on_a_training_day} / {within} / {nearest:.1f}".format(
        on_a_training_day=entry["label_sets"][n]["leakage"]["on_a_training_day"],
        within=entry["label_sets"][n]["leakage"][f"within_{NEAR_DAYS:g}_days"],
        nearest=entry["label_sets"][n]["leakage"]["nearest_training_sample_days"])
        for n in names]))
print(f"\nWrote {out}")
