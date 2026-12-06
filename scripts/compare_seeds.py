"""Compare training recipes ("arms") that were each trained with several seeds.

Reads the per-image test IoU that scripts/cross_evaluate.py writes next to its JSON
(``*.per_image.csv``: run, label_set, sample_id, iou) and groups the scored runs into arms,
one run per seed. For every label set it reports:

- per arm: each seed's test IoU (mean over images), the mean over seeds and their standard
  deviation (training variance on a fixed test set);
- per pair of arms, the difference of seed-averaged test IoU on the images both score, with two
  95% intervals:
  * ``seed_t``: Welch t interval from the per-seed means, test images held fixed. It answers
    "would retraining change the result on this test set?";
  * ``hier``: a two-level bootstrap that resamples calendar months (neighbouring days show the
    same holes, as in cross_evaluate.py) and, independently, seeds within each arm. It answers
    "does the result hold for new training runs and new months?". With 5 seeds a bootstrap
    understates the seed variance by about (n - 1) / n, so read it alongside ``seed_t``.

Run from the repository root, after cross_evaluate.py has scored every run:

    python scripts/compare_seeds.py outputs/cross_eval/<name>.per_image.csv

Arms default to the 2026-12-02 seed sweep (SCSS specialist, NSSC specialist on nssc_v2, the
two outputs of the heads model, the shared model; seeds 42-46). Give others with
``--arm NAME=run1,run2,...`` (a multi-output run's output as ``run:output``).
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = (42, 43, 44, 45, 46)
DEFAULT_ARMS = {
    "scss_specialist": ["all7_ch"] + [f"all7_ch_s{s}" for s in SEEDS[1:]],
    "nssc_specialist": [f"nssc_ch_v2_s{s}" for s in SEEDS],
    "heads_scss_output": [f"scss_nssc_heads_s{s}:coronal_hole" for s in SEEDS],
    "heads_nssc_output": [f"scss_nssc_heads_s{s}:coronal_hole_nssc" for s in SEEDS],
    "shared": [f"scss_nssc_shared_s{s}" for s in SEEDS],
}
BOOTSTRAP = 4000

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("per_image", type=Path, help="*.per_image.csv from cross_evaluate.py")
parser.add_argument("--arm", action="append", metavar="NAME=RUN,RUN,...",
                    help="an arm and its runs, one per seed (default: the 2026-12-02 sweep)")
parser.add_argument("--out", type=Path, help="JSON output (default: next to the input)")
parser.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
args = parser.parse_args()

arms = DEFAULT_ARMS
if args.arm:
    arms = {}
    for spec in args.arm:
        name, runs = spec.split("=", 1)
        arms[name] = runs.split(",")

table = pd.read_csv(args.per_image)
missing = sorted({r for runs in arms.values() for r in runs} - set(table["run"]))
if missing:
    raise SystemExit(f"not scored in {args.per_image}: {missing}")


def seed_matrix(wide: pd.DataFrame, runs: list[str], images: pd.Index) -> np.ndarray:
    """(seeds, images) per-image IoU."""
    return wide.loc[images, runs].to_numpy().T


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """95% Welch t interval for mean(a) - mean(b)."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.975, df) * se
    diff = a.mean() - b.mean()
    return float(diff - half), float(diff + half)


def hierarchical(a: np.ndarray, b: np.ndarray, months: np.ndarray,
                 rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of seed-averaged (a - b) resampling months and, independently, seeds."""
    labels = np.unique(months)
    member = [np.flatnonzero(months == m) for m in labels]
    boot = np.empty(BOOTSTRAP)
    for i in range(BOOTSTRAP):
        sa = rng.integers(0, len(a), len(a))
        sb = rng.integers(0, len(b), len(b))
        diff = a[sa].mean(axis=0) - b[sb].mean(axis=0)  # per image
        picks = np.concatenate([member[j] for j in rng.integers(0, len(labels), len(labels))])
        boot[i] = diff[picks].mean()
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(low), float(high)


rng = np.random.default_rng(args.seed)
report = {"input": str(args.per_image), "arms": arms, "bootstrap": BOOTSTRAP, "label_sets": {}}
for label_set, sub in table.groupby("label_set"):
    wide = sub.pivot(index="sample_id", columns="run", values="iou")
    summary = {}
    for name, runs in arms.items():
        images = wide[runs].dropna().index
        per_seed = seed_matrix(wide, runs, images).mean(axis=1)
        summary[name] = {"per_seed": dict(zip(runs, per_seed.round(4).tolist())),
                         "mean": float(per_seed.mean()), "sd": float(per_seed.std(ddof=1)),
                         "seeds": len(runs), "images": int(len(images))}
    pairs = {}
    for first, second in combinations(arms, 2):
        images = wide[arms[first] + arms[second]].dropna().index
        a = seed_matrix(wide, arms[first], images)
        b = seed_matrix(wide, arms[second], images)
        months = np.array([s[:7] for s in images])  # sample ids start YYYY_MM
        diff = float(a.mean() - b.mean())
        pairs[f"{first} - {second}"] = {
            "mean": diff,
            "seed_t": welch(a.mean(axis=1), b.mean(axis=1)),
            "hier": hierarchical(a, b, months, rng),
            "images": int(len(images)), "months": int(len(np.unique(months))),
        }
    report["label_sets"][label_set] = {"arms": summary, "differences": pairs}

out = args.out or args.per_image.with_name(
    args.per_image.name.replace(".per_image.csv", ".seeds.json"))
out.write_text(json.dumps(report, indent=2))

for label_set, part in report["label_sets"].items():
    print(f"\n=== test IoU on {label_set} labels (mean of per-image IoU, disk, own thresholds)")
    for name, s in part["arms"].items():
        seeds = " ".join(f"{v:.3f}" for v in s["per_seed"].values())
        print(f"  {name:20s} {s['mean']:.4f} +- {s['sd']:.4f} (sd, {s['seeds']} seeds)  [{seeds}]")
    print("  differences (95%: seed-only Welch t | months + seeds bootstrap)")
    for pair, d in part["differences"].items():
        flag = lambda lo, hi: "*" if lo > 0 or hi < 0 else " "  # noqa: E731
        print(f"  {pair:42s} {d['mean']:+.4f}  [{d['seed_t'][0]:+.4f}, {d['seed_t'][1]:+.4f}]"
              f"{flag(*d['seed_t'])} | [{d['hier'][0]:+.4f}, {d['hier'][1]:+.4f}]"
              f"{flag(*d['hier'])}")
print(f"\nwrote {out}")
