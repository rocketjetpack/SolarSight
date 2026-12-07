"""Statistics and review sheets for a coronal-hole track catalogue (scripts/track_holes.py).

    python scripts/track_report.py outputs/tracks/scss_nssc_heads_s42 --review 2286 2298

Writes <catalogue>/report/:
- summary.md: birth and death kinds, passage lengths, merges, the central-meridian symmetry
  of births and deaths seen on the disk, and a table per year;
- figures: cmd_symmetry.png (where on the disk holes are first and last seen), per_year.png;
- review/CR<n>.png: every day of each Carrington rotation in --review, AIA 193 Å with each
  tracked hole outlined in its track's colour and labelled (MMDD-NN of its ID);
- strips.png: a few random tracks, day by day, cropped around the hole.

Statistics leave out transients and polar caps unless stated. Tracks of model predictions,
not observations.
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

from solarsight.tracking.objects import find_holes  # noqa: E402
from solarsight.tracking.sources import StoredPredictions  # noqa: E402
from solarsight.tracking.store import Tracks  # noqa: E402

PALETTE = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#42d4f4", "#f032e6",
           "#bfef45", "#fabed4", "#dcbeff", "#ffd8b1", "#aaffc3"]

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("catalogue", type=Path)
parser.add_argument("--daily", type=Path, default=Path("data/processed/daily_v2"))
parser.add_argument("--review", type=int, nargs=2, metavar=("FIRST_CR", "LAST_CR"))
parser.add_argument("--strips", type=int, default=8, help="random tracks drawn day by day")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

tracks = Tracks.load(args.catalogue)
source = StoredPredictions(args.daily, tracks.info["source"]["predictions"][12:-4])
by_date = source.samples.set_index("date")
processed = by_date.loc[tracks.info["first"]:tracks.info["last"]].index
processed = processed[~processed.isin(tracks.info["skipped"])]
out = args.catalogue / "report"
out.mkdir(parents=True, exist_ok=True)
t, obs, events, links = tracks.tracks, tracks.observations, tracks.events, tracks.links
holes = t[t["kind"] == "hole"]
kept = tracks.select()
lines = [f"# Coronal-hole tracks: {args.catalogue.name}", "",
         f"{tracks.info['first']} to {tracks.info['last']}; parameters "
         f"{tracks.info['parameter_hash']}; model predictions, not observations.", "",
         f"- hole tracks: {len(holes):,}, of which transient (seen on fewer than "
         f"{tracks.info['config']['transient_observations']} days): "
         f"{int(holes['transient'].sum()):,} ({holes['transient'].mean():.0%}); still open: "
         f"{int(holes['open'].sum())}",
         f"- polar-cap tracks: {int((t['kind'] == 'cap').sum())}; holes ever attached to a cap: "
         f"{int(holes['attached_to_cap'].sum()):,}",
         f"- days skipped as unusable: {len(tracks.info['skipped'])}", ""]


def markdown(frame: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    """A DataFrame as a markdown table (index first)."""
    def cell(v):
        return fmt.format(v) if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else v

    head = [frame.index.name or "", *map(str, frame.columns)]
    rows = [[str(i), *(str(cell(v)) for v in row)] for i, row in
            zip(frame.index, frame.astype(object).itertuples(index=False), strict=True)]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(r) + " |" for r in rows)])


def table(series: pd.Series, name: str) -> list[str]:
    counts = series.value_counts()
    rows = [f"| {name} | tracks | share |", "|---|---:|---:|"]
    rows += [f"| {k} | {v:,} | {v / counts.sum():.0%} |" for k, v in counts.items()]
    return rows + [""]


lines += ["## Births and deaths (non-transient hole tracks)", ""]
lines += table(kept["birth"], "birth") + table(kept["death"], "death")
pairs = pd.crosstab(kept["birth"], kept["death"])
lines += ["Birth (rows) by death (columns):", "", markdown(pairs), ""]

complete = kept[(kept["birth"] == "rotated_in") & (kept["death"] == "rotated_out")]
on_disk = kept[(kept["birth"] == "appeared") & (kept["death"] == "disappeared")]


def spread(x: pd.Series) -> str:
    if not len(x):
        return "none"
    q = x.quantile([0.25, 0.5, 0.75])
    return f"median {q[0.5]:.0f} days (IQR {q[0.25]:.0f}–{q[0.75]:.0f}; n = {len(x):,})"


lines += ["## Lengths", "",
          f"- full passages (rotated in and out): observed {spread(complete['observed_days'])}",
          f"- appeared and disappeared on the disk: span {spread(on_disk['span_days'])}",
          f"- all non-transient: span {spread(kept['span_days'])}", "",
          "Spans run from the first to the last day the model outlined the hole.", ""]


# Where on the disk holes appear and disappear. Real formation and decay would be spread
# evenly in central-meridian distance; the model's view piles appearances up in the east and
# disappearances in the west.
def where(x: pd.Series, side: str) -> str:
    share = (x < 0).mean() if side == "east" else (x > 0).mean()
    return f"mean CMD {x.mean():+.1f}°, {side} of the CM {share:.0%} (n = {len(x):,})"


appeared = kept[kept["birth"] == "appeared"]
gone = kept[kept["death"] == "disappeared"]
west_births, east_deaths = int((appeared["first_lon"] > 0).sum()), int(
    (gone["last_lon"] < 0).sum())
dark = appeared["dark_before"].dropna()


def east(selected: pd.Series) -> float:
    return float((appeared.loc[dark.index[selected], "first_lon"] < 0).mean())


lines += ["## Where holes appear and disappear on the disk", "",
          "Real formation and decay would be spread evenly in central-meridian distance (CMD).",
          "",
          f"- appeared: {where(appeared['first_lon'], 'east')}",
          f"- disappeared: {where(gone['last_lon'], 'west')}",
          f"- if real formation were even across the disk, about {2 * west_births:,} of the "
          f"{len(appeared):,} appearances would be formation (twice the {west_births} west of "
          f"the CM), and about {2 * east_deaths:,} of the {len(gone):,} disappearances decay "
          "(twice those east of it). Rough: needing 3 days in view thins western "
          "appearances, and model flicker adds to them.",
          f"- darkness of an appearing hole's region the day before, over its darkness at "
          f"birth: median {dark.median():.2f} (n = {len(dark):,}); appearances with the "
          f"region already half as dark are {(dark >= 0.5).mean():.0%}, and they are as "
          f"east-heavy as the rest ({east(dark >= 0.5):.0%} vs {east(dark < 0.5):.0%} east).",
          ""]
fig, ax = plt.subplots(figsize=(7, 3.6))
bins = np.arange(-90, 91, 10)
ax.hist(appeared["first_lon"], bins=bins, histtype="step", linewidth=1.6, color="#338ced",
        label="first seen: appeared on the disk")
ax.hist(-gone["last_lon"], bins=bins, histtype="step", linewidth=1.6, color="#e76624",
        linestyle="--", label="last seen: disappeared on the disk (mirrored: −CMD)")
ax.set_xlabel("central-meridian distance (°; east negative)")
ax.set_ylabel("tracks (non-transient)")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Where the model starts and stops outlining holes", fontsize=10)
fig.tight_layout()
fig.savefig(out / "cmd_symmetry.png", dpi=130)
plt.close(fig)

# Merges.
merge_events = events[events["event"] == "merge"]
merged_deaths = holes[holes["death"] == "merged"]
separated = events[events["event"] == "separate"]
rejoined = holes[holes["death"] == "rejoined"]
lines += ["## Merges and splits", "",
          f"- merge events (per track): {len(merge_events):,}; separations afterwards: "
          f"{len(separated):,}; tracks ended by a lasting merge: {len(merged_deaths):,}",
          f"- splits: {int((events['event'] == 'split').sum()):,}; split pieces that rejoined "
          f"within {tracks.info['config']['rejoin_days']} days: {len(rejoined):,}", ""]

# Per year.
obs_seen = obs[obs["status"].isin(["observed", "merged"]) & (obs["kind"] == "hole")]
chosen = links[links["linked"]]
year = lambda s: s.str[:4]  # noqa: E731
processed_dates = pd.Series(processed)
days = processed_dates.groupby(year(processed_dates)).size()
per_year = pd.DataFrame({
    "days": days,
    "hole tracks born": holes.groupby(year(holes["first_seen"])).size(),
    "transient": holes.groupby(year(holes["first_seen"]))["transient"].mean(),
    "holes per day": obs_seen.groupby(year(obs_seen["date"])).size() / days,
    "median link overlap": chosen.groupby(year(chosen["date"]))["fraction"].median(),
    "merges per day": merge_events.groupby(year(merge_events["date"])).size() / days,
    "splits per day": events[events["event"] == "split"].groupby(
        year(events["date"])).size() / days,
}).fillna(0)
lines += ["## Per year", "", markdown(per_year), ""]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, column in zip(axes, ["transient", "median link overlap", "merges per day"],
                      strict=True):
    ax.plot(per_year.index.astype(int), per_year[column], marker="o", color="#333333")
    ax.set_title(column, fontsize=10)
    ax.set_ylim(bottom=0)
fig.tight_layout()
fig.savefig(out / "per_year.png", dpi=130)
plt.close(fig)
(out / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ------------------------------------------------------------------ pictures
images = np.load(args.daily / "images.npy", mmap_mode="r")
wavelengths = json.loads((args.daily / "preprocess_config.json").read_text())["wavelengths"]
c193 = wavelengths.index(193)
config = tracks.info["config"]
ids_by_day = {d: g for d, g in obs_seen.groupby("date")}


def colour(track_id: str) -> str:
    return PALETTE[sum(map(ord, track_id)) % len(PALETTE)]


def short(track_id: str) -> str:
    return track_id.split("-")[1] if track_id.startswith("PCH") else track_id[7:]


def day_picture(date: str):
    """193 Å at 512 px, the hole labels of that day and {object: track ids}."""
    row = by_date.loc[date]
    image = cv2.resize(np.asarray(images[row["sample_index"], c193]), (512, 512),
                       interpolation=cv2.INTER_AREA)
    frame = next(source.frames(date, date))
    holemap = find_holes(frame.probabilities, frame.features, frame.thresholds, frame.b0_deg,
                         frame.l0_deg, min_area=config["min_area_msh"],
                         core_mu=config["core_mu"], polar_lat=config["polar_lat"],
                         cap_lat=config["cap_lat"])
    g = ids_by_day.get(date)
    owners = {} if g is None else g.groupby("object")["track_id"].apply(list).to_dict()
    return image, holemap, owners


def draw(ax, image, holemap, owners, title, box=None):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
    centres = np.arange(512)
    for _, hole in holemap.table.iterrows():
        ids = owners.get(int(hole["object"]), [])
        if not ids:
            continue
        mask = (holemap.labels == hole["object"]).astype(np.float32)
        ax.contour(centres, centres, mask, levels=[0.5], colors=[colour(ids[0])],
                   linewidths=0.9)
        if box is None:
            ax.text(hole["x"], hole["y"], "+".join(short(i) for i in ids), color=colour(ids[0]),
                    fontsize=5.5, ha="center", va="center", fontweight="bold")
    if box is not None:
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[3], box[2])
    ax.set_title(title, fontsize=6.5, pad=2)
    ax.set_axis_off()


if args.review:
    from sunpy.coordinates.sun import carrington_rotation_time

    review = out / "review"
    review.mkdir(exist_ok=True)
    for cr in range(args.review[0], args.review[1] + 1):
        start = pd.Timestamp(carrington_rotation_time(cr).to_datetime()).normalize()
        end = pd.Timestamp(carrington_rotation_time(cr + 1).to_datetime()).normalize()
        dates = [f"{d:%Y-%m-%d}" for d in pd.date_range(start, end - pd.Timedelta(days=1))
                 if f"{d:%Y-%m-%d}" in by_date.index]
        cols = 6
        rows = int(np.ceil(len(dates) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.75))
        for ax in axes.ravel():
            ax.set_axis_off()
        for ax, date in zip(axes.ravel(), dates, strict=False):
            draw(ax, *day_picture(date), date)
        fig.suptitle(f"CR {cr}: tracked coronal holes (model predictions; labels MMDD-NN of "
                     "the first day seen, PCH-N/S polar caps)", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(review / f"CR{cr}.png", dpi=110)
        plt.close(fig)
        print(f"wrote {review}/CR{cr}.png")

if args.strips:
    rng = np.random.default_rng(args.seed)
    pool = kept[(kept["observed_days"] >= 4) & (kept["first_seen"] >= "2011")]
    chosen_ids = rng.choice(pool["track_id"].to_numpy(), size=min(args.strips, len(pool)),
                            replace=False)
    width = 10
    fig, axes = plt.subplots(len(chosen_ids), width, figsize=(width * 1.3, len(chosen_ids) * 1.45))
    for r, tid in enumerate(sorted(chosen_ids)):
        history = tracks.history(tid)
        history = history[history["status"].isin(["observed", "merged"])]
        step = max(1, int(np.ceil(len(history) / width)))
        for c in range(width):
            ax = axes[r, c]
            ax.set_axis_off()
            k = c * step
            if k >= len(history):
                continue
            h = history.iloc[k]
            image, holemap, owners = day_picture(h["date"])
            owners = {o: ids for o, ids in owners.items() if tid in ids}
            half = 70
            box = (h["x"] - half, h["x"] + half, h["y"] - half, h["y"] + half)
            info = t.set_index("track_id").loc[tid]
            title = (f"{tid}\n{h['date'][5:]} {info['birth']}" if c == 0 else
                     f"{h['date'][5:]}" + (f" → {info['death']}" if k + step >= len(history)
                                           else ""))
            draw(ax, image, holemap, owners, title, box=box)
    fig.suptitle("Random non-transient tracks (model predictions)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out / "strips.png", dpi=110)
    plt.close(fig)
    print(f"wrote {out}/strips.png")
