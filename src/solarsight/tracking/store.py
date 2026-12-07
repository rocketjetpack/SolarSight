"""Catalogues of tracked coronal holes: the tables, saving and loading, and ``Tracks``, the
object ``solarsight.track`` returns.

A catalogue directory holds
- ``observations.parquet``: one row per track per day while it is open;
- ``tracks.parquet``: one row per track;
- ``events.parquet``: births, deaths, merges, separations and splits;
- ``links.parquet``: every overlap considered, for auditing a decision;
- ``state.json`` and ``footprints.npz``: what ``Tracker.load`` needs to add frames.

``tracking.database`` keeps the same tables in SQLite, for a catalogue that grows every hour.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.config import TrackingConfig

TABLES = ("observations", "tracks", "events", "links")
SEEN = ("observed", "merged")

TRACK_COLUMNS = [
    "track_id", "kind", "hemisphere", "first_seen", "last_seen", "span_days", "observed_days",
    "birth", "death", "death_date", "open", "transient",
    "dark_before", "dark_after",
    "attached_to_cap", "split_from", "merged_into", "abrupt", "peak_area_msh",
    "first_lat", "first_lon", "last_lat", "last_lon", "carrington_lon",
    "cmp_date", "cmp_lat", "cmp_lon", "cmp_area_msh"]


def _days(a: str, b: str) -> int:
    return int((np.datetime64(b) - np.datetime64(a)).astype(int))


def track_table(meta: dict[str, dict], observations: pd.DataFrame, config: TrackingConfig,
                last_date: str = "") -> pd.DataFrame:
    """One row per track. ``span_days``: last minus first day seen; ``observed_days``: dates
    matched; a track still open at ``last_date`` has death ``record_end`` and ``open`` True.
    ``transient``: a hole matched on fewer than ``config.transient_observations`` days.
    ``cmp_*``: the day nearest the central meridian. ``dark_before``: contrast of a new hole's
    region the day before over its contrast at birth; ``dark_after``: the same at the miss
    that ended it (``tracker``). First and last days are when the model saw the hole: most
    on-disk appearances and disappearances are the model's view, not formation or decay."""
    seen = (observations[observations["status"].isin(SEEN)] if len(observations)
            else pd.DataFrame(columns=["track_id", "date", "lat", "lon", "area_msh",
                                       "carrington_lon", "attached_to_cap"]))
    groups = dict(tuple(seen.groupby("track_id", sort=False)))
    rows = []
    for tid, m in meta.items():
        g = groups.get(tid)
        n = 0 if g is None else g["date"].nunique()
        row = {k: m[k] for k in ("track_id", "kind", "hemisphere", "first_seen", "birth",
                                 "split_from", "merged_into", "open", "dark_before",
                                 "dark_after")}
        death = "record_end" if m["open"] else m["death"]
        row.update(death=death, death_date=last_date if m["open"] else m["death_date"],
                   observed_days=n,
                   transient=m["kind"] == "hole" and n < config.transient_observations)
        if n:
            first, last = g.iloc[0], g.iloc[-1]
            cmp = g.loc[g["lon"].abs().idxmin()]
            row.update(last_seen=last["date"], span_days=_days(m["first_seen"], last["date"]),
                       attached_to_cap=bool(g["attached_to_cap"].any()),
                       peak_area_msh=float(g["area_msh"].max()),
                       abrupt=bool(death == "disappeared" and last["area_msh"]
                                   > config.abrupt_ratio * g["area_msh"].min()),
                       first_lat=first["lat"], first_lon=first["lon"], last_lat=last["lat"],
                       last_lon=last["lon"], carrington_lon=first["carrington_lon"],
                       cmp_date=cmp["date"], cmp_lat=cmp["lat"], cmp_lon=cmp["lon"],
                       cmp_area_msh=cmp["area_msh"])
        else:
            row.update(last_seen=m["first_seen"], span_days=0, attached_to_cap=False,
                       abrupt=False)
        rows.append(row)
    table = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    return table.sort_values(["first_seen", "track_id"]).reset_index(drop=True)


def save_tracker(tracker, directory: Path) -> Path:
    from solarsight.tracking.tracker import _iso

    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tracker.tables().items():
        table.to_parquet(directory / f"{name}.parquet", index=False)
    state = tracker.snapshot()
    arrays, scalars = {}, []
    for k, (t, _, footprint, own) in enumerate(tracker.open_tracks()):
        scalars.append(t)
        arrays[f"open/{k}/footprint"] = footprint
        if own is not None:
            arrays[f"open/{k}/own"] = own
    recent = []
    for k, view in enumerate(tracker.recent):
        recent.append({"requested": _iso(view.requested), "b0": view.b0, "l0": view.l0,
                       "reference": view.reference})
        arrays[f"recent/{k}/cells"] = view.cells
        if view.image is not None:
            arrays[f"recent/{k}/image"] = view.image
    state.update(meta=tracker.meta, open=scalars, recent=recent)
    np.savez_compressed(directory / "footprints.npz", **arrays)
    (directory / "state.json").write_text(json.dumps(state, indent=1) + "\n")
    (directory / "info.json").write_text(json.dumps(_info(state), indent=1) + "\n")
    return directory


def _info(state: dict) -> dict:
    info = {k: state[k] for k in ("parameter_hash", "config", "source", "features",
                                  "thresholds", "first", "skipped")}
    info["last"] = state["last"]["date"] if state["last"] else ""
    info["note"] = "tracks of model predictions, not observations"
    return info


def load_tracker(cls, directory: Path):
    from solarsight.tracking.tracker import _View

    state = json.loads((directory / "state.json").read_text())
    meta = state["meta"]
    with np.load(directory / "footprints.npz") as arrays:
        open_tracks = [(scalars, meta[scalars["id"]], arrays[f"open/{k}/footprint"],
                        arrays[f"open/{k}/own"] if f"open/{k}/own" in arrays else None)
                       for k, scalars in enumerate(state.get("open", []))]
        recent = [_View(pd.Timestamp(v["requested"]), v["b0"], v["l0"],
                        arrays[f"recent/{k}/cells"],
                        arrays[f"recent/{k}/image"] if f"recent/{k}/image" in arrays else None,
                        v["reference"])
                  for k, v in enumerate(state.get("recent", []))]
    rows: dict[str, list[dict]] = {}
    for record in pd.read_parquet(directory / "observations.parquet").to_dict("records"):
        rows.setdefault(record["track_id"], []).append(record)
    try:
        return cls.restore(
            state, open_tracks, rows, recent, meta=meta,
            events=pd.read_parquet(directory / "events.parquet").to_dict("records"),
            links=pd.read_parquet(directory / "links.parquet").to_dict("records"))
    except ValueError as error:
        raise ValueError(f"{directory}: {error}") from None


class Tracks:
    """A catalogue of tracked coronal holes (model predictions).

    - ``tracks``: one row per track (``track_table``);
    - ``observations``: one row per track per day; ``status`` is observed, merged (sharing
      one outline with the tracks in ``group``), faint, missed or unobserved (a degraded day);
      measurements as in ``Detection.holes()``;
    - ``events``: birth, death, merge, separate and split, with the other track involved;
    - ``links``: every overlap the tracker weighed.
    """

    def __init__(self, observations: pd.DataFrame, tracks: pd.DataFrame,
                 events: pd.DataFrame, links: pd.DataFrame, info: dict | None = None):
        self.observations, self.tracks, self.events, self.links = (observations, tracks,
                                                                   events, links)
        self.info = dict(info or {})

    @classmethod
    def from_tracker(cls, tracker) -> "Tracks":
        return cls(**tracker.tables(), info=_info(tracker.snapshot()))

    @classmethod
    def load(cls, directory: str | Path) -> "Tracks":
        directory = Path(directory)
        tables = {name: pd.read_parquet(directory / f"{name}.parquet") for name in TABLES}
        return cls(**tables, info=json.loads((directory / "info.json").read_text()))

    def _date(self, when) -> str:
        return f"{pd.Timestamp(when):%Y-%m-%d}"

    def on(self, when) -> pd.DataFrame:
        """The holes matched on the day of ``when`` (requested UT date), with their IDs,
        largest first. In a catalogue with several frames a day, those of the frame nearest
        ``when``."""
        rows = self.observations[(self.observations["date"] == self._date(when))
                                 & self.observations["status"].isin(SEEN)]
        times = pd.to_datetime(rows["time"], utc=True)
        if times.nunique() > 1:
            target = pd.Timestamp(when)
            target = target.tz_localize("UTC") if target.tzinfo is None else target
            nearest = times.iloc[int((times - target).abs().to_numpy().argmin())]
            rows = rows[times == nearest]
        return rows.sort_values("area_msh", ascending=False).reset_index(drop=True)

    def history(self, track_id: str) -> pd.DataFrame:
        """Every day of one track, in order."""
        if track_id not in set(self.tracks["track_id"]):
            raise KeyError(f"no track {track_id!r}")
        return (self.observations[self.observations["track_id"] == track_id]
                .reset_index(drop=True))

    def select(self, *, transient: bool = False, caps: bool = False) -> pd.DataFrame:
        """Tracks for statistics: by default without transients and polar caps."""
        t = self.tracks
        keep = pd.Series(True, index=t.index)
        if not transient:
            keep &= ~t["transient"]
        if not caps:
            keep &= t["kind"] != "cap"
        return t[keep]

    def __repr__(self) -> str:
        t = self.tracks
        holes = t[t["kind"] == "hole"]
        span = f"{self.info.get('first', '?')} to {self.info.get('last', '?')}"
        return (f"Tracks({span}: {len(holes)} hole tracks, {int(holes['transient'].sum())} "
                f"transient, {int(holes['open'].sum())} open; {int((t['kind'] == 'cap').sum())}"
                " polar-cap tracks)")

    def plot(self, track_id: str, axes=None):
        """Area per convention against date, and the path across the disk (B0 = 0 view);
        returns the two Axes."""
        import matplotlib.pyplot as plt

        from solarsight.inference import COLORS, LABELS, STYLES

        history = self.history(track_id)
        info = self.tracks.set_index("track_id").loc[track_id]
        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(11, 4.2),
                                   gridspec_kw={"width_ratios": [1.8, 1]})
        ax, disk = axes
        dates = pd.to_datetime(history["date"])
        seen = history["status"].isin(SEEN).to_numpy()
        ax.plot(dates[seen], history["area_msh"][seen], color="#222222", marker="o",
                markersize=3, linewidth=1.4, label="hole (either convention)")
        features = [c[5:] for c in history.columns if c.startswith("area_coronal_hole")]
        for k, f in enumerate(features):
            ax.plot(dates[seen], history[f"area_{f}"][seen], color=COLORS[k % len(COLORS)],
                    linestyle=STYLES[k % len(STYLES)], linewidth=1.2,
                    label=LABELS.get(f, f))
        if (~seen).any():
            ax.plot(dates[~seen], np.zeros((~seen).sum()), linestyle="none", marker="x",
                    color="#888888", label="not matched")
        ax.set_ylabel("area (MSH)")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(f"{track_id}: {info['birth']} → {info['death']} "
                     f"({info['observed_days']} days seen)", fontsize=10)
        ax.figure.autofmt_xdate()
        theta = np.linspace(0, 2 * np.pi, 361)
        disk.plot(np.cos(theta), np.sin(theta), color="#888888", linewidth=0.8)
        lat, lon = (np.radians(history[c][seen].to_numpy(float)) for c in ("lat", "lon"))
        x, y = np.cos(lat) * np.sin(lon), np.sin(lat)
        disk.plot(x, y, color="#888888", linewidth=0.8)
        disk.scatter(x, y, c=np.arange(len(x)), cmap="cividis", s=14, zorder=3)
        if len(x):
            disk.annotate("first", (x[0], y[0]), fontsize=8, xytext=(4, 4),
                          textcoords="offset points")
            disk.annotate("last", (x[-1], y[-1]), fontsize=8, xytext=(4, -10),
                          textcoords="offset points")
        disk.set_aspect("equal")
        disk.set_xlim(-1.05, 1.05)
        disk.set_ylim(-1.05, 1.05)
        disk.set_axis_off()
        disk.set_title("centroid path (east left, B0 = 0)", fontsize=9)
        return axes

    def save(self, directory: str | Path) -> Path:
        """Write the four tables and ``info.json`` (not the state needed to add days: use
        ``Tracker.save`` for a catalogue that will grow)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in TABLES:
            getattr(self, name).to_parquet(directory / f"{name}.parquet", index=False)
        (directory / "info.json").write_text(json.dumps(self.info, indent=1) + "\n")
        return directory
