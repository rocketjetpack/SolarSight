"""Follow coronal holes from day to day: one ID from the day a hole is first seen to the day it
leaves the disk, merges into another, or fades.

Each day's holes (``tracking.objects``) go onto a Carrington grid (``tracking.grid``), where a
hole that rotates rigidly stays on the same cells. A track's last outline is compared with
today's holes on the cells seen well (mu >= ``covisible_mu``) on both days: a link needs
``link_fraction`` of the smaller co-visible area and ``link_min_msh`` shared.

- **Continuing:** each track takes the linked hole it overlaps most.
- **Merges:** a hole taken by several tracks carries all their IDs, and each keeps its last
  outline of its own. If the hole splits again within ``max_merge_days``, the pieces go back
  to those IDs by that outline. After that, all but the largest end as ``merged``, and their
  rows from the merged days are removed. A split piece that rejoins its parent within
  ``rejoin_days`` ends as ``rejoined``.
- **Splits:** a linked hole that no track takes starts a track ``split_from`` the track it
  overlaps most.
- **Missed days:** a track that matches nothing stays open. The day is ``faint`` if the
  model's probability reaches ``faint_probability`` over ``faint_fraction`` of the outline,
  else ``missed``. A track ends after ``max_misses`` misses while well in view, or
  ``max_unseen`` days without a match.
- **Visibility** follows the size rule: an outline is in view while its part at mu >=
  ``core_mu`` could still make it a hole (``min_area_msh``), and while at least half of it
  is at mu >= ``covisible_mu``.
- **Birth** is judged by where the new outline was on the previous day: ``rotated_in``
  (out of view then), ``appeared`` (in view, nothing outlined there), ``grew`` (the
  previous day's outline already covered ``link_fraction`` of it, as a region too small to
  count), ``split``, ``from_cap``, ``after_gap``, ``record_start`` or ``uncertain``.
- **Death:** ``rotated_out`` (the outline left view), ``disappeared`` (in view, no longer
  outlined; flagged ``abrupt`` if the last area was ``abrupt_ratio`` × its smallest),
  ``merged``, ``rejoined``, ``absorbed_by_cap``, ``data_gap``, ``uncertain`` (missed in
  view, then rotated out), or ``record_end`` while still open.
- **Appeared is not formed.** Over the 2010–2026 archive, 91% of on-disk appearances are
  east of the central meridian and 86% of disappearances west of it: the model mostly
  starts outlining a hole some way onto the disk and stops before the west limb, at a
  distance that depends on the hole's contrast. Real formation and decay would be spread
  evenly. So first and last days seen are when the model saw the hole, not when it formed
  or vanished.
- **Darkness**, as evidence (when frames carry the 193 Å image): ``contrast`` is the median
  image byte inside an outline minus that of quiet Sun (outside every outline) at the same
  mu. ``dark_before``: the contrast of a new hole's region the day before over its contrast
  at birth; ``dark_after``: the same at the miss that ended it. A simple threshold on them
  doesn't separate formation from late detection (both halves stay east-heavy), so they
  are recorded, not used.
- **Polar caps:** one track per hemisphere, ``PCH-N-YYYYMMDD``, ending only after
  ``cap_absent_days`` days without a cap while its pole faces Earth.
- **Frames and time:** a frame is keyed by its requested time (``Frame.requested``; the
  daily archive requests 00:00 UT), and its rows by the observation time. A frame requested
  at or before the last one is ignored, and so is one whose observation is not newer than
  the last one's (``stale``: the same image again). Degraded frames (no 193 Å or few
  channels) continue tracks but don't start or end them; unusable frames are skipped as
  gaps. A gap of more than ``max_gap_days`` ends every hole track (``data_gap``).
- **Any cadence:** the rules are in days, so frames an hour apart behave like days. A miss
  or unseen frame counts the hours since the previous frame, at most 24, toward
  ``max_misses`` and ``max_unseen`` days; a cap's absence counts the days elapsed; a birth is
  judged against the newest frame at least a day older. With one frame a day, all of these
  are the per-day rules.

Hole IDs are ``CH-YYYYMMDD-NN``: the first requested date and a counter over that date's
births, in order of area within each frame. IDs are stable within one catalogue: the same
model, thresholds and ``TrackingConfig`` (``Tracker.parameter_hash``). These are tracks of
model predictions.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from solarsight.config import TrackingConfig
from solarsight.preprocessing.geometry import mu_grid
from solarsight.tracking.grid import CarringtonGrid
from solarsight.tracking.objects import find_holes, is_hole_feature

FORMAT = "solarsight-tracks"
VERSION = 2
EVENT_COLUMNS = ["date", "track_id", "event", "kind", "other"]
LINK_COLUMNS = ["date", "track_id", "object", "shared_msh", "fraction", "own_shared_msh",
                "linked"]
MU_BINS = 20  # quiet-Sun reference: median image byte per mu bin of width 1 / MU_BINS
DAY_H = 24.0
_META_ONLY = None  # a dirty track whose rows didn't change


@dataclass
class Frame:
    """One frame of model output. ``date``: the requested UT date (YYYY-MM-DD); ``time``: the
    observation; ``probabilities``: (features, size, size), 0–1, canonical grid; ``channels``:
    how many of the 7 were used; ``image``: the AIA 193 Å frame on the canonical grid (any
    size; bytes as in ``Detection.image``) or None; ``requested``: the requested time (UTC),
    by default ``date`` at 00:00."""

    date: str
    time: pd.Timestamp
    probabilities: np.ndarray
    features: tuple[str, ...]
    thresholds: dict[str, float]
    b0_deg: float
    l0_deg: float
    channels: int = 7
    has_193: bool = True
    image: np.ndarray | None = None
    requested: pd.Timestamp | None = None

    def __post_init__(self):
        if self.requested is None:
            self.requested = pd.Timestamp(self.date, tz="UTC")
        else:
            self.requested = _utc(self.requested)
            if f"{self.requested:%Y-%m-%d}" != self.date:
                raise ValueError(f"requested {self.requested} is not on {self.date}")

    def quality(self, config: TrackingConfig) -> str:
        if self.channels < config.usable_channels:
            return "unusable"
        if not self.has_193 or self.channels < config.min_channels:
            return "degraded"
        return "good"


@dataclass
class _Open:
    """The moving parts of an open track."""

    id: str
    kind: str
    hemisphere: str = ""
    footprint: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    view: tuple[float, float, float] = (0.0, 0.0, 0.0)  # b0, l0, day of the footprint
    own: np.ndarray | None = None  # its last outline of its own, while merged
    own_view: tuple[float, float, float] = (0.0, 0.0, 0.0)
    group: list[str] = field(default_factory=list)
    merged_since: str = ""  # requested time (ISO) of the first merged frame
    merged_time: str = ""   # its observation time (ISO)
    last_seen: str = ""
    misses: float = 0.0     # hours missed while well in view
    unseen: float = 0.0     # hours without a match
    pole_absent: float = 0.0
    attached: bool = False
    born: str = ""          # requested time (ISO) of the first frame

    def scalars(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("footprint", "own")}


@dataclass
class _View:
    """A frame kept to judge births about a day later: its outline cells (small regions too),
    193 Å image at the outline size, and quiet-Sun reference."""

    requested: pd.Timestamp
    b0: float
    l0: float
    cells: np.ndarray
    image: np.ndarray | None
    reference: list[float]


@dataclass
class Changes:
    """What changed since the last ``Tracker.drain``: per track, the earliest changed row time
    (None: only its summary) and its rows from then on; the track rows of changed and open
    tracks; new events and links; the tracks that closed."""

    rows: dict[str, tuple[pd.Timestamp | None, list[dict]]]
    tracks: pd.DataFrame
    events: list[dict]
    links: list[dict]
    closed: list[str]


def _utc(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(value) -> str:
    """Fixed-width UTC ISO time, so that strings sort and compare as times."""
    return f"{_utc(value):%Y-%m-%dT%H:%M:%S.%fZ}"


def _hours(a, b) -> float:
    return (_utc(b) - _utc(a)) / pd.Timedelta(hours=1)


def _day_number(time: pd.Timestamp) -> float:
    return pd.Timestamp(time).timestamp() / 86400.0


def _mu_bin(mu):
    return np.clip((np.asarray(mu) * MU_BINS).astype(int), 0, MU_BINS - 1)


def _reference(image: np.ndarray, union: np.ndarray) -> list[float]:
    """Median image value of quiet Sun (on the disk, outside every outline) per mu bin."""
    mu = mu_grid(image.shape[-1])
    quiet = (mu > 0) & ~union
    values, bins = image[quiet], _mu_bin(mu[quiet])
    out = []
    for b in range(MU_BINS):
        v = values[bins == b]
        out.append(float(np.median(v)) if len(v) >= 50 else float("nan"))
    return out


def _contrast(image, reference, rows, cols, mu) -> float:
    """Median image value at (rows, cols) minus quiet Sun's at their median mu."""
    if image is None or len(rows) == 0:
        return float("nan")
    return float(np.median(image[rows, cols]) - reference[int(_mu_bin(np.median(mu)))])


class Tracker:
    """Coronal-hole tracking, frame by frame. Feed ``Frame``s in time order with ``update``;
    read ``tables()``; ``save`` and ``load`` a catalogue to continue it later. A frame at or
    before the last one is ignored, so re-running one changes nothing.

    For a store that keeps only what can still change (``tracking.database``): ``drain``
    hands over the changes since the last drain and forgets closed tracks; ``snapshot``,
    ``open_tracks`` and ``recent`` are the state; ``restore`` rebuilds a tracker from them."""

    def __init__(self, config: TrackingConfig | None = None, *, source: dict | None = None):
        self.config = config or TrackingConfig()
        self.source = dict(source or {})
        self.grid = CarringtonGrid(self.config.grid_step_deg)
        self.features: tuple[str, ...] | None = None
        self.thresholds: dict[str, float] | None = None
        self.first: str = ""
        self.last: dict | None = None  # date, time, requested, b0, l0, day of the last frame used
        self.recent: list[_View] = []  # frames to judge births against
        self.ids = {"date": "", "CH": 0, "PCH-N": 0, "PCH-S": 0}  # IDs given on that date
        self.skipped: list[str] = []
        self.outcome = ""  # of the last update: used, done, stale or unusable
        self.latest = None  # (HoleMap, table with contrast) of the last frame used
        self.dirty: dict[str, pd.Timestamp | None] = {}
        self.partial = False  # closed tracks were handed over by ``drain`` and forgotten
        self._handed = (0, 0)  # events and links already handed over by ``drain``
        self.meta: dict[str, dict] = {}
        self.open: dict[str, _Open] = {}
        self.caps: dict[str, str] = {"N": "", "S": ""}
        self.rows: dict[str, list[dict]] = {}
        self.events: list[dict] = []
        self.links: list[dict] = []

    # ------------------------------------------------------------------ identity
    @property
    def parameter_hash(self) -> str:
        blob = json.dumps({"config": self.config.model_dump(mode="json"),
                           "features": list(self.features or ()),
                           "thresholds": self.thresholds, "source": self.source},
                          sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    # ------------------------------------------------------------------ one day
    def update(self, frame: Frame) -> bool:
        """Add one frame; False if it was skipped (``outcome``: done, unusable or stale)."""
        self.latest = None
        if self.last is not None and frame.requested <= self.last["requested"]:
            self.outcome = "done"
            return False
        if self.features is None:
            self.features, self.thresholds = tuple(frame.features), dict(frame.thresholds)
        elif tuple(frame.features) != self.features or dict(frame.thresholds) != self.thresholds:
            raise ValueError("frame features or thresholds differ from this catalogue's")
        quality = frame.quality(self.config)
        if quality == "unusable":
            self.skipped.append(frame.date)
            self.outcome = "unusable"
            return False
        if self.last is not None and _utc(frame.time) <= _utc(self.last["time"]):
            self.outcome = "stale"
            return False
        self.outcome = "used"
        cfg = self.config
        holes = find_holes(frame.probabilities, frame.features, frame.thresholds, frame.b0_deg,
                           frame.l0_deg, min_area=cfg.min_area_msh, core_mu=cfg.core_mu,
                           polar_lat=cfg.polar_lat, cap_lat=cfg.cap_lat)
        labels, mu = self.grid.sample(holes.labels, frame.b0_deg, frame.l0_deg)
        table = holes.table.set_index("object", drop=False)
        size = frame.probabilities.shape[-1]
        image = None
        if frame.image is not None:
            image = np.asarray(frame.image)
            if image.shape[-1] != size:
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        reference = _reference(image, holes.union) if image is not None else []
        table["contrast"] = np.nan
        if image is not None and len(table):
            index = table.index.to_numpy()
            inside = np.asarray(ndimage.median(image, holes.labels, index), float)
            centre = np.asarray(ndimage.median(mu_grid(size), holes.labels, index), float)
            table["contrast"] = inside - np.asarray(reference)[_mu_bin(centre)]
        caps = table.index[table["kind"] == "cap"].to_numpy()
        cells = self._cells(labels)
        hours = _hours(self.last["requested"], frame.requested) if self.last else 0.0
        today = {"date": frame.date, "time": pd.Timestamp(frame.time),
                 "requested": frame.requested, "b0": frame.b0_deg, "l0": frame.l0_deg,
                 "day": _day_number(frame.time), "quality": quality,
                 "gap": hours / DAY_H, "weight": min(hours, DAY_H),
                 "image": image, "reference": reference, "size": size}
        if not self.first:
            self.first = frame.date
        if self.ids["date"] != frame.date:
            self.ids = {"date": frame.date, "CH": 0, "PCH-N": 0, "PCH-S": 0}
        if self.last is not None and today["gap"] > cfg.max_gap_days:
            for track in [t for t in self.open.values() if t.kind == "hole"]:
                self._close(track, "data_gap")
        hole_grid = np.where(np.isin(labels, caps), 0, labels)
        self._holes(frame, today, table, cells, hole_grid, mu)
        self._caps(today, table, cells)
        self.last = {k: today[k] for k in ("date", "time", "requested", "b0", "l0", "day")}
        union, _ = self.grid.sample(holes.union, frame.b0_deg, frame.l0_deg)
        self._keep(_View(frame.requested, frame.b0_deg, frame.l0_deg,
                         np.flatnonzero(union).astype(np.int32), image, reference))
        self.latest = (holes, table)
        return True

    def _before(self, requested: pd.Timestamp) -> _View | None:
        """The newest kept frame at least a day before ``requested``, else the oldest."""
        older = [v for v in self.recent if _hours(v.requested, requested) >= DAY_H]
        return older[-1] if older else (self.recent[0] if self.recent else None)

    def _keep(self, view: _View) -> None:
        self.recent.append(view)
        older = [k for k, v in enumerate(self.recent)
                 if _hours(v.requested, view.requested) >= DAY_H]
        if older:
            del self.recent[:older[-1]]

    def _contrast_at(self, cells: np.ndarray, b0: float, l0: float, image, reference) -> float:
        """Contrast of the image under ``cells`` seen from (b0, l0), limb (mu < 0.15) left out."""
        if image is None:
            return float("nan")
        row, col, mu = self.grid.pixels(b0, l0, image.shape[-1], cells=cells)
        seen = mu >= 0.15
        return _contrast(image, reference, row[seen], col[seen], mu[seen])

    def _view(self, cells: np.ndarray, b0: float, l0: float) -> tuple[bool, float]:
        """Whether ``cells`` (an outline) are in view from (b0, l0), by the size rule; and the
        share of their area at mu >= ``core_mu``."""
        cfg, grid = self.config, self.grid
        mu, area = grid.mu(b0, l0, cells), grid.area[cells]
        total = area.sum()
        if total <= 0:
            return False, 0.0
        core = area[mu >= cfg.core_mu].sum()
        shown = area[mu >= cfg.covisible_mu].sum() / total
        return bool(core >= cfg.min_area_msh and shown >= 0.5), float(core / total)

    @staticmethod
    def _cells(labels: np.ndarray) -> dict[int, np.ndarray]:
        index = np.flatnonzero(labels)
        values = labels[index]
        order = np.argsort(values, kind="stable")
        index, values = index[order], values[order]
        bounds = np.flatnonzero(np.diff(values)) + 1
        return {int(v[0]): i.astype(np.int32)
                for v, i in zip(np.split(values, bounds), np.split(index, bounds), strict=True)
                if len(v)}

    def _overlap(self, footprint, view, today, hole_grid, mu, cells):
        """Shared co-visible area of ``footprint`` (seen in ``view``) with each of today's
        holes, and the overlap fraction: {object: (shared MSH, fraction)}."""
        cfg, grid = self.config, self.grid
        then = footprint[grid.mu(view[0], view[1], footprint) >= cfg.covisible_mu]
        moved = grid.rotate(then, today["day"] - view[2], cfg.rotation)
        both = moved[mu[moved] >= cfg.covisible_mu]
        own_area = grid.area[both].sum()
        if own_area <= 0:
            return {}
        shared = np.bincount(hole_grid[both], weights=grid.area[both])
        result = {}
        for obj in np.flatnonzero(shared[1:]) + 1:
            c = cells[int(obj)]
            seen = c[(mu[c] >= cfg.covisible_mu)
                     & (grid.mu(view[0], view[1], c) >= cfg.covisible_mu)]
            other = grid.area[seen].sum()
            result[int(obj)] = (float(shared[obj]),
                                float(shared[obj] / max(min(own_area, other), 1e-12)))
        return result

    def _holes(self, frame, today, table, cells, hole_grid, mu):
        cfg, date = self.config, today["date"]
        tracks = sorted((t for t in self.open.values() if t.kind == "hole"), key=lambda t: t.id)
        links: dict[str, dict[int, tuple[float, float]]] = {}
        for t in tracks:
            candidates = self._overlap(t.footprint, t.view, today, hole_grid, mu, cells)
            own = (self._overlap(t.own, t.own_view, today, hole_grid, mu, cells)
                   if t.own is not None else {})
            links[t.id] = {}
            for obj, (shared, fraction) in sorted(candidates.items()):
                ok = fraction >= cfg.link_fraction and shared >= cfg.link_min_msh
                self.links.append({"date": date, "track_id": t.id, "object": obj,
                                   "shared_msh": shared, "fraction": fraction,
                                   "own_shared_msh": own.get(obj, (np.nan,))[0], "linked": ok})
                if ok:
                    links[t.id][obj] = (own.get(obj, (0.0,))[0] if t.own is not None else shared,
                                        shared)
        # Each track takes the linked hole it overlaps most (its own outline first).
        taken: dict[int, list[_Open]] = {}
        for t in tracks:
            if links[t.id]:
                best = max(links[t.id], key=lambda o: (*links[t.id][o], -o))
                taken.setdefault(best, []).append(t)
        # Split pieces rejoining their parent soon after are not holes of their own.
        for obj, members in taken.items():
            ids = {m.id for m in members}
            for m in list(members):
                parent = self.meta[m.id]["split_from"]
                if (parent in ids and len(members) > 1
                        and _hours(m.born, today["requested"]) <= DAY_H * cfg.rejoin_days):
                    members.remove(m)
                    self._close(m, "rejoined", into=parent)
        for obj, members in sorted(taken.items()):
            self._continue(members, obj, table, cells, today)
        self._expire_merges(today)
        # Linked holes nobody took are split pieces; unlinked ones are births.
        births = []
        linked_by: dict[int, list[tuple[float, str]]] = {}
        for tid, objs in links.items():
            for obj, (_, shared) in objs.items():
                linked_by.setdefault(obj, []).append((shared, tid))
        for obj in table.index[table["kind"] == "hole"]:
            if obj in taken or today["quality"] != "good":
                continue
            parents = linked_by.get(int(obj))
            parent = max(parents)[1] if parents else ""
            births.append((int(obj), parent))
        self._births(births, table, cells, today)
        # Tracks that matched nothing.
        matched = {m.id for members in taken.values() for m in members}
        for t in tracks:
            if t.id in self.open and t.id not in matched:
                self._missed(t, frame, today, mu)

    def _add_row(self, track_id: str, row: dict) -> None:
        self.rows[track_id].append(row)
        self._touch(track_id, _utc(row["time"]))

    def _touch(self, track_id: str, since: pd.Timestamp | None) -> None:
        """Mark a track changed: its rows from ``since`` on, or (None) only its summary."""
        if track_id not in self.dirty:
            self.dirty[track_id] = since
        elif since is not None:
            current = self.dirty[track_id]
            self.dirty[track_id] = since if current is None else min(current, since)

    def _row(self, track_id: str, kind: str, today: dict, status: str, obj=None,
             visible: float = np.nan, group: str = "", contrast: float = np.nan) -> dict:
        row = {"date": today["date"], "time": today["time"], "track_id": track_id, "kind": kind,
               "status": status, "quality": today["quality"], "object": 0, "group": group,
               "attached_to_cap": False, "visible_fraction": visible}
        for column in self._measure_columns():
            row[column] = np.nan
        row["contrast"] = contrast
        if obj is not None:
            row["object"] = int(obj["object"])
            row["attached_to_cap"] = bool(obj["attached_to_cap"])
            for column in self._measure_columns():
                row[column] = float(obj[column])
            row["visible_fraction"] = 1.0
        return row

    def _measure_columns(self) -> list[str]:
        holes = [f for f in self.features if is_hole_feature(f)]
        return ["lat", "lon", "carrington_lon", "area_msh", "core_area_msh",
                *[f"area_{f}" for f in holes], "overlap", "mu", "mean_probability", "contrast",
                "edge_lat", "x", "y"]

    def _event(self, date: str, track_id: str, event: str, kind: str = "", other: str = ""):
        self.events.append({"date": date, "track_id": track_id, "event": event, "kind": kind,
                            "other": other})

    def _continue(self, members: list[_Open], obj: int, table, cells, today):
        date, ids = today["date"], sorted(m.id for m in members)
        row = table.loc[obj]
        for t in members:
            group = [i for i in ids if i != t.id]
            joined = sorted(set(group) - set(t.group))
            left = sorted(i for i in set(t.group) - set(group) if i in self.open)
            if joined:
                self._event(date, t.id, "merge", other=";".join(joined))
            if left:
                self._event(date, t.id, "separate", other=";".join(left))
            if group and not t.group:
                t.own, t.own_view = t.footprint, t.view
                t.merged_since, t.merged_time = _iso(today["requested"]), _iso(today["time"])
            elif not group:
                t.own, t.merged_since, t.merged_time = None, "", ""
            t.group = group
            t.footprint = cells[obj]
            t.view = (today["b0"], today["l0"], today["day"])
            t.last_seen, t.misses, t.unseen = date, 0.0, 0.0
            t.attached = bool(row["attached_to_cap"])
            self._add_row(t.id, self._row(t.id, "hole", today, "merged" if group else
                                          "observed", row, group=";".join(group)))

    def _expire_merges(self, today):
        cfg = self.config
        for t in sorted(self.open.values(), key=lambda t: t.id):
            if t.kind != "hole" or not t.group or t.id not in self.open:
                continue
            members = [self.open[i] for i in [t.id, *t.group] if i in self.open]
            primary = max(members, key=lambda m: (self.grid.area[m.own].sum()
                                                  if m.own is not None else 0.0,
                                                  -_utc(m.born).value, m.id))
            for m in members:
                if (m is not primary and m.merged_since
                        and _hours(m.merged_since, today["requested"])
                        >= DAY_H * cfg.max_merge_days):
                    since = _utc(m.merged_time)
                    self.rows[m.id] = [r for r in self.rows[m.id]
                                       if not (r["status"] == "merged"
                                               and _utc(r["time"]) >= since)]
                    for other in members:
                        self._touch(other.id, since)
                    self._close(m, "merged", into=primary.id, date=m.merged_since[:10])
                    for other in members:  # their rows no longer share with ``m``
                        for r in self.rows[other.id]:
                            if r["status"] == "merged" and _utc(r["time"]) >= since:
                                group = [i for i in r["group"].split(";") if i != m.id]
                                r["group"] = ";".join(group)
                                if not group:
                                    r["status"] = "observed"

    def _births(self, births, table, cells, today):
        cfg, grid, date = self.config, self.grid, today["date"]
        births = sorted(births, key=lambda b: (-table.loc[b[0], "area_msh"], b[0]))
        ref = self._before(today["requested"])
        for rank, (obj, parent) in enumerate(births, start=self.ids["CH"] + 1):
            row = table.loc[obj]
            c = cells[obj]
            area = grid.area[c].sum()
            if parent:
                kind = "split"
            elif self.last is None:
                kind = "record_start"
            else:
                before = grid.mu(ref.b0, ref.l0, c)
                in_view, core = self._view(c, ref.b0, ref.l0)
                there = grid.area[c][np.isin(c, ref.cells, assume_unique=True)].sum() / area
                if today["gap"] > cfg.max_gap_days:
                    kind = "after_gap"
                elif (not in_view or grid.area[c][before < cfg.covisible_mu].sum()
                      >= cfg.rotated_in_fraction * area):
                    kind = "rotated_in"
                elif there >= cfg.link_fraction:
                    kind = "grew"
                elif core >= cfg.emerged_fraction:
                    kind = "from_cap" if row["attached_to_cap"] else "appeared"
                else:
                    kind = "uncertain"
            before = (self._contrast_at(c, ref.b0, ref.l0, ref.image, ref.reference)
                      if self.last else np.nan)
            dark = before / row["contrast"] if row["contrast"] < 0 else np.nan
            tid = f"CH-{date.replace('-', '')}-{rank:02d}"
            assert tid not in self.meta, tid
            self.meta[tid] = {"track_id": tid, "kind": "hole", "hemisphere": "",
                              "first_seen": date, "birth": kind, "split_from": parent,
                              "death": "", "death_date": "", "merged_into": "", "open": True,
                              "dark_before": float(dark), "dark_after": float("nan")}
            t = _Open(id=tid, kind="hole", footprint=c,
                      view=(today["b0"], today["l0"], today["day"]), last_seen=date,
                      attached=bool(row["attached_to_cap"]), born=_iso(today["requested"]))
            self.open[tid] = t
            self.rows[tid] = []
            self._add_row(tid, self._row(tid, "hole", today, "observed", row))
            self._event(date, tid, "birth", kind, parent)
            if parent:
                self._event(date, parent, "split", other=tid)
        self.ids["CH"] += len(births)

    def _missed(self, t: _Open, frame: Frame, today: dict, mu: np.ndarray):
        cfg, grid = self.config, self.grid
        moved = grid.rotate(t.footprint, today["day"] - t.view[2], cfg.rotation)
        area = grid.area[moved].sum()
        in_view = moved[mu[moved] >= cfg.covisible_mu]
        visible = float(grid.area[in_view].sum() / area) if area > 0 else 0.0
        if today["quality"] != "good":
            self._add_row(t.id, self._row(t.id, "hole", today, "unobserved", visible=visible))
            return
        shown, core = self._view(moved, today["b0"], today["l0"])
        if not shown:
            self._close(t, "rotated_out" if t.misses == 0 else "uncertain")
            return
        row, col, _ = grid.pixels(today["b0"], today["l0"], frame.probabilities.shape[-1],
                                  cells=in_view)
        holes = [k for k, f in enumerate(frame.features) if is_hole_feature(f)]
        p = frame.probabilities[holes][:, row, col].max(axis=0)
        faint = grid.area[in_view][p >= cfg.faint_probability].sum() >= (
            cfg.faint_fraction * grid.area[in_view].sum())
        t.unseen += today["weight"]
        if not faint and core >= cfg.well_in_view:
            t.misses += today["weight"]
        contrast = self._contrast_at(in_view, today["b0"], today["l0"], today["image"],
                                     today["reference"])
        self._add_row(t.id, self._row(t.id, "hole", today, "faint" if faint else "missed",
                                      visible=visible, contrast=contrast))
        if t.misses >= DAY_H * cfg.max_misses or t.unseen >= DAY_H * cfg.max_unseen:
            seen = [r["contrast"] for r in self.rows[t.id] if r["status"] in ("observed",
                                                                                 "merged")]
            last = seen[-1] if seen else np.nan
            dark = contrast / last if last < 0 else np.nan
            self.meta[t.id]["dark_after"] = float(dark)
            self._close(t, "absorbed_by_cap" if t.attached else "disappeared")

    def _close(self, t: _Open, death: str, *, into: str = "", date: str = ""):
        meta = self.meta[t.id]
        meta.update(death=death, death_date=date or t.last_seen, merged_into=into, open=False)
        self._touch(t.id, _META_ONLY)
        self._event(meta["death_date"], t.id, "death", death, into)
        del self.open[t.id]
        for other in self.open.values():
            if t.id in other.group:
                other.group = [i for i in other.group if i != t.id]
                if not other.group:
                    other.own, other.merged_since, other.merged_time = None, "", ""

    def _caps(self, today, table, cells):
        cfg, date = self.config, today["date"]
        for hemisphere in ("N", "S"):
            rows = table[(table["kind"] == "cap") & (table["hemisphere"] == hemisphere)]
            tid = self.caps[hemisphere]
            t = self.open.get(tid) if tid else None
            facing = today["b0"] > 0 if hemisphere == "N" else today["b0"] < 0
            if len(rows):
                row = rows.iloc[0]
                if t is None:
                    if today["quality"] != "good":
                        continue
                    tid = f"PCH-{hemisphere}-{date.replace('-', '')}"
                    given = self.ids[f"PCH-{hemisphere}"]
                    if given:  # a cap ended and another began on the same date
                        tid += f"-{given + 1}"
                    self.ids[f"PCH-{hemisphere}"] += 1
                    assert tid not in self.meta, tid
                    birth = ("record_start" if self.last is None else
                             "after_gap" if today["gap"] > cfg.max_gap_days else "appeared")
                    self.meta[tid] = {"track_id": tid, "kind": "cap", "hemisphere": hemisphere,
                                      "first_seen": date, "birth": birth, "split_from": "",
                                      "death": "", "death_date": "", "merged_into": "",
                                      "open": True,
                                      "dark_before": float("nan"), "dark_after": float("nan")}
                    t = _Open(id=tid, kind="cap", hemisphere=hemisphere,
                              born=_iso(today["requested"]))
                    self.open[tid], self.caps[hemisphere], self.rows[tid] = t, tid, []
                    self._event(date, tid, "birth", birth)
                t.footprint = cells[int(row["object"])]
                t.view = (today["b0"], today["l0"], today["day"])
                t.last_seen, t.pole_absent = date, 0.0
                self._add_row(tid, self._row(tid, "cap", today, "observed", row))
            elif t is not None:
                self._add_row(tid, self._row(tid, "cap", today, "missed" if facing
                                             else "unobserved"))
                if facing and today["quality"] == "good":
                    t.pole_absent += today["gap"]
                    if t.pole_absent >= cfg.cap_absent_days:
                        self._close(t, "disappeared")
                        self.caps[hemisphere] = ""

    # ------------------------------------------------------------------ results
    def _whole(self, what: str) -> None:
        if self.partial:
            raise RuntimeError(f"{what} needs every track; this tracker holds only open ones "
                               "(use the catalogue it was loaded from)")

    def tables(self) -> dict[str, pd.DataFrame]:
        """observations, tracks, events and links (``Tracks`` documents the columns)."""
        from solarsight.tracking.store import track_table

        self._whole("tables()")
        rows = [r for rs in self.rows.values() for r in rs]
        observations = pd.DataFrame(rows)
        if len(observations):
            observations = observations.sort_values(["date", "kind", "track_id"],
                                                     kind="stable").reset_index(drop=True)
        events = pd.DataFrame(self.events, columns=EVENT_COLUMNS)
        events = events.sort_values("date", kind="stable").reset_index(drop=True)
        links = pd.DataFrame(self.links, columns=LINK_COLUMNS)
        tracks = track_table(self.meta, observations, self.config,
                             last_date=self.last["date"] if self.last else "")
        return {"observations": observations, "tracks": tracks, "events": events,
                "links": links}

    def result(self):
        """The catalogue so far, as ``Tracks``."""
        from solarsight.tracking.store import Tracks

        self._whole("result()")
        return Tracks.from_tracker(self)

    def drain(self, *, evict: bool = True) -> Changes:
        """The changes since the last drain. With ``evict``, closed tracks' summaries and rows,
        and the events and links handed over, are forgotten: the tracker becomes partial and
        can only go on adding frames."""
        from solarsight.tracking.store import SEEN, track_table

        changed = [*self.dirty, *(i for i in self.open if i not in self.dirty)]
        rows = {}
        for tid, since in self.dirty.items():
            rows[tid] = (since, [] if since is None else
                         [r for r in self.rows[tid] if _utc(r["time"]) >= since])
        observations = pd.DataFrame([r for tid in changed for r in self.rows[tid]])
        tracks = track_table({tid: self.meta[tid] for tid in changed}, observations,
                             self.config, last_date=self.last["date"] if self.last else "")
        extra = {}
        for tid in changed:
            seen = [_utc(r["time"]) for r in self.rows[tid] if r["status"] in SEEN]
            extra[tid] = (_iso(seen[0]) if seen else None, _iso(seen[-1]) if seen else None,
                          len(seen))
        tracks["first_time"] = [extra[t][0] for t in tracks["track_id"]]
        tracks["last_time"] = [extra[t][1] for t in tracks["track_id"]]
        tracks["observed_frames"] = [extra[t][2] for t in tracks["track_id"]]
        closed = [tid for tid in changed if tid not in self.open]
        start_events, start_links = self._handed
        changes = Changes(rows=rows, tracks=tracks, events=self.events[start_events:],
                          links=self.links[start_links:], closed=closed)
        self.dirty = {}
        if evict:
            for tid in closed:
                self.meta.pop(tid, None)
                self.rows.pop(tid, None)
            self.events, self.links = [], []
            self.partial = True
        self._handed = (len(self.events), len(self.links))
        return changes

    def snapshot(self) -> dict:
        """The tracker's scalar state (JSON-ready): everything but open tracks, their rows and
        the recent frames."""
        last = dict(self.last) if self.last else None
        if last:
            last["time"], last["requested"] = _iso(last["time"]), _iso(last["requested"])
        return {"format": FORMAT, "version": VERSION, "parameter_hash": self.parameter_hash,
                "config": self.config.model_dump(mode="json"), "source": self.source,
                "features": list(self.features or ()), "thresholds": self.thresholds,
                "first": self.first, "last": last, "skipped": list(self.skipped),
                "caps": dict(self.caps), "ids": dict(self.ids)}

    def open_tracks(self) -> list[tuple[dict, dict, np.ndarray, np.ndarray | None]]:
        """(scalars, summary, footprint, own outline) of each open track, in order."""
        return [(t.scalars(), self.meta[t.id], t.footprint, t.own) for t in self.open.values()]

    @classmethod
    def restore(cls, snapshot: dict, open_tracks, rows: dict[str, list[dict]],
                recent: list[_View], *, meta: dict[str, dict] | None = None,
                events: list[dict] | None = None, links: list[dict] | None = None) -> "Tracker":
        """A tracker from its state. Without ``meta`` (every track's summary) it is partial:
        it holds the open tracks only."""
        if snapshot.get("format") != FORMAT:
            raise ValueError("not a solarsight track catalogue")
        if snapshot.get("version") != VERSION:
            raise ValueError(f"track catalogue version {snapshot.get('version')}; this "
                             f"solarsight writes version {VERSION}: re-run the tracking")
        tracker = cls(TrackingConfig(**snapshot["config"]), source=snapshot["source"])
        tracker.features = tuple(snapshot["features"]) or None
        tracker.thresholds = snapshot["thresholds"]
        tracker.first, tracker.skipped = snapshot["first"], list(snapshot["skipped"])
        tracker.caps, tracker.ids = dict(snapshot["caps"]), dict(snapshot["ids"])
        last = snapshot["last"]
        if last:
            last = {**last, "time": pd.Timestamp(last["time"]),
                    "requested": _utc(last["requested"])}
        tracker.last = last
        tracker.recent = list(recent)
        for scalars, summary, footprint, own in open_tracks:
            t = _Open(**{**scalars, "view": tuple(scalars["view"]),
                         "own_view": tuple(scalars["own_view"])})
            t.footprint, t.own = footprint, own
            tracker.open[t.id] = t
            tracker.meta[t.id] = summary
        if meta is None:
            tracker.partial = True
        else:
            tracker.meta = meta
        tracker.rows = {tid: [] for tid in tracker.meta}
        for tid, rs in rows.items():
            if tid in tracker.rows:
                tracker.rows[tid] = list(rs)
        tracker.events, tracker.links = list(events or []), list(links or [])
        tracker._handed = (len(tracker.events), len(tracker.links))
        if tracker.parameter_hash != snapshot["parameter_hash"]:
            raise ValueError("tracking parameters changed since the catalogue was saved")
        return tracker

    def save(self, directory: str | Path) -> Path:
        from solarsight.tracking.store import save_tracker

        self._whole("save()")
        return save_tracker(self, Path(directory))

    @classmethod
    def load(cls, directory: str | Path) -> "Tracker":
        from solarsight.tracking.store import load_tracker

        return load_tracker(cls, Path(directory))
