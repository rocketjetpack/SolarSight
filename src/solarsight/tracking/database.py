"""A tracking catalogue in SQLite that grows frame by frame: what the live service writes every
hour and its web pages read.

It holds the same four tables as the parquet catalogue (``tracking.store``), plus
- ``runs``: one row per requested time, whatever happened (tracked, unusable, stale,
  no_data, error), with the observer angles and where it came from (archive, backfill,
  hourly);
- ``channel_frames``: per run and channel, the Helioviewer image id and the header values
  that place it (``outlines.disk_to_frame``);
- ``objects``: every hole and cap the frame held, with its outline; ``outlines``: each
  convention's predicted region per run;
- ``state``, ``state_open`` and ``state_frames``: the tracker's state. Only open tracks are
  kept in it: ``Catalogue.load`` returns a partial tracker (``Tracker.restore``).

Each ``record`` is one transaction, so a crash leaves the catalogue as it was before the frame.
Objects map to track IDs by a join on (run, object) with ``observations``, which merge
expiry may rewrite. Times are fixed-width UTC ISO strings (``tracker._iso``).
"""

import json
import sqlite3
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.tracking.objects import is_hole_feature
from solarsight.tracking.store import SEEN, TRACK_COLUMNS, Tracks, _info
from solarsight.tracking.tracker import (
    EVENT_COLUMNS,
    LINK_COLUMNS,
    Tracker,
    _iso,
    _utc,
    _View,
)

SCHEMA_VERSION = 1
FORMAT = "solarsight-catalogue"
RUN_STATUS = ("tracked", "unusable", "stale", "done", "no_data", "error")
TRACK_EXTRA = ["first_time", "last_time", "observed_frames"]

_TEXT = {"date", "time", "track_id", "kind", "status", "quality", "group", "hemisphere",
         "first_seen", "last_seen", "birth", "death", "death_date", "split_from",
         "merged_into", "cmp_date", "first_time", "last_time", "event", "other", "outline"}
_INT = {"object", "span_days", "observed_days", "observed_frames"}
_BOOL = {"attached_to_cap", "open", "transient", "abrupt", "linked"}


def _type(column: str) -> str:
    if column in _TEXT:
        return "TEXT"
    if column in _INT or column in _BOOL:
        return "INTEGER"
    return "REAL"


def _q(column: str) -> str:
    return f'"{column}"'


def observation_columns(features) -> list[str]:
    """The columns of ``Tracks.observations`` for these features (``Tracker._row``)."""
    holes = [f for f in features if is_hole_feature(f)]
    return ["date", "time", "track_id", "kind", "status", "quality", "object", "group",
            "attached_to_cap", "visible_fraction", "lat", "lon", "carrington_lon", "area_msh",
            "core_area_msh", *[f"area_{f}" for f in holes], "overlap", "mu",
            "mean_probability", "contrast", "edge_lat", "x", "y"]


def object_columns(features) -> list[str]:
    """The columns of ``objects``: the ``find_holes`` table, contrast and outline."""
    holes = [f for f in features if is_hole_feature(f)]
    return ["object", "kind", "hemisphere", "attached_to_cap", "lat", "lon", "carrington_lon",
            "area_msh", "core_area_msh", *[f"area_{f}" for f in holes], "overlap", "mu",
            "mean_probability", "x", "y", "edge_lat", "contrast", "outline"]


def _schema(features) -> str:
    def cols(names, extra=""):
        return ",\n  ".join([*(f"{_q(c)} {_type(c)}" for c in names), *filter(None, [extra])])

    observations = [c for c in observation_columns(features)]
    objects = [c for c in object_columns(features) if c != "object"]
    return f"""
CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE runs (
  run_id INTEGER PRIMARY KEY,
  requested TEXT NOT NULL UNIQUE,
  date TEXT NOT NULL,
  time TEXT,
  status TEXT NOT NULL,
  quality TEXT,
  b0_deg REAL, l0_deg REAL, channels INTEGER, has_193 INTEGER, size INTEGER,
  origin TEXT NOT NULL,
  model TEXT,
  message TEXT,
  ingested_at TEXT NOT NULL);
CREATE UNIQUE INDEX runs_tracked_time ON runs(time) WHERE status = 'tracked';
CREATE INDEX runs_date ON runs(date);
CREATE TABLE channel_frames (
  run_id INTEGER NOT NULL REFERENCES runs ON DELETE CASCADE,
  wavelength INTEGER NOT NULL,
  status TEXT NOT NULL,
  image_id INTEGER, date_obs TEXT, width INTEGER, height INTEGER,
  crpix1 REAL, crpix2 REAL, cdelt1 REAL, crota2 REAL, r_sun REAL,
  PRIMARY KEY (run_id, wavelength));
CREATE TABLE objects (
  run_id INTEGER NOT NULL REFERENCES runs ON DELETE CASCADE,
  "object" INTEGER NOT NULL,
  {cols(objects)},
  PRIMARY KEY (run_id, "object"));
CREATE TABLE outlines (
  run_id INTEGER NOT NULL REFERENCES runs ON DELETE CASCADE,
  feature TEXT NOT NULL,
  geometry TEXT NOT NULL,
  PRIMARY KEY (run_id, feature));
CREATE TABLE observations (
  run_id INTEGER NOT NULL REFERENCES runs,
  {cols(observations)},
  PRIMARY KEY (track_id, time));
CREATE INDEX observations_run ON observations(run_id, "object");
CREATE INDEX observations_date ON observations(date);
CREATE TABLE tracks (
  {cols(TRACK_COLUMNS + TRACK_EXTRA)},
  PRIMARY KEY (track_id));
CREATE INDEX tracks_first ON tracks(first_seen);
CREATE INDEX tracks_last ON tracks(last_seen);
CREATE TABLE events (seq INTEGER PRIMARY KEY, {cols(EVENT_COLUMNS)});
CREATE INDEX events_track ON events(track_id);
CREATE INDEX events_date ON events(date);
CREATE TABLE links (seq INTEGER PRIMARY KEY, {cols(LINK_COLUMNS)});
CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE state_open (
  position INTEGER PRIMARY KEY, track_id TEXT NOT NULL UNIQUE,
  scalars TEXT NOT NULL, meta TEXT NOT NULL, footprint BLOB NOT NULL, own BLOB);
CREATE TABLE state_frames (
  requested TEXT PRIMARY KEY, b0 REAL NOT NULL, l0 REAL NOT NULL, cells BLOB NOT NULL,
  image BLOB, image_size INTEGER, reference TEXT NOT NULL);
"""


def _value(v):
    """A Python value sqlite3 can bind: numpy scalars unwrapped, NaN as NULL, times as ISO."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, pd.Timestamp):
        return _iso(v)
    return v


def _cells(blob: bytes | None) -> np.ndarray | None:
    return None if blob is None else np.frombuffer(blob, "<i4").astype(np.int32)


def _blob(cells: np.ndarray | None) -> bytes | None:
    return None if cells is None else np.asarray(cells, "<i4").tobytes()


def _json(value) -> str:
    return json.dumps(value, allow_nan=True)


@dataclass
class Run:
    """One requested time and what came of it. ``status``: tracked (the tracker used it),
    unusable, stale or done (it skipped it), no_data (nothing to fetch) or error.
    ``channel_frames``: per channel, status, image_id, date_obs, width, height, crpix1,
    crpix2, cdelt1, crota2 and r_sun."""

    requested: pd.Timestamp
    status: str
    origin: str
    time: pd.Timestamp | None = None
    quality: str | None = None
    b0_deg: float | None = None
    l0_deg: float | None = None
    channels: int | None = None
    has_193: bool | None = None
    size: int | None = None
    model: str | None = None
    message: str = ""
    channel_frames: list[dict] = field(default_factory=list)
    objects: pd.DataFrame | None = None   # find_holes table, contrast and outline (JSON)
    outlines: dict[str, list] | None = None


_OUTCOME_STATUS = {"used": "tracked", "unusable": "unusable", "stale": "stale",
                   "done": "done"}


def run_for(tracker: Tracker, frame, *, origin: str, model: str | None = None,
            channel_frames=(), outlines: bool = True) -> Run:
    """The run for ``frame`` after ``tracker.update(frame)``: its status, and for a tracked
    frame the objects (with outlines) and each convention's outline."""
    from solarsight.tracking.outlines import feature_outlines, object_outlines

    status = _OUTCOME_STATUS[tracker.outcome]
    run = Run(requested=frame.requested, status=status, origin=origin, time=frame.time,
              quality=frame.quality(tracker.config), b0_deg=frame.b0_deg,
              l0_deg=frame.l0_deg, channels=frame.channels, has_193=frame.has_193,
              size=int(frame.probabilities.shape[-1]), model=model,
              channel_frames=list(channel_frames))
    if status == "tracked" and outlines:
        holes, table = tracker.latest
        shapes = object_outlines(holes.labels)
        objects = table.reset_index(drop=True).copy()
        objects["outline"] = [_json(shapes.get(int(o), [])) for o in objects["object"]]
        run.objects = objects
        run.outlines = feature_outlines(frame.probabilities, frame.features, frame.thresholds)
    return run


class StaleCatalogue(RuntimeError):
    """Another writer changed the catalogue since this tracker was loaded."""


class Catalogue:
    """A SQLite tracking catalogue. ``readonly`` opens it for reading only (the web pages)."""

    def __init__(self, path: str | Path, *, readonly: bool = False):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"no catalogue at {self.path}")
        if readonly:
            self.db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True,
                                      check_same_thread=False)
        else:
            self.db = sqlite3.connect(self.path, isolation_level=None, timeout=60)
            self.db.execute("PRAGMA journal_mode = WAL")
            self.db.execute("PRAGMA synchronous = NORMAL")
        self.db.execute("PRAGMA foreign_keys = ON")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(f"{self.path}: catalogue schema {version}, expected "
                             f"{SCHEMA_VERSION}")
        info = dict(self.db.execute("SELECT key, value FROM info"))
        self.features = tuple(json.loads(info["features"]))
        self.columns = observation_columns(self.features)
        self.revision: int | None = None

    # ------------------------------------------------------------------ create and load
    @classmethod
    def create(cls, path: str | Path, tracker: Tracker, *, features=None) -> "Catalogue":
        """A new catalogue holding ``tracker``'s state (a new tracker, usually). ``features``:
        the model's, if the tracker has seen no frame yet."""
        path = Path(path)
        features = tuple(features or tracker.features or ())
        if not features:
            raise ValueError("the catalogue needs the model's features")
        if tracker.last is not None:
            raise ValueError("create a catalogue from a new tracker, then record its frames")
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, isolation_level=None)
        try:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(_schema(features))
            db.executemany("INSERT INTO info VALUES (?, ?)", [
                ("format", FORMAT), ("features", _json(list(features))),
                ("columns", _json(observation_columns(features))),
                ("note", "tracks of model predictions, not observations")])
            db.execute("INSERT INTO state VALUES ('revision', '0')")
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        finally:
            db.close()
        catalogue = cls(path)
        catalogue.revision = 0
        catalogue.begin()
        catalogue._write_state(tracker, recent_known=set())
        catalogue.commit()
        return catalogue

    def load(self) -> Tracker:
        """The tracker, holding its open tracks only (partial)."""
        state = dict(self.db.execute("SELECT key, value FROM state"))
        self.revision = int(state["revision"])
        snapshot = json.loads(state["tracker"])
        open_tracks = [(json.loads(s), json.loads(m), _cells(f), _cells(o)) for s, m, f, o in
                       self.db.execute("SELECT scalars, meta, footprint, own FROM state_open "
                                       "ORDER BY position")]
        ids = [s["id"] for s, *_ in open_tracks]
        rows: dict[str, list[dict]] = {i: [] for i in ids}
        if ids:
            marks = ",".join("?" * len(ids))
            frame = self._frame(f"SELECT * FROM observations WHERE track_id IN ({marks}) "
                                "ORDER BY track_id, time", ids)
            for record in self._observations(frame).to_dict("records"):
                rows[record["track_id"]].append(record)
        recent = []
        for requested, b0, l0, cells, image, size, reference in self.db.execute(
                "SELECT * FROM state_frames ORDER BY requested"):
            if image is not None:
                image = np.frombuffer(zlib.decompress(image), np.uint8).reshape(size, size)
            recent.append(_View(_utc(requested), b0, l0, _cells(cells), image,
                                json.loads(reference)))
        return Tracker.restore(snapshot, open_tracks, rows, recent)

    # ------------------------------------------------------------------ write
    def begin(self) -> None:
        if not self.db.in_transaction:
            self.db.execute("BEGIN IMMEDIATE")
            revision = int(self.db.execute(
                "SELECT value FROM state WHERE key = 'revision'").fetchone()[0])
            if self.revision is not None and revision != self.revision:
                self.db.execute("ROLLBACK")
                raise StaleCatalogue(f"{self.path} changed since it was loaded")
            self.revision = revision

    def commit(self) -> None:
        if self.db.in_transaction:
            self.revision += 1
            self.db.execute("UPDATE state SET value = ? WHERE key = 'revision'",
                            (str(self.revision),))
            self.db.execute("COMMIT")

    def rollback(self) -> None:
        if self.db.in_transaction:
            self.db.execute("ROLLBACK")

    def record(self, tracker: Tracker | None, run: Run, *, commit: bool = True) -> int:
        """Write one run and, unless it is an error (when ``tracker`` may be half-updated),
        the tracker's changes and state. One transaction with ``commit``."""
        if run.status not in RUN_STATUS:
            raise ValueError(f"run status {run.status!r}")
        self.begin()
        try:
            run_id = self._insert_run(run)
            if tracker is not None and run.status != "error":
                self._write_changes(tracker)
            if commit:
                self.commit()
        except BaseException:
            self.rollback()
            raise
        return run_id

    def _insert_run(self, run: Run) -> int:
        cursor = self.db.execute(
            "INSERT INTO runs (requested, date, time, status, quality, b0_deg, l0_deg, "
            "channels, has_193, size, origin, model, message, ingested_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [_value(v) for v in (
                _iso(run.requested), f"{_utc(run.requested):%Y-%m-%d}",
                None if run.time is None else _iso(run.time), run.status, run.quality,
                run.b0_deg, run.l0_deg, run.channels, run.has_193, run.size, run.origin,
                run.model, run.message, _iso(pd.Timestamp.now(tz="UTC")))])
        run_id = cursor.lastrowid
        keys = ["status", "image_id", "date_obs", "width", "height", "crpix1", "crpix2",
                "cdelt1", "crota2", "r_sun"]
        self.db.executemany(
            f"INSERT INTO channel_frames (run_id, wavelength, {', '.join(keys)}) "
            f"VALUES ({', '.join('?' * (len(keys) + 2))})",
            [[run_id, int(c["wavelength"]), *(_value(c.get(k)) for k in keys)]
             for c in run.channel_frames])
        if run.objects is not None and len(run.objects):
            columns = [c for c in object_columns(self.features) if c in run.objects.columns]
            self.db.executemany(
                f"INSERT INTO objects (run_id, {', '.join(map(_q, columns))}) "
                f"VALUES ({', '.join('?' * (len(columns) + 1))})",
                [[run_id, *(_value(v) for v in row)]
                 for row in run.objects[columns].itertuples(index=False)])
        for feature, geometry in (run.outlines or {}).items():
            self.db.execute("INSERT INTO outlines VALUES (?, ?, ?)",
                            (run_id, feature, _json(geometry)))
        return run_id

    def _write_changes(self, tracker: Tracker) -> None:
        recent_known = {r for (r,) in self.db.execute("SELECT requested FROM state_frames")}
        changes = tracker.drain(evict=True)
        times = [since for since, _ in changes.rows.values() if since is not None]
        run_of = {}
        if times:
            run_of = dict(self.db.execute(
                "SELECT time, run_id FROM runs WHERE status = 'tracked' AND time >= ?",
                (_iso(min(times)),)))
        columns = self.columns
        insert = (f"INSERT INTO observations (run_id, {', '.join(map(_q, columns))}) "
                  f"VALUES ({', '.join('?' * (len(columns) + 1))})")
        for tid, (since, rows) in changes.rows.items():
            if since is None:
                continue
            self.db.execute("DELETE FROM observations WHERE track_id = ? AND time >= ?",
                            (tid, _iso(since)))
            self.db.executemany(insert, [[run_of[_iso(r["time"])],
                                          *(_value(r[c]) for c in columns)] for r in rows])
        track_columns = TRACK_COLUMNS + TRACK_EXTRA
        self.db.executemany(
            f"INSERT OR REPLACE INTO tracks ({', '.join(map(_q, track_columns))}) "
            f"VALUES ({', '.join('?' * len(track_columns))})",
            [[_value(v) for v in row]
             for row in changes.tracks[track_columns].itertuples(index=False)])
        self.db.executemany(
            f"INSERT INTO events ({', '.join(map(_q, EVENT_COLUMNS))}) "
            f"VALUES ({', '.join('?' * len(EVENT_COLUMNS))})",
            [[_value(e[c]) for c in EVENT_COLUMNS] for e in changes.events])
        self.db.executemany(
            f"INSERT INTO links ({', '.join(map(_q, LINK_COLUMNS))}) "
            f"VALUES ({', '.join('?' * len(LINK_COLUMNS))})",
            [[_value(e[c]) for c in LINK_COLUMNS] for e in changes.links])
        self._write_state(tracker, recent_known)

    def _write_state(self, tracker: Tracker, recent_known: set[str]) -> None:
        snapshot = tracker.snapshot()
        self.db.execute("INSERT OR REPLACE INTO state VALUES ('tracker', ?)", (_json(snapshot),))
        for key in ("parameter_hash", "config", "source", "thresholds"):
            self.db.execute("INSERT OR REPLACE INTO info VALUES (?, ?)",
                            (key, _json(snapshot[key])))
        self.db.execute("DELETE FROM state_open")
        self.db.executemany(
            "INSERT INTO state_open VALUES (?, ?, ?, ?, ?, ?)",
            [(k, s["id"], _json(s), _json(m), _blob(f), _blob(o))
             for k, (s, m, f, o) in enumerate(tracker.open_tracks())])
        kept = {_iso(v.requested): v for v in tracker.recent}
        gone = recent_known - set(kept)
        self.db.executemany("DELETE FROM state_frames WHERE requested = ?",
                            [(r,) for r in gone])
        for requested, v in kept.items():
            if requested in recent_known:
                continue
            image = None if v.image is None else zlib.compress(
                np.ascontiguousarray(v.image, np.uint8).tobytes(), 6)
            self.db.execute("INSERT INTO state_frames VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (requested, float(v.b0), float(v.l0), _blob(v.cells), image,
                             None if v.image is None else int(v.image.shape[-1]),
                             _json(v.reference)))

    # ------------------------------------------------------------------ read
    def _frame(self, sql: str, params=()) -> pd.DataFrame:
        cursor = self.db.execute(sql, params)
        names = [d[0] for d in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=names)

    @staticmethod
    def _typed(frame: pd.DataFrame) -> pd.DataFrame:
        for c in frame.columns:
            if c in _BOOL:
                frame[c] = frame[c].astype(bool)
            elif c in _INT:
                frame[c] = frame[c].astype("int64")
            elif c in _TEXT:
                frame[c] = frame[c].astype(object).where(frame[c].notna(), np.nan)
            else:
                frame[c] = frame[c].astype(float)
        return frame

    def _observations(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = self._typed(frame[self.columns].copy())
        frame["time"] = pd.to_datetime(frame["time"], utc=True, format="ISO8601")
        return frame

    def last_requested(self) -> pd.Timestamp | None:
        value = self.db.execute("SELECT max(requested) FROM runs").fetchone()[0]
        return None if value is None else _utc(value)

    def export(self) -> dict[str, pd.DataFrame]:
        """The four tables, as ``Tracker.tables()`` gives them for a run of the same frames."""
        observations = self._observations(self._frame(
            "SELECT * FROM observations ORDER BY date, kind, track_id, time"))
        tracks = self._typed(self._frame(
            f"SELECT {', '.join(map(_q, TRACK_COLUMNS))} FROM tracks "
            "ORDER BY first_seen, track_id"))
        events = self._typed(self._frame(
            f"SELECT {', '.join(map(_q, EVENT_COLUMNS))} FROM events ORDER BY date, seq"))
        links = self._typed(self._frame(
            f"SELECT {', '.join(map(_q, LINK_COLUMNS))} FROM links ORDER BY seq"))
        return {"observations": observations, "tracks": tracks, "events": events,
                "links": links}

    def info(self) -> dict:
        state = dict(self.db.execute("SELECT key, value FROM state"))
        return _info(json.loads(state["tracker"]))

    def tracks(self) -> Tracks:
        """The whole catalogue as ``Tracks``."""
        return Tracks(**self.export(), info=self.info())

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


__all__ = ["Catalogue", "Run", "SEEN", "StaleCatalogue", "observation_columns",
           "object_columns", "run_for"]
