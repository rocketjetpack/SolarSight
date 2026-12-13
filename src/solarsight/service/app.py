"""The web service: a read-only JSON API over the tracking catalogue, the page that scrubs
through it, and (with ``ingest``) an hourly task that runs ``solarsight.service.ingest`` in a
subprocess.

    GET /api/status                 catalogue, last runs, counts
    GET /api/timeline               per day: runs, holes seen, largest total hole area
    GET /api/runs?start=&end=       tracked runs between two dates (compact)
    GET /api/runs/{run_id}          one run: channels (Helioviewer ids and the disk-to-image
                                    matrix), objects with their track IDs, outlines
    GET /api/tracks/{track_id}      one track: summary, observations, events
"""

import asyncio
import json
import logging
import os
import sqlite3
import sys
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import pandas as pd

from solarsight.preprocessing.geometry import canonical_center, canonical_radius
from solarsight.tracking.outlines import SCALE, disk_to_frame

log = logging.getLogger("solarsight.service")
STATIC = Path(__file__).parent / "static"
RECENT = pd.Timedelta(days=7)  # merge expiry may still rewrite runs this recent
LABELS = {"coronal_hole": "SCSS-Net convention", "coronal_hole_nssc": "NSSC convention"}


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _rows(cursor) -> list[dict]:
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


class Reader:
    """Read-only queries on a catalogue file; one connection per call (cheap for SQLite)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            yield db
        finally:
            db.close()

    def revision(self, db) -> str:
        return db.execute("SELECT value FROM state WHERE key = 'revision'").fetchone()[0]

    def info(self, db) -> dict:
        info = {k: json.loads(v) if k not in ("format", "note") else v
                for k, v in db.execute("SELECT key, value FROM info")}
        state = json.loads(db.execute(
            "SELECT value FROM state WHERE key = 'tracker'").fetchone()[0])
        info.update(first=state["first"], last=(state["last"] or {}).get("date", ""))
        return info

    def status(self) -> dict:
        with self.connect() as db:
            info = self.info(db)
            counts = dict(db.execute("SELECT status, count(*) FROM runs GROUP BY status"))
            origins = dict(db.execute("SELECT origin, count(*) FROM runs GROUP BY origin"))
            last = _rows(db.execute(
                "SELECT run_id, requested, time, status, origin, model, message, ingested_at "
                "FROM runs ORDER BY requested DESC LIMIT 1"))
            tracked = _rows(db.execute(
                "SELECT run_id, requested, time, ingested_at FROM runs "
                "WHERE status = 'tracked' ORDER BY requested DESC LIMIT 1"))
            open_tracks = db.execute("SELECT count(*) FROM state_open").fetchone()[0]
            revision = self.revision(db)
        lag = None
        if tracked:
            lag = (_now() - pd.Timestamp(tracked[0]["time"])).total_seconds() / 3600
        return {"features": info["features"], "labels": {f: LABELS.get(f, f)
                                                         for f in info["features"]},
                "parameter_hash": info.get("parameter_hash"), "first": info["first"],
                "last": info["last"], "note": info.get("note"), "runs": counts,
                "origins": origins, "last_run": last[0] if last else None,
                "last_tracked": tracked[0] if tracked else None, "hours_behind": lag,
                "open_tracks": open_tracks, "revision": revision}

    def timeline(self) -> tuple[str, list]:
        with self.connect() as db:
            rows = db.execute("""
                WITH area AS (
                  SELECT run_id, sum(area_msh) AS area, count(*) AS holes FROM objects
                  WHERE kind = 'hole' GROUP BY run_id)
                SELECT r.date, count(*), max(coalesce(a.holes, 0)),
                       max(coalesce(a.area, 0)), min(r.run_id)
                FROM runs r LEFT JOIN area a ON a.run_id = r.run_id
                WHERE r.status = 'tracked' GROUP BY r.date ORDER BY r.date""").fetchall()
            return self.revision(db), [[d, n, h, round(a), first] for d, n, h, a, first in rows]

    def runs(self, start: str, end: str) -> list:
        with self.connect() as db:
            rows = db.execute("""
                SELECT r.run_id, r.requested, r.time, r.origin,
                       (SELECT count(*) FROM objects o WHERE o.run_id = r.run_id
                        AND o.kind = 'hole')
                FROM runs r WHERE r.status = 'tracked' AND r.date BETWEEN ? AND ?
                ORDER BY r.requested""", (start, end)).fetchall()
        return [list(r) for r in rows]

    def run(self, run_id: int) -> dict | None:
        with self.connect() as db:
            run = _rows(db.execute(
                "SELECT run_id, requested, date, time, status, quality, b0_deg, l0_deg, "
                "channels, has_193, size, origin, model FROM runs WHERE run_id = ?",
                (run_id,)))
            if not run:
                return None
            run = run[0]
            info = self.info(db)
            channels = _rows(db.execute(
                "SELECT * FROM channel_frames WHERE run_id = ? ORDER BY wavelength",
                (run_id,)))
            objects = _rows(db.execute(
                "SELECT * FROM objects WHERE run_id = ? ORDER BY object", (run_id,)))
            tracks = _rows(db.execute(
                "SELECT object, track_id, kind, status, \"group\" FROM observations "
                "WHERE run_id = ? AND status IN ('observed', 'merged') ORDER BY track_id",
                (run_id,)))
            summaries = {}
            ids = sorted({t["track_id"] for t in tracks})
            if ids:
                marks = ",".join("?" * len(ids))
                summaries = {r["track_id"]: r for r in _rows(db.execute(
                    f"SELECT track_id, birth, death, first_seen, last_seen, open, transient, "
                    f"split_from, merged_into FROM tracks WHERE track_id IN ({marks})", ids))}
            neighbours = db.execute(
                "SELECT (SELECT run_id FROM runs WHERE status = 'tracked' AND requested < ? "
                "ORDER BY requested DESC LIMIT 1), (SELECT run_id FROM runs WHERE status = "
                "'tracked' AND requested > ? ORDER BY requested LIMIT 1)",
                (run["requested"], run["requested"])).fetchone()
            outlines = {f: json.loads(g) for f, g in db.execute(
                "SELECT feature, geometry FROM outlines WHERE run_id = ?", (run_id,))}
        size = run["size"] or 512
        c0, r0 = canonical_center(size), canonical_radius(size)
        for c in channels:
            c["matrix"] = (disk_to_frame(c["width"], c["height"], c["crpix1"], c["crpix2"],
                                         c["crota2"], c["r_sun"])
                           if c.get("image_id") else None)
        by_object: dict[int, list] = {}
        for t in tracks:
            by_object.setdefault(t.pop("object"), []).append(
                {**t, **{k: v for k, v in summaries.get(t["track_id"], {}).items()
                         if k != "track_id"}})
        for o in objects:
            o["outline"] = json.loads(o["outline"]) if o.get("outline") else []
            o["disk_x"] = round((o.pop("x") - c0) / r0 * SCALE)
            o["disk_y"] = round((c0 - o.pop("y")) / r0 * SCALE)
            o["tracks"] = by_object.get(o["object"], [])
            o.pop("run_id", None)
        return {"run": run, "features": info["features"],
                "labels": {f: LABELS.get(f, f) for f in info["features"]},
                "channels": channels, "objects": objects, "outlines": outlines,
                "previous": neighbours[0], "next": neighbours[1], "scale": SCALE}

    def track(self, track_id: str) -> dict | None:
        with self.connect() as db:
            track = _rows(db.execute("SELECT * FROM tracks WHERE track_id = ?", (track_id,)))
            if not track:
                return None
            observations = _rows(db.execute(
                "SELECT * FROM observations WHERE track_id = ? ORDER BY time", (track_id,)))
            events = _rows(db.execute(
                "SELECT date, event, kind, other FROM events WHERE track_id = ? ORDER BY seq",
                (track_id,)))
        keep = ("run_id", "date", "time", "status", "quality", "group", "lat", "lon",
                "area_msh", "core_area_msh", "contrast")
        return {"track": track[0], "events": events,
                "observations": [{k: v for k, v in o.items()
                                  if k in keep or k.startswith("area_")}
                                 for o in observations]}


async def _ingest_forever(db: Path, every_minute: int, timeout_s: int) -> None:
    """Run ``ingest`` now and then each hour at ``every_minute`` past, in a subprocess."""
    while True:
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "solarsight.service", "ingest", "--db", str(db))
            try:
                await asyncio.wait_for(proc.wait(), timeout_s)
            except TimeoutError:
                log.warning("ingest took over %d s: stopped", timeout_s)
                proc.kill()
                await proc.wait()
        except Exception:  # noqa: BLE001 - keep the schedule alive
            log.exception("could not run ingest")
        now = _now()
        start = now.floor("h") + pd.Timedelta(minutes=every_minute)
        if start <= now:
            start += pd.Timedelta(hours=1)
        await asyncio.sleep((start - now).total_seconds())


def create_app(db: str | Path, *, ingest: bool = False, every_minute: int = 15,
               timeout_s: int = 50 * 60, slides: str | Path | None = None):
    """The site: the page at /, the API under /api. ``slides``: a folder with an index.html,
    served at /slides/ when it exists (a talk's deck, mounted into the container)."""
    from fastapi import FastAPI, HTTPException, Response
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    db = Path(db)
    reader = Reader(db)

    @asynccontextmanager
    async def lifespan(app):
        task = (asyncio.create_task(_ingest_forever(db, every_minute, timeout_s))
                if ingest else None)
        yield
        if task:
            task.cancel()

    app = FastAPI(title="SolarSight live", lifespan=lifespan, docs_url="/api/docs",
                  redoc_url=None, openapi_url="/api/openapi.json")
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    def cached(response: Response, recent: bool):
        response.headers["Cache-Control"] = ("public, max-age=300" if recent
                                             else "public, max-age=86400")

    @app.get("/api/status")
    def status(response: Response):
        try:
            result = reader.status()
        except FileNotFoundError:
            raise HTTPException(503, "no catalogue yet") from None
        response.headers["Cache-Control"] = "no-cache"
        return result

    @app.get("/api/timeline")
    def timeline(response: Response):
        revision, days = reader.timeline()
        response.headers["Cache-Control"] = "public, max-age=600"
        response.headers["ETag"] = f'"{revision}"'
        return {"columns": ["date", "runs", "holes", "area_msh", "first_run"], "days": days}

    @app.get("/api/runs")
    def runs(start: str, end: str, response: Response):
        try:
            start, end = (f"{pd.Timestamp(d):%Y-%m-%d}" for d in (start, end))
        except ValueError:
            raise HTTPException(400, "start and end: dates") from None
        cached(response, recent=pd.Timestamp(end, tz="UTC") > _now() - RECENT)
        return {"columns": ["run_id", "requested", "time", "origin", "holes"],
                "runs": reader.runs(start, end)}

    @app.get("/api/runs/{run_id}")
    def run(run_id: int, response: Response):
        result = reader.run(run_id)
        if result is None:
            raise HTTPException(404, "no such run")
        cached(response, recent=pd.Timestamp(result["run"]["requested"]) > _now() - RECENT
               or result["next"] is None)
        return result

    @app.get("/api/tracks/{track_id}")
    def track(track_id: str, response: Response):
        result = reader.track(track_id)
        if result is None:
            raise HTTPException(404, "no such track")
        t = result["track"]
        cached(response, recent=bool(t["open"]) or pd.Timestamp(
            t["death_date"] or t["last_seen"], tz="UTC") > _now() - RECENT)
        return result

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    if slides is not None and (Path(slides) / "index.html").is_file():
        # html=True: /slides/ serves index.html (and /slides redirects there, so the deck's
        # relative asset paths resolve under /slides/). Range requests work, for the videos.
        app.mount("/slides", StaticFiles(directory=slides, html=True), name="slides")
    elif slides is not None:
        log.info("no slides at %s: /slides not served", slides)
    return app


def slides_default() -> Path:
    return Path(os.environ.get("SOLARSIGHT_SLIDES", "/slides"))


def app_from_env():
    """For ``uvicorn --factory solarsight.service.app:app_from_env``."""
    return create_app(os.environ.get("SOLARSIGHT_DB", "/data/solarsight.sqlite"),
                      ingest=os.environ.get("SOLARSIGHT_INGEST", "1") == "1",
                      slides=slides_default())
