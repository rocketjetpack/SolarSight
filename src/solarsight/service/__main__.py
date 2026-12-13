"""solarsight-service: run the live site, one ingest pass, or an hourly replay.

    solarsight-service serve  [--db PATH] [--port 8000] [--no-ingest] [--seed PATH] [--slides DIR]
    solarsight-service ingest [--db PATH] [--limit 12]
    solarsight-service init   [--db PATH]               # an empty catalogue, without a seed
    solarsight-service replay --db COPY --until 2026-11-28 [--report-only]

``--db`` defaults to $SOLARSIGHT_DB, else /data/solarsight.sqlite. ``--slides`` (a folder with
an index.html, served at /slides/ if it exists) defaults to $SOLARSIGHT_SLIDES, else /slides.
"""

import argparse
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

log = logging.getLogger("solarsight.service")


def _db_default() -> Path:
    return Path(os.environ.get("SOLARSIGHT_DB", "/data/solarsight.sqlite"))


def serve(args) -> None:
    import uvicorn

    from solarsight.service.app import create_app, slides_default

    if not args.db.exists():
        if args.seed and args.seed.is_file():
            import shutil

            log.info("copying the seed catalogue %s to %s", args.seed, args.db)
            args.db.parent.mkdir(parents=True, exist_ok=True)
            partial = args.db.with_name(args.db.name + ".partial")
            shutil.copyfile(args.seed, partial)
            partial.rename(args.db)
        else:
            from solarsight.service.ingest import create

            log.info("no catalogue at %s and no seed: starting an empty one", args.db)
            create(args.db).close()
    app = create_app(args.db, ingest=not args.no_ingest, every_minute=args.minute,
                     slides=args.slides or slides_default())
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=True,
                forwarded_allow_ips="*", log_level="info")


def ingest(args) -> None:
    from solarsight.service.ingest import ingest as run_ingest

    runs = run_ingest(args.db, limit=args.limit,
                      latency=timedelta(minutes=args.latency_minutes),
                      tolerance=timedelta(minutes=args.tolerance_minutes))
    counts = pd.Series([r.status for r in runs]).value_counts().to_dict()
    log.info("ingest: %d runs %s", len(runs), counts)


def init(args) -> None:
    from solarsight.service.ingest import create

    create(args.db).close()
    log.info("created %s", args.db)


def replay(args) -> None:
    """Hour by hour from the catalogue's last request to ``--until``, as the service would
    have run; then the flicker report. Use a copy of the seed: it grows."""
    from solarsight.service.ingest import ingest as run_ingest
    from solarsight.tracking.database import Catalogue

    with Catalogue(args.db) as catalogue:
        start = catalogue.last_requested()
    until = pd.Timestamp(args.until, tz="UTC")
    if not args.report_only:
        from solarsight import inference

        model = inference.load_model(os.environ.get("SOLARSIGHT_MODEL", "coronal-holes"),
                                     device=os.environ.get("SOLARSIGHT_DEVICE", "cpu"))
        now = start
        while now < until:
            now += pd.Timedelta(hours=1)
            run_ingest(args.db, now=now, model=model, latency=timedelta(0), limit=48)
    print(flicker_report(args.db, args.since or f"{start:%Y-%m-%d}"))


def flicker_report(db: Path, since: str) -> str:
    """Hole births, deaths, merges and separations per day: the hourly runs from ``since``
    against the 90 days of the catalogue before it."""
    import sqlite3

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        def rates(where: str, params) -> dict:
            days = con.execute(f"SELECT count(DISTINCT date), count(*) FROM runs "
                               f"WHERE status = 'tracked' AND {where}", params).fetchone()
            n_days = max(days[0], 1)
            births = dict(con.execute(
                f"SELECT kind, count(*) FROM events WHERE event = 'birth' AND {where} "
                f"AND track_id LIKE 'CH-%' GROUP BY kind", params))
            deaths = dict(con.execute(
                f"SELECT kind, count(*) FROM events WHERE event = 'death' AND {where} "
                f"AND track_id LIKE 'CH-%' GROUP BY kind", params))
            other = dict(con.execute(
                f"SELECT event, count(*) FROM events WHERE event IN ('merge', 'separate', "
                f"'split') AND {where} GROUP BY event", params))
            transient = con.execute(
                f"SELECT avg(transient) FROM tracks WHERE kind = 'hole' AND "
                f"{where.replace('date', 'first_seen')}", params).fetchone()[0]
            out = {"days": days[0], "runs per day": days[1] / n_days,
                   "births per day": sum(births.values()) / n_days,
                   "transient share": transient}
            out.update({f"birth {k} per day": v / n_days for k, v in sorted(births.items())})
            out.update({f"death {k} per day": v / n_days for k, v in sorted(deaths.items())})
            out.update({f"{k} per day": v / n_days for k, v in sorted(other.items())})
            return out

        before = f"{pd.Timestamp(since) - pd.Timedelta(days=90):%Y-%m-%d}"
        table = pd.DataFrame({
            f"archive {before} to {since}": rates("date >= ? AND date < ?", (before, since)),
            f"replay from {since}": rates("date >= ?", (since,))})
    finally:
        con.close()
    return ("Flicker report (tracks of model predictions)\n"
            + table.round(3).fillna(0).to_string())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="solarsight-service", description=__doc__.split(
        "\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("serve", "ingest", "init", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--db", type=Path, default=_db_default())
        if name == "serve":
            p.add_argument("--host", default=os.environ.get("SOLARSIGHT_HOST", "0.0.0.0"))
            p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
            p.add_argument("--no-ingest", action="store_true",
                           help="only serve the catalogue (no hourly runs)")
            p.add_argument("--minute", type=int, default=15,
                           help="minutes past each hour to run the ingest")
            p.add_argument("--seed", type=Path, default=os.environ.get("SOLARSIGHT_SEED"),
                           help="catalogue to start from when --db doesn't exist")
            p.add_argument("--slides", type=Path, default=None,
                           help="folder with an index.html to serve at /slides/ "
                                "(default: $SOLARSIGHT_SLIDES, else /slides)")
        if name == "ingest":
            p.add_argument("--limit", type=int,
                           default=int(os.environ.get("SOLARSIGHT_LIMIT", 12)),
                           help="most requests per pass")
            p.add_argument("--latency-minutes", type=int, default=60)
            p.add_argument("--tolerance-minutes", type=int, default=30)
        if name == "replay":
            p.add_argument("--until", required=True, help="replay up to this time (UTC)")
            p.add_argument("--since", help="report from this date (default: the replay's start)")
            p.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    {"serve": serve, "ingest": ingest, "init": init, "replay": replay}[args.command](args)


if __name__ == "__main__":
    main()
