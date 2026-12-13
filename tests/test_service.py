"""The live service: which times it requests, one ingest pass with the network and the model
replaced, and the read-only API over a small catalogue."""

import pandas as pd
import pytest
from synthetic_holes import FEATURES, THRESHOLDS, frame, lon_at, probabilities, when

from solarsight import inference
from solarsight.service.ingest import exclusive, ingest, next_requests
from solarsight.tracking import Tracker
from solarsight.tracking.database import Catalogue, run_for

T = pd.Timestamp


# ---------------------------------------------------------------- requests
def test_requests_backfill_daily_then_go_hourly():
    last = T("2026-11-21 00:00", tz="UTC")
    now = T("2026-11-25 05:20", tz="UTC")  # target 04:00, 100 hours after last
    got = next_requests(last, now, limit=50)
    assert [f"{t:%m-%d %H}" for t in got] == [
        "11-22 00", "11-23 00", "11-24 00",  # daily while more than 36 h behind
        "11-24 01", "11-24 02", *[f"11-24 {h:02d}" for h in range(3, 24)],
        "11-25 00", "11-25 01", "11-25 02", "11-25 03", "11-25 04"]
    assert next_requests(last, now, limit=2) == got[:2]
    assert next_requests(got[-1], now) == []
    assert next_requests(None, now) == [T("2026-11-25 04:00", tz="UTC")]
    hourly = next_requests(T("2026-11-25 03:00", tz="UTC"), now)
    assert hourly == [T("2026-11-25 04:00", tz="UTC")]


# ---------------------------------------------------------------- ingest
class FakeModel(inference.Model):
    """The model's interface, outlining fixed synthetic holes at the requested time."""

    def __init__(self, blobs, fail_at=None):
        self.name, self.features = "fake", list(FEATURES)
        self.thresholds, self.labels = dict(THRESHOLDS), {}
        self.blobs, self.fail_at = blobs, fail_at

    def predict(self, observation):
        requested = observation.requested
        if requested == self.fail_at:
            raise RuntimeError("model failed")
        k = (requested - when(0)) / pd.Timedelta(days=1)
        return inference.Detection(
            requested=requested, time=requested - pd.Timedelta(seconds=20),
            probabilities=probabilities(k, self.blobs), features=FEATURES,
            thresholds=dict(THRESHOLDS), labels={}, image=None,
            channels={w: "used" for w in inference.WAVELENGTHS}, model=self.name)


def fake_fetch(missing=(), down=()):
    def fetch(requested, *, store, tolerance):
        if requested in down:
            raise ConnectionError("Helioviewer unreachable")
        if requested in missing:
            raise LookupError("no AIA frame")
        return inference.Observation(requested, store, {}, {})
    return fetch


@pytest.fixture
def catalogue_path(tmp_path):
    path = tmp_path / "live.sqlite"
    Catalogue.create(path, Tracker(), features=FEATURES).close()
    return path


def runs_of(path) -> pd.DataFrame:
    with Catalogue(path) as c:
        return c._frame("SELECT requested, status, origin, message FROM runs ORDER BY requested")


def test_ingest_tracks_new_hours_and_records_what_happened(catalogue_path):
    blob = (5.0, lon_at(-30), 9.0)
    model = FakeModel([blob])
    first = ingest(catalogue_path, now=when(3 / 24), model=model, fetch=fake_fetch())
    assert [r.status for r in first] == ["tracked"]  # a new catalogue starts at the target
    missing = when(4 / 24)
    later = ingest(catalogue_path, now=when(8 / 24), model=model,
                   fetch=fake_fetch(missing={missing}))
    assert [r.status for r in later] == ["tracked", "no_data", "tracked", "tracked", "tracked"]
    runs = runs_of(catalogue_path)
    assert list(runs["status"]).count("tracked") == 5 and set(runs["origin"]) == {"hourly"}
    with Catalogue(catalogue_path) as c:
        tracks = c.tracks().tracks
        assert len(tracks) == 1 and tracks.iloc[0]["observed_days"] == 1
        frames = c._frame("SELECT * FROM channel_frames")
        assert len(frames) == 5 * 7 and set(frames["status"]) == {"used"}


def test_network_failure_is_retried_and_model_failure_is_not(catalogue_path):
    model = FakeModel([(5.0, lon_at(-30), 9.0)], fail_at=when(5 / 24))
    ingest(catalogue_path, now=when(3 / 24), model=model, fetch=fake_fetch())
    down = ingest(catalogue_path, now=when(6 / 24), model=model,
                  fetch=fake_fetch(down={when(4 / 24)}))
    assert [r.status for r in down] == ["tracked"]  # 03:00; 04:00 is not recorded
    got = ingest(catalogue_path, now=when(8 / 24), model=model, fetch=fake_fetch())
    assert [r.status for r in got] == ["tracked", "error"]  # stops after the error
    again = ingest(catalogue_path, now=when(8 / 24), model=model, fetch=fake_fetch())
    assert [r.status for r in again] == ["tracked", "tracked"]  # 06:00, 07:00; 05:00 is done
    assert "model failed" in runs_of(catalogue_path).set_index("status").loc["error", "message"]


def test_a_second_ingest_waits_for_none(catalogue_path):
    lock = catalogue_path.with_name(catalogue_path.name + ".lock")
    with exclusive(lock) as held:
        assert held is not None
        assert ingest(catalogue_path, now=when(3 / 24), model=FakeModel([]),
                      fetch=fake_fetch()) == []


# ---------------------------------------------------------------- API
@pytest.fixture
def site(tmp_path):
    path = tmp_path / "site.sqlite"
    Catalogue.create(path, Tracker(), features=FEATURES).close()
    blob = (0.0, lon_at(-40), 9.0)
    with Catalogue(path) as catalogue:
        tracker = catalogue.load()
        for k in range(4):
            f = frame(k, [blob])
            tracker.update(f)
            channels = [{"wavelength": 193, "status": "used", "image_id": 1000 + k,
                         "date_obs": f"{f.time:%Y-%m-%dT%H:%M:%S}", "width": 4096,
                         "height": 4096, "crpix1": 2048.5, "crpix2": 2048.5, "cdelt1": 0.6,
                         "crota2": 0.0, "r_sun": 1600.0}]
            catalogue.record(tracker, run_for(tracker, f, origin="archive",
                                              channel_frames=channels))
    from fastapi.testclient import TestClient

    from solarsight.service.app import create_app

    return TestClient(create_app(path))


def test_api_serves_status_timeline_runs_and_tracks(site):
    status = site.get("/api/status").json()
    assert status["runs"] == {"tracked": 4} and status["first"] == "2020-03-01"
    timeline = site.get("/api/timeline").json()
    assert [d[0] for d in timeline["days"]] == [f"2020-03-0{k}" for k in range(1, 5)]
    assert all(d[2] == 1 for d in timeline["days"])
    runs = site.get("/api/runs", params={"start": "2020-03-02", "end": "2020-03-03"}).json()
    assert len(runs["runs"]) == 2
    run = site.get(f"/api/runs/{runs['runs'][0][0]}").json()
    assert run["previous"] is not None and run["next"] is not None
    channel = run["channels"][0]
    assert channel["image_id"] == 1001
    a, b, c, d, e, f = channel["matrix"]
    assert (a, d, e, f) == (1600.0, -1600.0, 2048.0, 2048.0)
    (obj,) = run["objects"]
    assert obj["tracks"][0]["track_id"] == "CH-20200301-01"
    assert obj["tracks"][0]["birth"] == "record_start"
    assert obj["outline"] and set(run["outlines"]) == set(FEATURES)
    x, y = obj["disk_x"] / run["scale"], obj["disk_y"] / run["scale"]
    assert x == pytest.approx(-0.45, abs=0.05) and 0 < y < 0.2  # ~27° east; B0 = -7°
    track = site.get("/api/tracks/CH-20200301-01").json()
    assert len(track["observations"]) == 4 and track["track"]["open"] == 1
    assert site.get("/api/tracks/CH-19990101-01").status_code == 404
    assert site.get("/api/runs/999").status_code == 404
    assert site.get("/api/runs", params={"start": "x", "end": "y"}).status_code == 400
    page = site.get("/")
    assert page.status_code == 200 and "SolarSight live" in page.text
    assert site.get("/static/app.js").status_code == 200


def test_static_files_are_package_data():
    from importlib.resources import files

    static = files("solarsight.service") / "static"
    assert {"index.html", "app.js", "style.css"} <= {p.name for p in static.iterdir()}


def test_slides_are_served_under_slides_when_the_folder_exists(tmp_path):
    from fastapi.testclient import TestClient

    from solarsight.service.app import create_app

    deck = tmp_path / "slides"
    (deck / "assets").mkdir(parents=True)
    (deck / "index.html").write_text('<!DOCTYPE html><img src="assets/a.jpg">')
    (deck / "assets" / "a.mp4").write_bytes(bytes(range(256)) * 8)
    db = tmp_path / "cat.sqlite"  # never opened by these requests
    site = TestClient(create_app(db, slides=deck))
    bare = site.get("/slides", follow_redirects=False)
    assert bare.status_code in (301, 307) and bare.headers["location"].endswith("/slides/")
    page = site.get("/slides/")
    assert page.status_code == 200 and 'src="assets/a.jpg"' in page.text
    part = site.get("/slides/assets/a.mp4", headers={"Range": "bytes=0-9"})
    assert part.status_code == 206 and part.content == bytes(range(10))  # video seeking

    without = TestClient(create_app(db, slides=tmp_path / "missing"))
    assert without.get("/slides/").status_code == 404
    assert without.get("/static/app.js").status_code == 200
