"""Coronal-hole tracking on synthetic holes: spherical caps fixed in Carrington coordinates,
drawn on the disk with the real B0 and L0 of each day, so they rotate as real holes do."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synthetic_holes import (
    ARCHIVE_CONFIG,
    FEATURES,
    THRESHOLDS,
    angles,
    archive_like,
    frame,
    lon_at,
    pair,
    probabilities,
    scenario,
)

from solarsight.config import TrackingConfig
from solarsight.tracking import Tracker, run
from solarsight.tracking.grid import CarringtonGrid
from solarsight.tracking.objects import find_holes
from solarsight.tracking.store import Tracks

GOLDEN = Path(__file__).parent / "data" / "tracking_golden"


def tracks_of(frames, config=None) -> Tracks:
    return run(frames, config=config).result()


def holes(t: Tracks) -> pd.DataFrame:
    return t.tracks[t.tracks["kind"] == "hole"].set_index("track_id")


# ---------------------------------------------------------------- geometry and objects
def test_grid_areas_and_visibility():
    grid = CarringtonGrid(0.5)
    assert grid.area.sum() == pytest.approx(2e6)  # two hemispheres
    mu = grid.mu(0.0, 100.0)
    assert grid.area[mu > 0].sum() == pytest.approx(1e6, rel=1e-3)
    centre = np.argmax(mu)
    assert abs(grid.lat[centre]) < 0.5 and abs(grid.lon[centre] - 100) < 0.5
    row, col, _ = grid.pixels(0.0, 100.0, 512, cells=np.array([centre]))
    assert abs(row[0] - 255.5) <= 1 and abs(col[0] - 255.5) <= 1
    moved = grid.rotate(np.array([centre]), 10.0, "howard")
    assert grid.lon[moved[0]] > grid.lon[centre]  # the equator outruns Carrington's rate


def test_holes_definition():
    b0, l0 = angles(0)
    blobs = [(0.0, lon_at(0), 10.0),     # disk centre
             (5.0, lon_at(-87), 6.0),    # on the east limb: inflated area, little core
             (90.0, 0.0, 22.0),          # north polar cap
             (-20.0, lon_at(30), 8.0)]
    table = find_holes(probabilities(0, blobs, 512), FEATURES, THRESHOLDS, b0, l0).table
    assert list(table["kind"]).count("cap") == 1 and len(table) == 3  # the sliver is out
    centre = table[(table["kind"] == "hole") & (table["lat"].abs() < 2)].iloc[0]
    assert centre["area_msh"] == pytest.approx(1e6 * (1 - np.cos(np.radians(10))), rel=0.02)
    assert abs(centre["lon"]) < 0.5
    assert centre["area_coronal_hole"] == pytest.approx(centre["area_msh"])
    assert centre["overlap"] == pytest.approx(1.0)
    cap = table[table["kind"] == "cap"].iloc[0]
    assert cap["hemisphere"] == "N" and cap["lat"] > 75
    assert cap["edge_lat"] == pytest.approx(68, abs=1.5)


# ---------------------------------------------------------------- lifetimes
def test_rotates_in_and_out():
    blob = (10.0, lon_at(-100), 8.0)  # behind the east limb on day 0
    t = tracks_of(frame(k, [blob]) for k in range(16))
    h = holes(t)
    assert len(h) == 1
    track = h.iloc[0]
    assert (track["birth"], track["death"]) == ("rotated_in", "rotated_out")
    assert not track["transient"]
    first = track["first_seen"]
    assert h.index[0] == f"CH-{first.replace('-', '')}-01"
    assert 9 <= track["observed_days"] <= 13
    assert abs(track["cmp_lon"]) < 8
    assert t.history(h.index[0])["status"].eq("observed").all()


def test_appears_and_disappears():
    blob = (-15.0, lon_at(-60), 9.0)  # fades near the central meridian
    frames = [frame(k, [blob] if 3 <= k <= 6 else []) for k in range(10)]
    h = holes(tracks_of(frames))
    assert len(h) == 1
    track = h.iloc[0]
    assert (track["birth"], track["death"]) == ("appeared", "disappeared")
    assert (track["first_seen"], track["last_seen"]) == ("2020-03-04", "2020-03-07")
    assert track["death_date"] == "2020-03-07"


def test_darkness_before_and_after():
    blob = (-15.0, lon_at(-60), 9.0)
    outlined = [frame(k, [blob] if 3 <= k <= 6 else [], dark=[blob]) for k in range(10)]
    h = holes(tracks_of(outlined))  # dark all along: the model was late, then lost it
    assert len(h) == 1
    track = h.iloc[0]
    assert (track["birth"], track["death"]) == ("appeared", "disappeared")
    assert track["dark_before"] == pytest.approx(1.0) and track["dark_after"] == pytest.approx(1.0)
    formed = [frame(k, [blob] if 3 <= k <= 6 else [], dark=[blob] if 3 <= k <= 6 else [])
              for k in range(10)]
    t = tracks_of(formed)  # dark only while outlined
    track = holes(t).iloc[0]
    assert track["dark_before"] == pytest.approx(0.0, abs=0.05)
    assert track["dark_after"] == pytest.approx(0.0, abs=0.05)
    assert (t.history(track.name)["contrast"].dropna() < -100).sum() == 4


def test_small_region_that_grows_is_not_a_new_hole():
    small, grown = (10.0, lon_at(-40), 1.5), (10.0, lon_at(-40), 3.0)  # ~340 and ~1,370 MSH
    h = holes(tracks_of(frame(k, [small] if k < 3 else [grown]) for k in range(6)))
    assert len(h) == 1 and h.iloc[0]["birth"] == "grew"
    assert h.iloc[0]["first_seen"] == "2020-03-04"


def test_one_missing_day_is_bridged():
    blob = (5.0, lon_at(-40), 9.0)
    frames = [frame(k, [] if k == 3 else [blob]) for k in range(7)]
    t = tracks_of(frames)
    h = holes(t)
    assert len(h) == 1 and h.iloc[0]["death"] == "record_end" and h.iloc[0]["open"]
    status = t.history(h.index[0]).set_index("date")["status"]
    assert status["2020-03-04"] == "missed" and status.drop("2020-03-04").eq("observed").all()


def test_faint_day_is_not_a_miss():
    blob = (5.0, lon_at(-40), 9.0)
    frames = [frame(k, [(*blob, 0.4)] if k in (2, 3, 4) else [blob]) for k in range(7)]
    t = tracks_of(frames)
    h = holes(t)
    assert len(h) == 1 and h.iloc[0]["open"]
    assert (t.history(h.index[0])["status"] == "faint").sum() == 3


def test_data_gap_ends_tracks():
    blob = (0.0, lon_at(-30), 9.0)
    days = [*range(0, 4), *range(20, 24)]
    frames = [frame(k, [(0.0, lon_at(-30, 20), 9.0)] if k >= 20 else [blob]) for k in days]
    h = holes(tracks_of(frames))
    assert len(h) == 2
    before, after = h.sort_values("first_seen").to_dict("records")
    assert before["death"] == "data_gap" and after["birth"] == "after_gap"


def test_degraded_days_neither_start_nor_end():
    blob = (0.0, lon_at(-30), 9.0)
    frames = [frame(0, []), frame(1, [blob], channels=3), frame(2, [], channels=3),
              frame(3, [blob])]
    t = tracks_of(frames)
    h = holes(t)
    assert len(h) == 1 and h.iloc[0]["first_seen"] == "2020-03-04"
    unusable = tracks_of([frame(0, [blob]), frame(1, [], channels=1), frame(2, [blob])])
    assert unusable.info["skipped"] == ["2020-03-02"] and len(holes(unusable)) == 1


# ---------------------------------------------------------------- splits and merges
def test_split_starts_a_track():
    frames = [frame(k, pair(k, 8 if k < 4 else 22)) for k in range(8)]
    t = tracks_of(frames)
    h = holes(t)
    assert len(h) == 2
    parent = h[h["birth"] != "split"].iloc[0]
    child = h[h["birth"] == "split"]
    assert len(child) == 1 and child.iloc[0]["split_from"] == parent.name
    assert child.iloc[0]["first_seen"] == "2020-03-05"
    assert ((t.events["event"] == "split") & (t.events["track_id"] == parent.name)).sum() == 1


def test_merge_then_split_returns_ids():
    separation = {**dict.fromkeys(range(4), 24), **dict.fromkeys(range(4, 7), 8),
                  **dict.fromkeys(range(7, 10), 24)}
    t = tracks_of(frame(k, pair(k, separation[k], cmd=-60)) for k in range(10))
    h = holes(t)
    assert len(h) == 2 and h["open"].all()  # the same two IDs throughout
    for tid in h.index:
        status = t.history(tid).set_index("date")["status"]
        assert status.loc["2020-03-05":"2020-03-07"].eq("merged").all()
        assert status.drop(status.loc["2020-03-05":"2020-03-07"].index).eq("observed").all()
    west, east = sorted(h.index, key=lambda i: t.history(i)["lon"].iloc[-1])
    assert t.history(west)["lon"].iloc[0] < t.history(east)["lon"].iloc[0]  # nobody swapped
    assert set(t.events["event"]) >= {"merge", "separate"}


def test_long_merge_ends_the_smaller():
    big, small = (0.0, lon_at(-58), 9.0), (0.0, lon_at(-38), 6.0)
    grown = (0.0, lon_at(-42), 10.0)  # the small hole grows into the big one
    frames = [frame(k, [big, small] if k < 3 else [big, grown]) for k in range(11)]
    t = tracks_of(frames, TrackingConfig(max_merge_days=4))
    h = holes(t)
    assert len(h) == 2
    smaller = h.loc[h["peak_area_msh"].idxmin()]
    larger = h.loc[h["peak_area_msh"].idxmax()]
    assert smaller["death"] == "merged" and smaller["merged_into"] == larger.name
    assert smaller["death_date"] == "2020-03-04" and smaller["last_seen"] == "2020-03-03"
    assert (t.history(smaller.name)["status"] == "merged").sum() == 0
    assert larger["open"]
    assert t.history(larger.name)["status"].eq("observed").all()  # it absorbed the smaller
    assert ((t.events["event"] == "merge") & (t.events["track_id"] == larger.name)).sum() == 1


def test_rejoining_split_is_transient():
    sep = {0: 8, 1: 8, 2: 22, 3: 8, 4: 8, 5: 8}
    t = tracks_of(frame(k, pair(k, sep[k])) for k in range(6))
    h = holes(t)
    child = h[h["birth"] == "split"].iloc[0]
    assert child["death"] == "rejoined" and child["transient"]
    assert child["merged_into"] == child["split_from"]


# ---------------------------------------------------------------- polar caps
def test_polar_cap_holds_one_id_through_a_year():
    cap = (90.0, 0.0, 25.0)
    t = tracks_of(frame(k, [cap]) for k in range(0, 366, 5))
    assert holes(t).empty
    caps = t.tracks[t.tracks["kind"] == "cap"]
    assert caps["track_id"].tolist() == ["PCH-N-20200301"] and caps["open"].all()
    assert t.history("PCH-N-20200301")["edge_lat"].dropna().between(63, 67).all()


def test_cap_ends_after_long_absence():
    cap = (-90.0, 0.0, 25.0)  # south: the pole faces Earth from about December to June
    frames = [frame(k, [cap] if k < 10 else []) for k in range(0, 120, 2)]
    t = tracks_of(frames, TrackingConfig(cap_absent_days=20))
    caps = t.tracks[t.tracks["kind"] == "cap"]
    assert len(caps) == 1 and caps.iloc[0]["death"] == "disappeared"


# ---------------------------------------------------------------- catalogue
def test_incremental_equals_full(tmp_path):
    frames = scenario()
    full = run(frames)
    first = run(frames[:6])
    first.save(tmp_path / "cat")
    resumed = Tracker.load(tmp_path / "cat")
    for f in frames[6:]:
        resumed.update(f)
    assert not resumed.update(frames[-1])  # a day already done changes nothing
    a, b = full.tables(), resumed.tables()
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name], check_dtype=False)
    resumed.save(tmp_path / "cat")
    loaded = Tracks.load(tmp_path / "cat")
    pd.testing.assert_frame_equal(loaded.tracks, a["tracks"], check_dtype=False)
    assert loaded.info["parameter_hash"] == full.parameter_hash
    assert "hole tracks" in repr(loaded)


def test_tracks_api(tmp_path):
    t = run(scenario()).result()
    day = t.on("2020-03-08")
    assert len(day) >= 2 and day["area_msh"].is_monotonic_decreasing
    tid = day["track_id"].iloc[0]
    assert t.history(tid)["track_id"].eq(tid).all()
    with pytest.raises(KeyError):
        t.history("CH-19990101-01")
    import matplotlib

    matplotlib.use("Agg")
    axes = t.plot(tid)
    assert len(axes) == 2
    assert len(t.select()) <= len(t.select(transient=True, caps=True))


# ---------------------------------------------------------------- cadence
@pytest.mark.parametrize("name", ["scenario", "archive_like"])
def test_daily_results_match_the_golden_tables(name):
    """Tables made by the tracker before it took frames at any cadence (state version 1)."""
    frames, config = ((scenario(), None) if name == "scenario"
                      else (archive_like(), TrackingConfig(**ARCHIVE_CONFIG)))
    tracker = run(frames, config=config)
    assert tracker.parameter_hash == (GOLDEN / name / "parameter_hash").read_text().strip()
    for table, got in tracker.tables().items():
        want = pd.read_parquet(GOLDEN / name / f"{table}.parquet")
        pd.testing.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False,
                                      check_exact=True)


def test_stale_and_repeated_frames_are_skipped():
    blob = (5.0, lon_at(-40), 9.0)
    tracker = Tracker()
    assert tracker.update(frame(0, [blob])) and tracker.outcome == "used"
    assert not tracker.update(frame(0, [blob])) and tracker.outcome == "done"
    same = frame(0.25, [blob], offset_minutes=-6 * 60)  # 06:00 answered by the 00:00 image
    assert not tracker.update(same) and tracker.outcome == "stale"
    assert not tracker.update(frame(0.5, [blob], channels=1)) and tracker.outcome == "unusable"
    assert tracker.update(frame(0.75, [blob])) and tracker.outcome == "used"
    assert len(tracker.rows[next(iter(tracker.open))]) == 2


def test_hourly_frames_behave_like_days():
    blob = (10.0, lon_at(-100), 8.0)  # behind the east limb at hour 0
    hourly = run(frame(h / 24, [blob]) for h in range(0, 16 * 24, 3))
    track = hourly.tables()["tracks"].iloc[0]
    assert len(hourly.tables()["tracks"]) == 1
    assert (track["birth"], track["death"]) == ("rotated_in", "rotated_out")
    assert track["track_id"].startswith(f"CH-{track['first_seen'].replace('-', '')}-01")
    daily = run(frame(k, [blob]) for k in range(16)).tables()["tracks"].iloc[0]
    assert abs(pd.Timestamp(track["first_seen"]) - pd.Timestamp(daily["first_seen"])
               ) <= pd.Timedelta(days=1)
    # Two faint-free misses in view end a track after two days, not two frames.
    fade = (-15.0, lon_at(-60), 9.0)
    frames = [frame(h / 24, [fade] if h < 4 * 24 else []) for h in range(0, 8 * 24, 6)]
    tracks = run(frames).tables()["tracks"]
    assert len(tracks) == 1 and tracks.iloc[0]["death"] == "disappeared"
    events = run(frames).tables()["events"]
    death = events[events["event"] == "death"].iloc[0]
    assert death["date"] == "2020-03-04"  # its last frame seen: day 3, 18:00


def test_ids_count_on_through_a_date():
    a, b = (0.0, lon_at(-40), 8.0), (-25.0, lon_at(10), 8.0)
    tracker = run([frame(0, [a]), frame(0.5, [a, b])])
    ids = sorted(tracker.open)
    assert ids == ["CH-20200301-01", "CH-20200301-02"]
    assert tracker.meta["CH-20200301-02"]["birth"] == "appeared"
