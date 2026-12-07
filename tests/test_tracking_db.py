"""The SQLite catalogue: a tracker reloaded from it before every frame, as the hourly service
runs, must give what one tracker in memory gives."""

import numpy as np
import pandas as pd
import pytest
from synthetic_holes import (
    HOURLY_CONFIG,
    archive_like,
    frame,
    hourly_mix,
    lon_at,
    scenario,
)

from solarsight.config import TrackingConfig
from solarsight.tracking import Tracker, run
from solarsight.tracking.database import Catalogue, StaleCatalogue, run_for
from solarsight.tracking.outlines import disk_to_frame, rasterize, rings


def through_catalogue(path, frames, config=None, *, reload=True, every=1):
    """Each frame: load the tracker from the catalogue, update, record (as the service)."""
    tracker = Tracker(config)
    Catalogue.create(path, tracker, features=frames[0].features).close()
    catalogue = Catalogue(path)
    tracker = catalogue.load()
    for k, f in enumerate(frames):
        if reload:
            catalogue.close()
            catalogue = Catalogue(path)
            tracker = catalogue.load()
        tracker.update(f)
        if tracker.outcome == "done":
            continue
        catalogue.record(tracker, run_for(tracker, f, origin="test"),
                         commit=(k + 1) % every == 0)
    catalogue.commit()
    return catalogue


def assert_same(catalogue: Catalogue, tracker: Tracker):
    want, got = tracker.tables(), catalogue.export()
    for name in want:
        pd.testing.assert_frame_equal(got[name], want[name].reset_index(drop=True),
                                      check_dtype=False, check_exact=True, obj=name)


def assert_same_state(a: Tracker, b: Tracker):
    assert list(a.open) == list(b.open)
    for tid in a.open:
        x, y = a.open[tid], b.open[tid]
        assert x.scalars() == y.scalars()
        np.testing.assert_array_equal(x.footprint, y.footprint)
        assert (x.own is None) == (y.own is None)
    assert [v.requested for v in a.recent] == [v.requested for v in b.recent]
    assert a.snapshot() == b.snapshot()


def test_hourly_frames_through_the_catalogue_equal_one_run(tmp_path):
    frames, config = hourly_mix(), TrackingConfig(**HOURLY_CONFIG)
    full = run(frames, config=config)
    events = full.tables()["events"]
    deaths = set(events.loc[events["event"] == "death", "kind"])
    assert {"merged", "data_gap", "disappeared"} <= deaths  # the mix does what it says
    assert {"merge", "separate"} <= set(events["event"])
    catalogue = through_catalogue(tmp_path / "c.sqlite", frames, config)
    assert_same(catalogue, full)
    assert_same_state(catalogue.load(), full)
    statuses = dict(catalogue.db.execute("SELECT status, count(*) FROM runs GROUP BY status"))
    assert statuses["stale"] == 1 and statuses["unusable"] == 1
    assert "done" not in statuses


@pytest.mark.parametrize("name", ["scenario", "archive_like"])
def test_daily_frames_through_the_catalogue_equal_one_run(tmp_path, name):
    from synthetic_holes import ARCHIVE_CONFIG

    frames, config = ((scenario(), None) if name == "scenario"
                      else (archive_like(), TrackingConfig(**ARCHIVE_CONFIG)))
    catalogue = through_catalogue(tmp_path / "c.sqlite", frames, config, reload=False, every=5)
    assert_same(catalogue, run(frames, config=config))


def test_an_update_not_recorded_is_not_kept(tmp_path):
    frames = scenario()
    catalogue = through_catalogue(tmp_path / "c.sqlite", frames[:5])
    tracker = catalogue.load()
    tracker.update(frames[5])  # e.g. the process died before recording
    catalogue.close()
    catalogue = Catalogue(tmp_path / "c.sqlite")
    for f in frames[5:]:
        tracker = catalogue.load()
        tracker.update(f)
        catalogue.record(tracker, run_for(tracker, f, origin="test"))
    assert_same(catalogue, run(frames))


def test_partial_tracker_refuses_whole_catalogue_reads(tmp_path):
    catalogue = through_catalogue(tmp_path / "c.sqlite", scenario()[:4])
    tracker = catalogue.load()
    with pytest.raises(RuntimeError):
        tracker.tables()
    with pytest.raises(RuntimeError):
        tracker.save(tmp_path / "x")
    assert "hole tracks" in repr(catalogue.tracks())


def test_two_writers_cannot_both_record(tmp_path):
    frames = scenario()
    through_catalogue(tmp_path / "c.sqlite", frames[:3]).close()
    a, b = Catalogue(tmp_path / "c.sqlite"), Catalogue(tmp_path / "c.sqlite")
    ta, tb = a.load(), b.load()
    ta.update(frames[3])
    tb.update(frames[3])
    a.record(ta, run_for(ta, frames[3], origin="test"))
    with pytest.raises(StaleCatalogue):
        b.record(tb, run_for(tb, frames[3], origin="test"))


def test_daily_seed_then_hourly(tmp_path):
    """A catalogue of daily frames continued hourly on the last day's date: IDs count on."""
    a, b = (0.0, lon_at(-40), 8.0), (-25.0, lon_at(10), 8.0)
    c = (20.0, lon_at(-20), 8.0)
    frames = [frame(k, [a]) for k in range(3)]
    frames += [frame(2 + h / 24, [a, b] if h < 12 else [a, b, c]) for h in range(1, 24, 3)]
    catalogue = through_catalogue(tmp_path / "c.sqlite", frames)
    full = run(frames)
    assert_same(catalogue, full)
    ids = sorted(full.tables()["tracks"]["track_id"])
    assert ids == ["CH-20200301-01", "CH-20200303-01", "CH-20200303-02"]


# ---------------------------------------------------------------- outlines
def test_outline_rings_round_trip():
    from synthetic_holes import probabilities

    mask = probabilities(0, [(0.0, lon_at(-20), 12.0), (30.0, lon_at(25), 6.0)], 512)[0] > 0.5
    back = rasterize(rings(mask), 512)
    iou = (mask & back).sum() / (mask | back).sum()
    assert iou >= 0.98


def test_disk_to_frame_inverts_the_registration():
    from solarsight.preprocessing.geometry import (
        DiskGeometry,
        canonical_center,
        canonical_radius,
        registration_affine,
        transform_points,
    )

    geometry = DiskGeometry(cx=2051.3, cy=2040.2, radius=1601.7, crota2=7.5, width=4096,
                            height=4096)
    a, b, c, d, e, f = disk_to_frame(4096, 4096, crpix1=geometry.cx + 1,
                                     crpix2=4096 - geometry.cy, crota2=7.5, r_sun=1601.7)
    disk = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.3, -0.6]])
    frame_xy = np.column_stack([a * disk[:, 0] + c * disk[:, 1] + e,
                                b * disk[:, 0] + d * disk[:, 1] + f]) - 0.5  # pixel centres
    canonical = transform_points(registration_affine(geometry, 512), frame_xy)
    c0, r0 = canonical_center(512), canonical_radius(512)
    back = np.column_stack([(canonical[:, 0] - c0) / r0, (c0 - canonical[:, 1]) / r0])
    np.testing.assert_allclose(back, disk, atol=1e-9)


def test_tracks_on_picks_the_nearest_frame_of_the_day():
    a = (0.0, lon_at(-40), 8.0)
    frames = [frame(h / 24, [a]) for h in range(0, 24, 6)]
    tracks = run(frames).result()
    rows = tracks.on("2020-03-01 13:00")
    assert len(rows) == 1 and rows["time"].iloc[0] == pd.Timestamp("2020-03-01 12:00", tz="UTC")
