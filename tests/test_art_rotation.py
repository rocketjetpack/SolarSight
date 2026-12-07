"""art/rotation: the shared-view fast path (derotate.view/carry/remap, outlines.distance)
against the direct float64 path (derotate.warp/sample), and the gap fill."""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROTATION = Path(__file__).resolve().parents[1] / "art" / "rotation"
T = pd.Timestamp("2024-05-10 07:00", tz="UTC")


@pytest.fixture
def rot(monkeypatch):
    pytest.importorskip("sunpy")
    monkeypatch.syspath_prepend(str(ROTATION))
    return importlib.import_module("derotate"), importlib.import_module("outlines")


def smooth_image(size, seed=0):
    import cv2

    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.uniform(0, 100, (size, size)).astype(np.float32), (0, 0), 6)


def test_carry_matches_warp(rot):
    derotate, _ = rot
    out = derotate.Disk(240, 121.3, 118.7, 96.0)
    src = derotate.Disk(512, 255.5, 256.2, 200.0)
    grid = out.coords()
    t_src = T - pd.Timedelta(days=0.7)
    old = derotate.warp(out, T, src, t_src, grid)
    new = derotate.carry(derotate.view(grid, T), src, t_src)
    for a, b in ((old.rows, new.rows), (old.cols, new.cols), (old.z, new.z), (old.lon, new.lon)):
        assert np.array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(new.rows, old.rows, atol=2e-3)
    np.testing.assert_allclose(new.cols, old.cols, atol=2e-3)
    np.testing.assert_allclose(new.z, old.z, atol=1e-5)
    np.testing.assert_allclose(new.lon, old.lon, atol=1e-3)
    image = smooth_image(512)
    np.testing.assert_allclose(derotate.remap(image, new, fill=-1.0),
                               derotate.sample(image, old, fill=-1.0), atol=2e-3)


def test_distance_matches_the_direct_path(rot, monkeypatch):
    derotate, ol = rot
    monkeypatch.setitem(ol.CMD_FADE, "coronal_hole", (60.0, 70.0))
    yy, xx = np.mgrid[0:ol.FIELD, 0:ol.FIELD].astype(np.float32)
    field = np.clip(np.hypot(xx - 1100, yy - 900) - 150, -ol.CLIP, ol.CLIP).astype(np.float16)
    preds = [ol.Prediction(T - pd.Timedelta(hours=10), "a", {"coronal_hole": field}),
             ol.Prediction(T + pd.Timedelta(hours=14), "b", {"coronal_hole": field[::-1].copy()})]
    out = derotate.Disk(300, 150.2, 149.5, 120.0)
    grid = out.coords()
    d, fade = ol.distance(preds, "coronal_hole", T, out, grid)
    assert d.dtype == np.float32 and fade.dtype == np.float32
    # the direct path: float64 warp + scipy sample, as the outlines were drawn before
    num, den, lon = np.zeros(d.shape), np.zeros(d.shape), None
    u = (T - preds[0].time) / (preds[1].time - preds[0].time)
    for p, wt in ((preds[0], 1 - u), (preds[1], u)):
        w = derotate.warp(out, T, ol.FIELD_DISK, p.time, grid)
        vis = wt * ol.smoothstep(0.0, 0.08, np.nan_to_num(w.z, nan=-1))
        num += vis * derotate.sample(p.fields["coronal_hole"].astype(np.float32), w, fill=ol.CLIP)
        den += vis
        lon = w.lon
    ref = np.where(den > 1e-6, num / np.maximum(den, 1e-6), ol.CLIP)
    ref = ref * out.radius / ol.FIELD_DISK.radius
    np.testing.assert_allclose(d, ref, atol=2e-3)
    np.testing.assert_allclose(fade, 1 - ol.smoothstep(60, 70, np.abs(np.nan_to_num(lon, nan=90))),
                               atol=1e-5)
    v = derotate.view(grid, T)  # a shared view gives the same; one of another time is refused
    np.testing.assert_array_equal(ol.distance(preds, "coronal_hole", T, out, v)[0], d)
    with pytest.raises(ValueError):
        ol.distance(preds, "coronal_hole", T + pd.Timedelta(hours=1), out, v)


def test_fill_blends_neighbours_carried_to_the_time(rot):
    derotate, _ = rot
    frames = importlib.import_module("frames")
    disk = derotate.Disk(128, 63.5, 63.5, 50.0)
    image = smooth_image(128, 3) + 10
    same, _ = frames.fill(T, [(image, disk, T)])  # one neighbour at the time itself
    np.testing.assert_allclose(same, image, rtol=1e-6)
    a, b = (image, disk, T - pd.Timedelta(hours=3)), (2 * image, disk, T + pd.Timedelta(hours=1))
    out64, _ = frames.fill(T, [a, b])
    out32, _ = frames.fill(T, [a, b], np.float32)
    assert out64.dtype == np.float64 and out32.dtype == np.float32
    np.testing.assert_allclose(out32, out64, rtol=1e-5)
    corner = (0, 0)  # off the disk: the unrotated images blended 1/4 : 3/4 in time
    assert out64[corner] == pytest.approx(0.25 * image[corner] + 0.75 * 2 * image[corner])
