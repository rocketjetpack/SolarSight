"""NSSC coronal-hole masks: outline tracing, the move onto the canonical grid, matching."""

import numpy as np
import pandas as pd

from solarsight.preprocessing.labels import rasterize
from solarsight.preprocessing.nssc_cache import (
    MASK_HALF_WIDTH,
    MASK_SIZE,
    match_frames,
    to_canonical,
    trace,
)

T = pd.Timestamp("2014-06-01 03:00", tz="UTC")


def disk_blob(cx, cy, r, size=MASK_SIZE):
    yy, xx = np.mgrid[0:size, 0:size]
    return ((xx - cx) ** 2 + (yy - cy) ** 2 <= r**2).astype(np.uint8)


def canonical(mask, mask_time=T, frame_time=T, b0=0.0):
    polygons = []
    for outline in trace(mask)[0]:
        xy, _ = to_canonical(outline, mask_time, frame_time, b0, b0)
        polygons.append([tuple(p) for p in xy])
    return polygons


def resampled(mask, size):
    """The mask moved onto a size x size canonical grid by nearest neighbour (no rotation)."""
    from solarsight.preprocessing.geometry import canonical_center, canonical_radius
    c, r = canonical_center(size), canonical_radius(size)
    yy, xx = np.mgrid[0:size, 0:size]
    cm, rm = (MASK_SIZE - 1) / 2, MASK_SIZE / 2 / MASK_HALF_WIDTH
    col = np.rint(cm + (xx - c) / r * rm).astype(int).clip(0, MASK_SIZE - 1)
    row = np.rint(cm + (yy - c) / r * rm).astype(int).clip(0, MASK_SIZE - 1)
    return mask[row, col]


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_outline_reproduces_mask_without_rotation():
    mask = disk_blob(300, 200, 30) | disk_blob(150, 330, 12)
    got = rasterize(canonical(mask), 512).astype(bool)
    assert iou(got, resampled(mask, 512).astype(bool)) > 0.95


def test_holes_are_filled_and_counted():
    mask = disk_blob(256, 256, 40) & ~disk_blob(256, 256, 10)
    outlines, holes = trace(mask)
    assert len(outlines) == 1 and holes == 1
    assert rasterize(canonical(mask), 512)[255, 255] == 1


def test_north_is_up_and_east_left():
    mask = disk_blob(256, 100, 8)  # row 100: north of centre in the mask
    (polygon,) = canonical(mask)
    x, y = np.mean(polygon, axis=0)
    assert y < -0.5 and abs(x) < 0.05  # canonical y points down (south)


def test_rotation_moves_features_west():
    mask = disk_blob(256, 256, 8)
    (later,) = canonical(mask, mask_time=T, frame_time=T + pd.Timedelta(hours=24))
    (earlier,) = canonical(mask, mask_time=T, frame_time=T - pd.Timedelta(hours=24))
    # ~13.2 deg/day synodic at the equator: sin(13.2 deg) ~ 0.23 R_sun
    assert 0.20 < np.mean(later, axis=0)[0] < 0.26
    assert -0.26 < np.mean(earlier, axis=0)[0] < -0.20


def test_off_limb_vertices_are_pulled_onto_the_limb():
    mask = disk_blob(256, 20, 12)  # straddles the north limb (limb at row ~23)
    (polygon,) = canonical(mask)
    assert np.hypot(*np.asarray(polygon).T).max() <= 1.0


def test_matching_is_one_to_one_and_respects_the_gap():
    frames = pd.Series(pd.to_datetime(["2014-06-01 00:00", "2014-06-02 00:00",
                                       "2014-06-04 00:00"], utc=True))
    masks = pd.DataFrame({"mask": ["a", "b", "c", "d"], "mask_time": pd.to_datetime(
        ["2014-06-01 03:00", "2014-06-01 23:00", "2014-06-02 04:00", "2014-06-03 03:00"],
        utc=True)})
    m = match_frames(masks, frames, pd.Timedelta(hours=12)).set_index("mask")
    assert m.loc["a", "sample_index"] == 0 and m.loc["a", "match"] == "ok"
    assert m.loc["b", "sample_index"] == 1  # 1 h away, beats c (4 h) for frame 1
    assert m.loc["c", "match"] == "frame_taken"
    assert m.loc["d", "match"] == "no_frame"  # 21 h from the nearest frame
