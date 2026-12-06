"""solarsight.art.extremes: censoring-aware per-pixel extremes and the intensity unit."""

import numpy as np
import pandas as pd
import pytest

from solarsight.art.extremes import ExtremeStack, intensity_table
from solarsight.art.sources import SolarArchive
from solarsight.preprocessing.intensity import bytes_to_dn_per_s


def frames(values, censored):
    return [np.array(v, np.float32).reshape(1, -1) for v in values], \
        [np.array(c, bool).reshape(1, -1) for c in censored]


def test_minimum_keeps_value_frame_and_marks_clipped_extremes():
    # pixel 0: never clipped, darkest on frame 2
    # pixel 1: clipped (bound -1) on frames 1 and 3, cleaner values otherwise
    # pixel 2: an unclipped value below every clipped bound wins and stays dated
    vals, cens = frames(
        [[0.0, 0.0, -0.5], [-0.2, -1.0, -0.4], [-0.6, -0.3, -1.2], [-0.1, -1.0, -0.2]],
        [[0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 1, 1]])
    s = ExtremeStack((1, 3), "min")
    for k, (v, c) in enumerate(zip(vals, cens)):
        s.update(v, c, k)
    np.testing.assert_allclose(s.value[0], [-0.6, -1.0, -1.2])
    assert s.censored[0].tolist() == [False, True, False]
    assert s.arg[0].tolist() == [2, 2, 2]             # frame of the clean extreme
    assert s.arg_censored_first[0].tolist() == [-1, 1, 3]
    assert s.arg_censored_last[0].tolist() == [-1, 3, 3]
    assert s.n_censored[0].tolist() == [0, 2, 1]
    assert s.date_known()[0].tolist() == [True, False, True]


def test_tie_with_a_clipped_bound_counts_as_clipped():
    s = ExtremeStack((1, 1), "max")
    s.update(np.array([[2.0]]), np.array([[False]]), 0)
    s.update(np.array([[2.0]]), np.array([[True]]), 1)  # at least 2.0: maybe brighter
    assert s.censored[0, 0] and s.value[0, 0] == 2.0 and s.arg[0, 0] == 0


def test_order_does_not_matter_and_invalid_pixels_are_skipped():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(6, 4, 4)).astype(np.float32)
    c = rng.random((6, 4, 4)) < 0.2
    valid = rng.random((6, 4, 4)) > 0.1
    a, b = ExtremeStack((4, 4), "max"), ExtremeStack((4, 4), "max")
    for k in range(6):
        a.update(v[k], c[k], k, valid[k])
    for k in reversed(range(6)):
        b.update(v[k], c[k], k, valid[k])
    np.testing.assert_array_equal(a.value, b.value)
    np.testing.assert_array_equal(a.censored, b.censored)
    np.testing.assert_array_equal(a.arg, b.arg)
    masked = np.where(valid, v, -np.inf).max(axis=0)
    np.testing.assert_allclose(a.value, masked)
    assert (a.n == valid.sum(axis=0)).all()


def test_kind_is_checked():
    with pytest.raises(ValueError):
        ExtremeStack((2, 2), "median")


def test_intensity_table_divides_by_degradation():
    fresh = intensity_table(193, None, 1.0)
    aged = intensity_table(193, None, 0.5)
    np.testing.assert_allclose(fresh, np.log10(bytes_to_dn_per_s(np.arange(256), 193)))
    np.testing.assert_allclose(aged - fresh, np.log10(2.0))
    assert np.all(np.diff(fresh) > 0)


def test_archive_intensity_unit_uses_the_frame_date(cache):
    archive = SolarArchive(cache)
    row = archive.row("s0")
    factor = archive.degradation(193, pd.Timestamp(row["time"]))
    assert 0 < factor <= 1.0
    data = archive.frame("s0", 193, unit="intensity").data
    dn = archive.frame("s0", 193, unit="dn_per_s").data
    np.testing.assert_allclose(data, np.log10(dn / factor), rtol=1e-5)


def test_ties_go_to_the_earliest_frame_and_merge_matches_one_pass():
    rng = np.random.default_rng(1)
    v = rng.integers(0, 4, size=(8, 5, 5)).astype(np.float32)  # many exact ties
    c = rng.random((8, 5, 5)) < 0.15
    one = ExtremeStack((5, 5), "min")
    for k in range(8):
        one.update(v[k], c[k], k)
    a, b = ExtremeStack((5, 5), "min"), ExtremeStack((5, 5), "min")
    for k in (6, 1, 4, 7):
        a.update(v[k], c[k], k)
    for k in (3, 0, 5, 2):
        b.update(v[k], c[k], k)
    a.merge(b)
    for name in ("value", "censored", "arg", "clean_value", "arg_censored_first",
                 "arg_censored_last", "n", "n_censored"):
        np.testing.assert_array_equal(getattr(a, name), getattr(one, name), err_msg=name)
    clean = np.where(c, np.inf, v)
    expected = np.where(np.isfinite(clean.min(axis=0)), clean.argmin(axis=0), -1)
    np.testing.assert_array_equal(one.arg, expected)  # argmin returns the first minimum


def test_degradation_by_day_covers_the_span_with_padding():
    from solarsight.art.extremes import degradation_by_day, degradation_factors

    start = pd.Timestamp("2015-03-28 13:00", tz="UTC")
    end = pd.Timestamp("2015-04-02", tz="UTC")
    table = degradation_by_day(193, start, end)
    days = list(table)
    assert days[0] == pd.Timestamp("2015-03-26", tz="UTC")
    assert days[-1] == pd.Timestamp("2015-04-04", tz="UTC") and len(days) == 10
    np.testing.assert_array_equal(list(table.values()), degradation_factors(
        193, [d.to_pydatetime() for d in days]))
    assert table[(start + pd.Timedelta(hours=5)).normalize()] == table[days[2]]
