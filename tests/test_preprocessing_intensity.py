import numpy as np
import pytest

from solarsight.preprocessing.intensity import (
    HV_SCALING,
    ChannelNorm,
    build_lut,
    bytes_to_dn_per_s,
    fit_channel_norm,
    histogram_quantile,
    quantile_map,
    relative_log,
)


def jp2gen_forward(dn: np.ndarray, wavelength: int) -> np.ndarray:
    """Helioviewer's byte scaling as written in jp2gen (bytscl of the clipped curve)."""
    s = HV_SCALING[wavelength]
    if wavelength == 171:
        v = np.clip(np.maximum(dn - 5, 0.1) ** 0.5, 1, 40)
        return np.round((v - 1) / 39 * 255)
    v = np.log10(np.clip(dn, s.low, s.high))
    return np.round((v - np.log10(s.low)) / (np.log10(s.high) - np.log10(s.low)) * 255)


@pytest.mark.parametrize("wavelength", sorted(HV_SCALING))
def test_inverse_round_trips_the_jp2gen_scaling(wavelength):
    b = np.arange(256)
    assert np.array_equal(jp2gen_forward(bytes_to_dn_per_s(b, wavelength), wavelength), b)


@pytest.mark.parametrize("wavelength", sorted(HV_SCALING))
def test_inverse_hits_clip_limits(wavelength):
    s = HV_SCALING[wavelength]
    lo, hi = bytes_to_dn_per_s(np.array([0, 255]), wavelength)
    assert lo == pytest.approx(s.low) and hi == pytest.approx(s.high)


def test_histogram_quantile_interpolates_within_bins():
    h = np.zeros(256)
    h[100] = 10
    assert histogram_quantile(h, 0.5) == pytest.approx(100.0)
    assert histogram_quantile(h, 0.0) == pytest.approx(99.5)
    h[101] = 10
    assert histogram_quantile(h, 0.5) == pytest.approx(100.5)


def test_quantile_map_matches_a_shifted_distribution_and_is_monotonic():
    rng = np.random.default_rng(0)
    source = np.bincount(np.clip(rng.normal(80, 15, 200_000), 0, 255).astype(int), minlength=256)
    target = np.bincount(np.clip(rng.normal(65, 20, 200_000), 0, 255).astype(int), minlength=256)
    mapping = quantile_map(source, target)
    assert np.all(np.diff(mapping) >= 0)
    # The source median maps to the target median; spread is rescaled by 20/15.
    assert mapping[80] == pytest.approx(65, abs=1.0)
    assert mapping[95] - mapping[80] == pytest.approx(20, abs=1.5)


@pytest.mark.parametrize("wavelength", [94, 171, 193])
def test_relative_log_is_zero_at_the_median(wavelength):
    table = relative_log(wavelength, median_byte=100.0)
    assert table[100] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(table) > 0)


def test_relative_log_cancels_a_multiplicative_brightness_change():
    """Dimming a log-scaled channel shifts bytes; the relative values do not change."""
    s = HV_SCALING[193]
    per_byte = (np.log10(s.high) - np.log10(s.low)) / 255
    shift = round(np.log10(2.0) / per_byte)  # bytes for a factor-2 dimming
    bright = relative_log(193, median_byte=120.0)
    dim = relative_log(193, median_byte=120.0 - shift)
    assert dim[60 - shift] == pytest.approx(bright[60], abs=1e-9)


def test_harmonized_table_uses_the_mapped_median():
    mapping = np.clip(np.arange(256) - 10.0, 0, 255)  # level-1.0 bytes 10 too bright
    table = relative_log(193, median_byte=110.0, harmonization=mapping)
    assert table[110] == pytest.approx(0.0, abs=1e-12)


def test_fit_channel_norm_and_build_lut():
    rng = np.random.default_rng(1)
    hists, medians = [], []
    for centre in (90, 100, 110):
        h = np.bincount(np.clip(rng.normal(centre, 20, 50_000), 0, 255).astype(int),
                        minlength=256)
        hists.append(h)
        medians.append(histogram_quantile(h, 0.5))
    norm = fit_channel_norm(193, np.array(hists), np.array(medians), [None] * 3)
    assert norm.floor < 0 < norm.ceil and norm.std > 0
    lut = build_lut(193, medians[0], norm)
    assert lut.dtype == np.float32 and np.all(np.diff(lut) >= 0)
    # Every frame is clipped at the common limits. The brightest frame's own dark
    # limit lies below the common floor, so its byte 0 sits exactly on the floor;
    # likewise the darkest frame's byte 255 sits on the common ceiling.
    z = lambda y: (y - norm.mean) / norm.std  # noqa: E731
    assert build_lut(193, medians[-1], norm)[0] == pytest.approx(z(norm.floor), rel=1e-5)
    assert build_lut(193, medians[0], norm)[255] == pytest.approx(z(norm.ceil), rel=1e-5)
    for m in medians:
        table = build_lut(193, m, norm)
        assert table.min() >= z(norm.floor) - 1e-5 and table.max() <= z(norm.ceil) + 1e-5
    # The pooled z-scored on-disk values have mean ~0 and std ~1.
    values = np.concatenate([np.repeat(build_lut(193, m, norm), h) for m, h in zip(medians, hists)])
    assert values.mean() == pytest.approx(0, abs=1e-3)
    assert values.std() == pytest.approx(1, abs=1e-3)


def test_channel_norm_round_trips_through_json():
    norm = ChannelNorm(floor=-1.0, ceil=1.0, mean=0.1, std=0.3)
    assert ChannelNorm(**norm.model_dump()) == norm


def test_clip_budget_limits_clipping_for_a_strongly_degrading_channel():
    """A frame whose median sits just above byte 0 would set a very high floor."""
    rng = np.random.default_rng(2)
    hists, medians = [], []
    for centre in (120, 110, 100, 25):  # the last frame: median close to the dark limit
        h = np.bincount(np.clip(rng.normal(centre, 25, 50_000), 0, 255).astype(int),
                        minlength=256)
        hists.append(h)
        medians.append(histogram_quantile(h, 0.5))
    strict = fit_channel_norm(335, np.array(hists), np.array(medians), [None] * 4,
                              max_clip_fraction=1.0)
    budget = fit_channel_norm(335, np.array(hists), np.array(medians), [None] * 4,
                              max_clip_fraction=0.01)
    assert budget.floor < strict.floor

    def clipped(norm):
        below = sum(h[relative_log(335, m) < norm.floor].sum() for h, m in zip(hists, medians))
        return below / sum(h.sum() for h in hists)

    assert clipped(strict) > 0.05
    assert clipped(budget) <= 0.0101


def test_level_shift_and_quantile_map_ignore_sparse_tails():
    from solarsight.preprocessing.intensity import level_shift

    rng = np.random.default_rng(3)
    a = np.bincount(np.clip(rng.normal(100, 20, 100_000), 0, 255).astype(int), minlength=256)
    b = np.bincount(np.clip(rng.normal(100, 20, 100_000), 0, 255).astype(int), minlength=256)
    assert level_shift(a, b) < 1.0
    mapping = quantile_map(a, b)
    assert np.abs(mapping - np.arange(256)).max() < 3.0  # near identity, even in the tails


@pytest.mark.parametrize("wavelength", sorted(HV_SCALING))
def test_histogram_mean_of_inverted_bytes_matches_the_direct_mean(wavelength):
    from solarsight.preprocessing.frame import _mean_dn_per_s

    image = np.random.default_rng(wavelength).integers(0, 256, (257, 263), dtype=np.uint8)
    direct = bytes_to_dn_per_s(image, wavelength).mean()
    assert _mean_dn_per_s(image, wavelength) == pytest.approx(direct, rel=1e-12)
