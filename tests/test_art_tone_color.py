"""solarsight.art.tone and solarsight.art.color on synthetic arrays."""

import numpy as np
import pytest

from solarsight.art import color, tone


@pytest.fixture
def heavy_tailed():
    rng = np.random.default_rng(0)
    return rng.lognormal(mean=3.0, sigma=1.2, size=(64, 64)).astype(np.float32)


@pytest.mark.parametrize("curve,kwargs", [
    (tone.percentile_clip, {}),
    (tone.log_stretch, {"a": 500}),
    (tone.asinh_stretch, {"softening": 0.02}),
])
def test_global_curves_are_monotonic_into_unit_interval(heavy_tailed, curve, kwargs):
    out = curve(heavy_tailed, **kwargs)
    assert out.image.dtype == np.float32
    assert out.image.min() >= 0.0 and out.image.max() <= 1.0
    order = np.argsort(heavy_tailed.ravel())
    assert np.all(np.diff(out.image.ravel()[order]) >= -1e-6)  # monotonic in the data
    assert out.params[0]["step"] == curve.__name__


def test_fixed_limits_and_mask(heavy_tailed):
    out = tone.percentile_clip(heavy_tailed, limits=(10.0, 20.0))
    assert out.params[0]["low_value"] == 10.0 and "low_percentile" not in out.params[0]
    mask = np.zeros_like(heavy_tailed, dtype=bool)
    mask[:8] = True
    masked = tone.percentile_clip(heavy_tailed, 0, 100, mask=mask)
    assert masked.params[0]["high_value"] == pytest.approx(float(heavy_tailed[:8].max()))


def test_chain_records_every_step(heavy_tailed):
    out = tone.chain(heavy_tailed, (tone.asinh_stretch, {"softening": 0.05}),
                     (tone.gamma, {"g": 1.5}), (tone.invert, {}))
    assert [p["step"] for p in out.params] == ["asinh_stretch", "gamma", "invert"]
    with pytest.raises(ValueError):
        tone.gamma(out.image, 0)


def test_mgn_range_params_and_local_contrast():
    yy, xx = np.mgrid[0:128, 0:128]
    # A faint ripple on a strong gradient: global stretches lose it, MGN keeps it.
    data = (100 + 2000 * xx / 127 + 20 * np.sin(yy / 3.0)).astype(np.float32)
    out = tone.mgn(data, sigmas=(2.0, 8.0))
    assert out.image.min() >= 0 and out.image.max() <= 1
    assert out.params[0]["step"] == "mgn" and out.params[0]["sigmas"] == [2.0, 8.0]
    ripple_row_std = out.image[:, 64].std()
    plain_row_std = tone.percentile_clip(data, 0, 100).image[:, 64].std()
    assert ripple_row_std > 3 * plain_row_std
    with pytest.raises(ValueError):
        tone.mgn(data, sigmas=(1.0, 2.0), weights=(1.0,))


def test_clahe_and_unsharp_stay_in_range(heavy_tailed):
    x = tone.percentile_clip(heavy_tailed).image
    for out in (tone.clahe(x), tone.unsharp(x, radius=1.5, amount=2.0)):
        assert out.image.min() >= 0 and out.image.max() <= 1


def test_oklab_round_trip_and_known_values():
    rgb = np.random.default_rng(1).random((50, 3))
    np.testing.assert_allclose(color.oklab_to_srgb(color.srgb_to_oklab(rgb)), rgb, atol=1e-6)
    white = color.srgb_to_oklab(np.array([1.0, 1.0, 1.0]))
    np.testing.assert_allclose(white, [1.0, 0.0, 0.0], atol=1e-4)
    assert color.rgb_to_hex(color.hex_to_rgb("#1b1035")) == "#1b1035"
    assert color.rgb_to_hex(color.hex_to_rgb("#fff")) == "#ffffff"


def test_gamut_map_keeps_lightness_and_hue():
    vivid = color.oklch_to_oklab(np.array([0.7, 0.4, 150.0]))  # far outside sRGB
    assert not color.in_gamut(vivid)
    mapped = color.gamut_map(vivid)
    assert color.in_gamut(mapped)
    lch = color.oklab_to_oklch(mapped)
    assert lch[0] == pytest.approx(0.7, abs=1e-6) and lch[2] == pytest.approx(150.0, abs=1e-3)


def test_ramp_lightness_report():
    good = color.ramp(["#0b0716", (0.55, 0.15, 40.0), "#fff4e0"], 256)
    report = color.lightness_report(good)
    assert good.shape == (256, 3) and report["monotonic"]
    assert report["uniformity"] < 0.5
    bad = color.ramp(["#000000", "#ffffff", "#000000"], 256)
    bad_report = color.lightness_report(bad)
    assert not bad_report["monotonic"] and bad_report["max_reversal"] > 0
    with pytest.raises(ValueError):
        color.ramp(["#000000"])
    with pytest.raises(ValueError):
        color.ramp(["#000", "#fff"], positions=[0.0, 0.5])


def test_apply_ramp_duotone_and_composites():
    x = np.linspace(0, 1, 100).reshape(10, 10)
    duo = color.duotone(x, "#000000", "#ffffff")
    assert duo.shape == (10, 10, 3) and duo.dtype == np.float32
    np.testing.assert_allclose(duo[0, 0], 0, atol=1e-6)
    np.testing.assert_allclose(duo[-1, -1], 1, atol=1e-6)
    tri = color.tritone(x, "#000000", "#ff0000", "#ffffff", mid_position=0.3)
    assert tri.shape == (10, 10, 3)
    channels = {171: np.zeros((4, 4)), 211: np.ones((4, 4)), 193: np.full((4, 4), 0.5)}
    rgb = color.chromatic_composite(channels)
    np.testing.assert_allclose(rgb[0, 0], [1.0, 0.5, 0.0])  # 211 red, 193 green, 171 blue
    layered = color.screen(color.tint(np.ones((2, 2)), "#ff0000"),
                           color.tint(np.ones((2, 2)), "#0000ff"))
    np.testing.assert_allclose(layered[0, 0], [1.0, 0.0, 1.0], atol=1e-3)


def test_aia_ramp_and_weighted_palette():
    aia = color.aia_ramp(171, 64)
    assert aia.shape == (64, 3) and aia.min() >= 0 and aia.max() <= 1
    rng = np.random.default_rng(3)
    picks = color.weighted_choice(["#ff0000", "#00ff00"], [0.9, 0.1], 2000, rng)
    assert 0.85 < np.mean(picks[:, 0] > 0.5) < 0.95
    jittered = color.jitter_hue(picks[:10], 10.0, rng)
    np.testing.assert_allclose(color.lightness(jittered), color.lightness(picks[:10]), atol=0.02)


def _interp_ramp(x01, colors):
    """apply_ramp as it was (np.interp per channel), the reference for the index arithmetic."""
    colors = np.asarray(colors, dtype=np.float64)
    x = np.clip(np.nan_to_num(np.asarray(x01, dtype=np.float64), nan=0.0), 0, 1)
    idx = np.linspace(0, 1, len(colors))
    return np.stack([np.interp(x, idx, colors[:, i]) for i in range(3)], axis=-1)


@pytest.mark.parametrize("n", [2, 3, 17, 256, 4096])
def test_apply_ramp_matches_interpolation(n):
    rng = np.random.default_rng(n)
    x = rng.uniform(-0.3, 1.3, (60, 70)).astype(np.float32)
    x[::7, ::5] = np.nan
    x[0, :n] = np.linspace(0, 1, n)[:70]  # exactly on the entries
    colors = rng.uniform(0, 1, (n, 3))
    out = color.apply_ramp(x, colors)
    assert out.shape == (60, 70, 3) and out.dtype == np.float32
    np.testing.assert_allclose(out, _interp_ramp(x, colors), rtol=0, atol=1e-6)
    np.testing.assert_allclose(out[0, 0], colors[0], atol=1e-6)  # x = 0 -> first entry
    np.testing.assert_allclose(color.apply_ramp(x.astype(np.float64), colors.tolist()), out)


def test_apply_ramp_scalars_and_single_entry():
    np.testing.assert_allclose(color.apply_ramp(0.25, [[0, 0, 0], [1, 1, 1]]), [0.25] * 3)
    np.testing.assert_allclose(color.apply_ramp(1.0, [[0, 0, 0], [0.5, 1, 1]]), [0.5, 1, 1])
    one = color.apply_ramp(np.array([0.1, 0.9]), [[0.2, 0.3, 0.4]])
    np.testing.assert_allclose(one, [[0.2, 0.3, 0.4]] * 2, atol=1e-7)
    rgba = np.array([[0, 0, 0, 1.0], [1, 1, 1, 1.0]])  # a fourth column is ignored
    assert color.apply_ramp(np.zeros(3), rgba).shape == (3, 3)


def test_mgn_local_is_mgns_local_term():
    rng = np.random.default_rng(4)
    data = rng.lognormal(3, 1, (80, 90)).astype(np.float32)
    sigmas = (1.5, 4.0)
    local = tone.mgn_local(data, sigmas, k=0.7)
    assert local.dtype == np.float32 and np.abs(local).max() < np.pi / 2
    gamma = np.clip((data - data.min()) / (data.max() - data.min()), 0, 1) ** (1 / 3.2)
    expected = np.clip(0.7 * gamma + 0.3 * local, 0, 1)
    np.testing.assert_allclose(tone.mgn(data, sigmas=sigmas).image, expected, atol=1e-6)
    with pytest.raises(ValueError):
        tone.mgn_local(data, sigmas, weights=(1.0,))
