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
