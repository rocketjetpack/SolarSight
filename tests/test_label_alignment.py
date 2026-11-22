"""Darkness scan (data.label_alignment), the AIA alignment contract, and the diagnostic
whole-disk registration (data.gong_registration), on synthetic images."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from test_magfilo import coco, synthetic_disk

from solarsight.data.gong import LimbFit, fit_limb
from solarsight.data.gong_registration import (
    RegistrationParams,
    fit_band,
    gong_to_canonical,
    similarity_matrix,
)
from solarsight.data.label_alignment import (
    flatten,
    rotation_matrix,
    scale_matrix,
    scan,
    summed_minimum,
    transformed,
)
from solarsight.data.magfilo import convert_file, group_by_file, source_polygons
from solarsight.models.filaments import AiaAlignment
from solarsight.preprocessing.geometry import canonical_center, canonical_radius, radius_grid
from solarsight.preprocessing.labels import rasterize

SIZE = 256


def filaments(seed):
    """A few thin elongated polygons at random positions within 0.8 R (disk units)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(6):
        r, a, t = rng.uniform(0.2, 0.8), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)
        c = r * np.array([np.cos(a), np.sin(a)])
        u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        out.append(np.array([c - 0.08 * u - 0.012 * v, c + 0.08 * u - 0.012 * v,
                             c + 0.08 * u + 0.012 * v, c - 0.08 * u + 0.012 * v]))
    return out


def image_with(polys, matrix, seed):
    """Disk with limb darkening, noise, and the polygons darkened where ``matrix`` puts them."""
    rng = np.random.default_rng(seed)
    r = radius_grid(SIZE)
    img = np.where(r < 1, 1.0 - 0.3 * r**2, 0.0).astype(np.float32)
    img += rng.normal(0, 0.03, img.shape).astype(np.float32)
    img[rasterize(transformed(polys, matrix), SIZE).astype(bool)] *= 0.6
    return img


@pytest.mark.parametrize("true_scale", [1.0, 1.012])
def test_scale_scan_recovers_known_scale(true_scale):
    grid = np.round(np.arange(0.98, 1.0401, 0.0025), 4)
    curves = []
    for seed in range(12):
        polys = filaments(seed)
        flat = flatten(image_with(polys, scale_matrix(true_scale), seed))
        curves.append(scan(flat, polys, [scale_matrix(s) for s in grid]))
    result = summed_minimum(grid, np.array(curves), n_boot=200)
    assert result["optimum"] == pytest.approx(true_scale, abs=0.002)
    assert result["ci95"][0] <= true_scale + 0.002 and result["ci95"][1] >= true_scale - 0.002
    assert not result["at_edge"]


def test_rotation_scan_recovers_known_rotation():
    grid = np.arange(-1.5, 1.51, 0.25)
    curves = [scan(flatten(image_with(filaments(s), rotation_matrix(0.5), s)), filaments(s),
                   [rotation_matrix(a) for a in grid]) for s in range(12)]
    assert summed_minimum(grid, np.array(curves), n_boot=50)["optimum"] == pytest.approx(
        0.5, abs=0.2)


def test_optimum_at_grid_edge_is_reported():
    grid = np.array([0.99, 1.0, 1.01])
    assert summed_minimum(grid, np.array([[3.0, 2.0, 1.0]]), n_boot=10)["at_edge"]


def alignment():
    return AiaAlignment(scale=1.01, rotation_deg=0.3, method="test", measured_on=["AIA 193"],
                        report="x.json")


def test_alignment_apply_invert_round_trip():
    pts = [(0.3, -0.4), (0.7, 0.1)]
    np.testing.assert_allclose(alignment().invert(alignment().apply(pts)), pts, atol=1e-12)
    m = np.array(alignment().matrix())
    np.testing.assert_allclose(m, similarity_matrix(0.3, 1.01), atol=1e-12)


def test_convert_file_applies_and_records_alignment():
    entry = group_by_file(coco())["20140101120000Lh.jpeg"]
    fit = fit_limb(synthetic_disk())
    meta = {"dataset_version": "1.0", "doi": "doi:x", "license_name": "x"}
    plain = convert_file(entry, fit, None, **meta)
    aligned = convert_file(entry, fit, None, alignment=alignment(), **meta)
    assert plain.aia_alignment is None and aligned.aia_alignment == alignment()
    assert aligned.flags == plain.flags  # flags are computed on the GONG frame
    p0, p1 = plain.instances[0].filaments[0], aligned.instances[0].filaments[0]
    np.testing.assert_allclose(p1.polygon, alignment().apply(p0.polygon), atol=1e-12)
    np.testing.assert_allclose(p1.spine, alignment().apply(p0.spine), atol=1e-12)
    for a, b in zip(source_polygons(aligned), source_polygons(plain), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)
    assert type(aligned).model_validate_json(aligned.model_dump_json()) == aligned


def test_diagnostic_registration_recovers_known_transform():
    c0, r0 = canonical_center(SIZE), canonical_radius(SIZE)
    rng = np.random.default_rng(3)
    src = gaussian_filter(rng.normal(size=(SIZE, SIZE)), 2.5).astype(np.float32)
    src[radius_grid(SIZE) >= 1] = 0
    known = similarity_matrix(1.2, 1.02, 0.004, -0.003)
    identity = LimbFit(cx=c0, cy=c0, radius=r0, rms=0, n_points=1, n_rays=1)
    dst = gong_to_canonical(src, identity, SIZE, known)
    params = RegistrationParams(size=SIZE, bands=((1.0, 6.0),))
    fit = fit_band(gong_to_canonical(src, identity, SIZE), dst, (1.0, 6.0), params)
    assert fit.rotation_deg == pytest.approx(1.2, abs=0.1)
    assert fit.scale == pytest.approx(1.02, abs=0.002)
    assert (fit.shift_x, fit.shift_y) == pytest.approx((0.004, -0.003), abs=0.002)
