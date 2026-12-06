"""Darkness scan (data.label_alignment), the AIA alignment contract, and resampling GONG
frames onto the canonical grid (data.gong.gong_to_canonical), on synthetic images."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from test_magfilo import coco, synthetic_disk

from solarsight.data.gong import LimbFit, fit_limb, gong_to_canonical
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
    np.testing.assert_allclose(m, rotation_matrix(0.3, 1.01), atol=1e-12)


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


def test_gong_to_canonical_resamples_onto_the_canonical_disk():
    c0, r0 = canonical_center(SIZE), canonical_radius(SIZE)
    rng = np.random.default_rng(3)
    src = gaussian_filter(rng.normal(size=(SIZE, SIZE)), 2.5).astype(np.float32)
    identity = LimbFit(cx=c0, cy=c0, radius=r0, rms=0, n_points=1, n_rays=1)
    np.testing.assert_allclose(gong_to_canonical(src, identity, SIZE), src, atol=1e-5)

    gray = synthetic_disk()  # 2048 px GONG-like frame, disk of 903 px off centre
    fit = fit_limb(gray)
    r = radius_grid(SIZE)
    out = gong_to_canonical(gray, fit, SIZE)
    assert out[r < 0.9].mean() == pytest.approx(0.55, abs=0.02)
    assert out[(r > 1.05) & (r < 1.2)].mean() == pytest.approx(0.05, abs=0.02)

    shift = np.array([[1.0, 0.0, 0.25], [0.0, 1.0, 0.0]])  # +0.25 R in x, disk-normalised
    moved = gong_to_canonical(gray, fit, SIZE, shift) > 0.3
    still = out > 0.3
    centre_x = lambda m: np.nonzero(m)[1].mean()  # noqa: E731
    assert centre_x(moved) - centre_x(still) == pytest.approx(0.25 * r0, abs=1.0)
