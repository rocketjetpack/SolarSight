from datetime import UTC, datetime

import numpy as np
import pytest

from solarsight.models.annotations import (
    AnnotationPolygon,
    ImageCoordinateSystem,
    ImageGeometry,
    SolarAnnotation,
    SolarObservation,
    SourceMetadata,
)
from solarsight.preprocessing.geometry import DiskGeometry, canonical_center, canonical_radius
from solarsight.preprocessing.labels import (
    clean_vertices,
    contrast_ratio,
    normalize_polygons,
    polygon_max_radius,
    rasterize,
)

GEOMETRY = DiskGeometry(cx=2060.0, cy=2040.0, radius=1600.0, crota2=0.0, width=4096, height=4096)


def annotation(polygons, origin="upper_left", width=4096) -> SolarAnnotation:
    return SolarAnnotation(
        source=SourceMetadata(archive="ch_custom.zip", original_file="ch_custom/x_193.txt"),
        observation=SolarObservation(
            timestamp=datetime(2012, 1, 1, tzinfo=UTC), wavelength_angstrom=193
        ),
        image_geometry=ImageGeometry(width=width, height=4096, solar_radius_pixels=1600.0),
        coordinate_system=ImageCoordinateSystem(origin=origin),
        feature_type="coronal_hole",
        polygons=[
            AnnotationPolygon(source_id=i, vertices=vertices) for i, vertices in enumerate(polygons)
        ],
    )


def test_normalize_uses_the_annotated_frame_geometry():
    # A triangle with vertices at disk centre, the north limb and the west limb.
    triangle = [(2060.0, 2040.0), (2060.0, 440.0), (3660.0, 2040.0)]
    (polygon,) = normalize_polygons(annotation([triangle]), GEOMETRY)
    np.testing.assert_allclose(polygon, [(0, 0), (0, -1), (1, 0)], atol=1e-9)
    assert polygon_max_radius(polygon) == pytest.approx(1.0)


def test_normalize_rejects_mismatched_frames_and_origins():
    with pytest.raises(ValueError, match="does not match"):
        normalize_polygons(annotation([[(0, 0), (1, 0), (1, 1)]], width=2048), GEOMETRY)
    with pytest.raises(ValueError, match="origin"):
        normalize_polygons(annotation([[(0, 0), (1, 0), (1, 1)]], origin="lower_left"), GEOMETRY)


def test_clean_vertices_drops_repeats_and_closing_vertex():
    v = clean_vertices([(0, 0), (0, 0), (1, 0), (1, 1), (0, 0)])
    np.testing.assert_array_equal(v, [(0, 0), (1, 0), (1, 1)])


@pytest.mark.parametrize("size", [128, 512])
def test_rasterize_area_matches_analytic_area(size):
    half = 0.5  # square of side 1 R_sun centred on the disk
    square = [(-half, -half), (half, -half), (half, half), (-half, half)]
    mask = rasterize([square], size)
    expected = canonical_radius(size) ** 2
    assert abs(mask.sum() / expected - 1) < 4 * size / expected + 0.01
    c0 = int(canonical_center(size))
    assert mask[c0, c0] == 1 and mask[0, 0] == 0


def test_rasterize_empty_and_mask_dtype():
    mask = rasterize([], 64)
    assert mask.dtype == np.uint8 and mask.sum() == 0


def test_contrast_ratio_detects_dark_and_bright_regions():
    size = 128
    image = np.full((size, size), 100, dtype=np.uint8)
    square = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]
    inside = rasterize([square], size) > 0
    dark = image.copy()
    dark[inside] = 40
    bright = image.copy()
    bright[inside] = 220
    assert contrast_ratio(dark, [square]) == pytest.approx(0.4)
    assert contrast_ratio(bright, [square]) == pytest.approx(2.2)
    tiny = [(0, 0), (0.001, 0), (0.001, 0.001)]
    assert contrast_ratio(image, [tiny]) is None


def test_global_offset_moves_vertices_in_frame_pixels():
    triangle = [(2060.0, 2040.0), (2060.0, 440.0), (3660.0, 2040.0)]
    (plain,) = normalize_polygons(annotation([triangle]), GEOMETRY)
    (shifted,) = normalize_polygons(annotation([triangle]), GEOMETRY, offset_px=(160.0, -80.0))
    # 160 px at R = 1600 px is 0.1 R east; -80 px is 0.05 R north (y down).
    np.testing.assert_allclose(np.asarray(shifted) - np.asarray(plain),
                               [[0.1, -0.05]] * 3, atol=1e-9)


def test_self_intersection_detection():
    from solarsight.preprocessing.labels import is_self_intersecting

    assert not is_self_intersecting([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert is_self_intersecting([(0, 0), (1, 1), (1, 0), (0, 1)])  # bow-tie


def test_polygon_qc_reports_each_polygon():
    from solarsight.preprocessing.labels import polygon_qc

    size = 128
    image = np.full((size, size), 100, dtype=np.uint8)
    dark = [(-0.3, -0.3), (-0.1, -0.3), (-0.1, -0.1), (-0.3, -0.1)]
    bright = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)]
    image[rasterize([dark], size) > 0] = 40
    image[rasterize([bright], size) > 0] = 200
    rows = polygon_qc(image, [dark, bright])
    assert rows[0]["contrast_ratio"] == pytest.approx(0.4)
    assert rows[1]["contrast_ratio"] == pytest.approx(2.0)
    assert all(not r["self_intersecting"] and r["on_disk_pixels"] > 30 for r in rows)


@pytest.mark.parametrize("shift", [(0, 0), (3, -2), (-4, 5)])
def test_contrast_surface_finds_a_known_label_shift(shift):
    from solarsight.preprocessing.labels import contrast_surface, estimate_offset, surface_peak

    size = 128
    rng = np.random.default_rng(0)
    polygon = [(-0.25, -0.2), (0.15, -0.3), (0.2, 0.1), (-0.1, 0.2)]
    feature = rasterize([polygon], size) > 0
    # The feature in the image sits `shift` pixels from where the label says.
    moved = np.roll(np.roll(feature, shift[1], axis=0), shift[0], axis=1)
    image = np.where(moved, 40, 100).astype(np.float64) + rng.normal(0, 3, (size, size))
    image = np.clip(image, 0, 255).astype(np.uint8)

    surface = contrast_surface(image, [polygon], max_shift=8, sign=-1.0)
    assert surface.shape == (17, 17) and surface[8, 8] == 0
    dx, dy = surface_peak(surface)
    assert (round(dx), round(dy)) == shift
    estimate = estimate_offset(np.stack([surface, surface]), n_bootstrap=10)
    assert round(estimate["dx"]) == shift[0] and round(estimate["dy"]) == shift[1]


def test_rasterize_fills_overlapping_polygons():
    a = [(-0.3, -0.3), (0.2, -0.3), (0.2, 0.2), (-0.3, 0.2)]
    b = [(x + 0.2, y) for x, y in a]
    union = rasterize([a, b], 64).astype(bool)
    separate = rasterize([a], 64).astype(bool) | rasterize([b], 64).astype(bool)
    assert np.array_equal(union, separate)


def test_central_meridian_distance():
    from solarsight.preprocessing.geometry import central_meridian_distance

    size = 256
    c0 = int(canonical_center(size))
    flat = central_meridian_distance(size, 0.0)
    assert flat[c0, c0] < 1.0 and np.isnan(flat[0, 0])
    r = int(canonical_radius(size))
    # half a pixel off the meridian (c0 = 127.5); longitude grows toward the poles
    assert np.nanmax(flat[c0 - r // 2:c0 + r // 2, c0]) < 1.0
    assert 80 < flat[c0, c0 + int(canonical_radius(size)) - 1] <= 90  # west limb
    disk = np.isfinite(flat)
    assert (flat[disk] > 70).mean() == pytest.approx(1 - np.sin(np.radians(70)), abs=0.01)
    tilted = central_meridian_distance(size, 7.0)  # north pole tilted toward us
    top = c0 - int(canonical_radius(size)) + 1
    assert tilted[top, c0] > 90 and flat[top, c0] < 90  # over the pole: the far side


@pytest.mark.parametrize("polygon", [
    [(-0.2, -0.15), (0.25, -0.1), (0.1, 0.2)],  # mid-disk
    [(0.45, 0.45), (1.27, 0.6), (0.6, 1.27)],  # from the disk to the image edge: clipped window
])
def test_contrast_surface_matches_brute_force_shifts(polygon):
    from solarsight.preprocessing.geometry import radius_grid
    from solarsight.preprocessing.labels import contrast_surface, rasterize

    size, s = 64, 3
    image = np.random.default_rng(1).integers(1, 255, (size, size)).astype(np.uint8)
    got = contrast_surface(image, [polygon], s, -1.0)

    disk = (radius_grid(size) < 0.95).astype(np.float64)
    img = image.astype(np.float64) * disk
    rows, cols = np.nonzero(rasterize([polygon], size))
    expected = np.full((2 * s + 1, 2 * s + 1), np.nan)
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            r, c = rows + dy, cols + dx
            inside = (r >= 0) & (r < size) & (c >= 0) & (c < size)  # zero beyond the edge
            num, den = img[r[inside], c[inside]].sum(), disk[r[inside], c[inside]].sum()
            if den > 10:
                expected[dy + s, dx + s] = -num / den / (img.sum() / disk.sum())
    expected -= expected[s, s]
    assert np.isfinite(expected).sum() > 10  # finite shifts exist, so values are compared
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    np.testing.assert_allclose(got[np.isfinite(got)], expected[np.isfinite(expected)], atol=1e-12)
