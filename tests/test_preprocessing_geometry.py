import warnings

import numpy as np
import pytest
from astropy.wcs import WCS
from jp2_factory import make_fits, make_jp2

from solarsight.preprocessing.decode import decode_jp2, read_embedded_fits_keywords
from solarsight.preprocessing.geometry import (
    DiskGeometry,
    canonical_center,
    canonical_radius,
    mu_grid,
    radius_grid,
    registration_affine,
    transform_points,
    warp_to_canonical,
)

N = 4096
CRPIX1, CRPIX2, CDELT, RSUN = 2061.87, 2038.8, 0.599733, 1625.0


@pytest.mark.parametrize("crota2", [-5.0, 0.0, 0.136, 5.0])
def test_affine_matches_helioprojective_wcs(crota2):
    """The registration reproduces astropy's interpretation of CRPIX/CDELT/CROTA2."""
    w = WCS(naxis=2)
    w.wcs.crpix = [CRPIX1, CRPIX2]
    w.wcs.cdelt = [CDELT / 3600, CDELT / 3600]
    w.wcs.crota = [0, crota2]
    w.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crval = [0, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w.wcs.set()

    pts = np.array([[1500.0, 1800.0], [2600.0, 1500.0], [2048.0, 2600.0]])  # (col, row top-down)
    lon, lat = w.wcs_pix2world(pts[:, 0] + 1, N - pts[:, 1], 1)
    lon = np.where(lon > 180, lon - 360, lon) * 3600
    lat = lat * 3600
    s = canonical_radius(1024) / RSUN / CDELT
    c0 = canonical_center(1024)
    expected = np.c_[c0 + lon * s, c0 - lat * s]  # north up

    geometry = DiskGeometry(CRPIX1 - 1, N - CRPIX2, RSUN, crota2, N, N)
    got = transform_points(registration_affine(geometry, 1024), pts)
    # Residual is the TAN projection vs the linear model: far below a pixel.
    assert np.abs(got - expected).max() < 0.01


def test_from_header_converts_fits_convention():
    from solarsight.models.helioviewer import HelioviewerJP2Header

    header = HelioviewerJP2Header.model_validate(
        make_fits(NAXIS1="64", NAXIS2="64", CRPIX1="30.5", CRPIX2="20.5", R_SUN="25")
    )
    g = DiskGeometry.from_header(header)
    assert (g.cx, g.cy) == (29.5, 43.5)  # 0-based column; row counted from the top


def test_centre_and_north_pole_land_on_canonical_grid():
    g = DiskGeometry(cx=2050.0, cy=2040.0, radius=1600.0, crota2=0.0, width=N, height=N)
    a = registration_affine(g, 512)
    c0, r = canonical_center(512), canonical_radius(512)
    got = transform_points(a, [[2050.0, 2040.0], [2050.0, 2040.0 - 1600.0]])
    np.testing.assert_allclose(got, [[c0, c0], [c0, c0 - r]], atol=1e-9)


def test_reduced_affine_matches_full_resolution():
    """Reduced pixel n is full-resolution pixel 4n at reduce=2."""
    g = DiskGeometry(cx=2061.0, cy=2057.0, radius=1610.0, crota2=0.1, width=N, height=N)
    full = transform_points(registration_affine(g, 1024, reduce=0), [[400.0, 1200.0]])
    reduced = transform_points(registration_affine(g, 1024, reduce=2), [[100.0, 300.0]])
    np.testing.assert_allclose(full, reduced, atol=1e-9)


def test_warp_centres_and_rescales_an_offset_disk():
    size_in, size_out = 256, 128
    cx, cy, radius = 140.0, 110.0, 90.0
    yy, xx = np.mgrid[0:size_in, 0:size_in]
    disk = (np.hypot(xx - cx, yy - cy) <= radius).astype(np.uint8) * 200
    g = DiskGeometry(cx=cx, cy=cy, radius=radius, crota2=0.0, width=size_in, height=size_in)
    out = warp_to_canonical(disk, registration_affine(g, size_out), size_out)

    mask = out > 100
    ys, xs = np.nonzero(mask)
    c0 = canonical_center(size_out)
    assert abs(xs.mean() - c0) < 0.3 and abs(ys.mean() - c0) < 0.3
    expected_area = np.pi * canonical_radius(size_out) ** 2
    assert abs(mask.sum() / expected_area - 1) < 0.02


def test_radius_and_mu_grids():
    r, mu = radius_grid(64), mu_grid(64)
    c = canonical_center(64)
    assert r[int(c), int(c)] < 0.05
    assert mu.max() <= 1.0 and mu[0, 0] == 0.0
    assert not r.flags.writeable


def test_decode_keeps_orientation_and_reduces(tmp_path):
    array = np.zeros((64, 64), dtype=np.uint8)
    array[4:12, 40:56] = 250  # top-right block
    path = tmp_path / "frame.jp2"
    path.write_bytes(make_jp2(make_fits(), array=array))

    full = decode_jp2(path)
    assert full.shape == (64, 64) and full[8, 48] > 200 and full[56, 8] < 20
    half = decode_jp2(path, reduce=1)
    assert half.shape == (32, 32) and half[4, 24] > 150
    assert read_embedded_fits_keywords(path)["WAVELNTH"] == "171"


def test_heliographic_projection_known_points_and_round_trip():
    import numpy as np
    import pytest

    from solarsight.preprocessing.geometry import (
        central_meridian_distance,
        disk_coordinates,
        to_disk,
        to_heliographic,
    )

    lat, lon = to_heliographic([0.0, 1.0, 0.0, 0.5], [0.0, 0.0, 1.0, 0.0], 0.0)
    assert np.degrees(lat).tolist() == pytest.approx([0, 0, 90, 0])
    assert np.degrees(lon).tolist() == pytest.approx([0, 90, 0, 30])
    lat, _ = to_heliographic(0.0, 0.0, 7.0)  # disk centre sits at latitude B0
    assert np.degrees(lat) == pytest.approx(7.0)
    assert np.isnan(to_heliographic(1.1, 0.0, 0.0)[0])  # beyond the limb
    x, y = np.random.default_rng(0).uniform(-0.6, 0.6, (2, 50))
    X, Y, Z = to_disk(*to_heliographic(x, y, -4.0), -4.0)
    np.testing.assert_allclose(X, x, atol=1e-12)
    np.testing.assert_allclose(Y, y, atol=1e-12)
    assert (Z > 0).all()
    gx, gy = disk_coordinates(64)
    cmd = central_meridian_distance(64, 3.0)
    np.testing.assert_array_equal(np.isnan(cmd), gx**2 + gy**2 > 1)
