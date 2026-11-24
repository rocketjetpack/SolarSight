import numpy as np
import pandas as pd
import pytest

from solarsight.data import aia_synoptic as syn

HTML = """
<a href="AIA20150310_1200_0171.fits">AIA20150310_1200_0171.fits</a>
<a href="AIA20150310_1200_0193.fits">AIA20150310_1200_0193.fits</a>
<a href="AIA20150310_1202_0171.fits">AIA20150310_1202_0171.fits</a>
<a href="AIA20150310_1204_0171.fits">AIA20150310_1204_0171.fits</a>
<a href="AIA20150310_1204_0171.fits">AIA20150310_1204_0171.fits</a>
"""


def test_parse_listing():
    files = syn.parse_listing(HTML)
    assert len(files) == 4  # duplicate link dropped
    assert files["time"].dt.tz is not None
    assert files.iloc[2]["time"] == pd.Timestamp("2015-03-10 12:02", tz="UTC")
    assert set(files["wavelength"]) == {171, 193}
    assert syn.parse_listing("").empty


def test_nearest_per_wavelength_within_tolerance():
    files = syn.parse_listing(HTML)
    targets = pd.to_datetime(["2015-03-10 12:01:10", "2015-03-10 12:30:00"], utc=True)
    got = syn.nearest(files, targets, pd.Timedelta(minutes=2))
    by = {(r.wavelength, r.name) for r in got.itertuples()}
    assert (171, "AIA20150310_1202_0171.fits") in by  # nearest to 12:01:10
    assert (193, "AIA20150310_1200_0193.fits") in by
    assert len(got) == 2  # 12:30 has nothing within 2 min


def test_nearest_no_duplicates():
    files = syn.parse_listing(HTML)
    targets = pd.to_datetime(["2015-03-10 12:00:10", "2015-03-10 12:00:20"], utc=True)
    got = syn.nearest(files[files["wavelength"] == 171], targets, pd.Timedelta(minutes=1))
    assert list(got["name"]) == ["AIA20150310_1200_0171.fits"]


def test_read_divides_by_exposure_and_flips(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    data = np.arange(16, dtype=np.float32).reshape(4, 4) * 2
    hdu = fits.CompImageHDU(data)
    for k, v in {"EXPTIME": 2.0, "QUALITY": 0, "CRPIX1": 2.5, "CRPIX2": 2.5, "RSUN_OBS": 960.0,
                 "CDELT1": 2.4, "T_OBS": "2015-03-10T12:00:11.34Z"}.items():
        hdu.header[k] = v
    path = tmp_path / "f.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    frame = syn.read(path)
    assert frame.data[0, 0] == pytest.approx(data[-1, 0] / 2, rel=1e-3)  # bottom row -> top
    assert np.array_equal(syn.read(path.read_bytes()).data, frame.data)  # from bytes too
    assert (frame.cx, frame.cy, frame.radius) == (1.5, 1.5, 400.0)
    hdu.header["QUALITY"] = 1 << 16  # an excluded bit
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    assert syn.read(path) is None


def test_read_rejects_non_finite_data(tmp_path):
    # clean QUALITY but NaN data (seen 2025-12-24): rejected, so the gap fill covers it
    fits = pytest.importorskip("astropy.io.fits")
    data = np.full((4, 4), 10.0, np.float32)
    data[1, 2] = np.nan
    hdu = fits.ImageHDU(data)
    for k, v in {"EXPTIME": 2.0, "QUALITY": 0, "CRPIX1": 2.5, "CRPIX2": 2.5, "RSUN_OBS": 960.0,
                 "CDELT1": 2.4, "T_OBS": "2025-12-24T10:00:00Z"}.items():
        hdu.header[k] = v
    path = tmp_path / "f.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    assert syn.read(path) is None
    data[1, 2] = 10.0
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, hdu.header)]).writeto(path,
                                                                             overwrite=True)
    assert syn.read(path) is not None


def test_utc_with_and_without_z():
    a = syn.utc("2024-05-01T00:00:11.35Z")
    b = syn.utc("2024-05-01T00:00:11.35")
    assert a == b and str(a.tz) == "UTC"
