import pandas as pd

from solarsight.data import helioviewer_archive as hva
from solarsight.data.archive import nearest

HTML = """
<a href="2024_05_10__00_00_09_342__SDO_AIA_AIA_171.jp2">x</a>
<a href="2024_05_10__00_00_45_349__SDO_AIA_AIA_171.jp2">x</a>
<a href="2024_05_10__00_01_21_349__SDO_AIA_AIA_171.jp2">x</a>
<a href="2024_05_10__00_01_21_349__SDO_AIA_AIA_171.jp2">x</a>
<a href="../">parent</a>
"""


def test_parse_listing_times_and_wavelength():
    files = hva.parse_listing(HTML)
    assert len(files) == 3
    assert files.iloc[1]["time"] == pd.Timestamp("2024-05-10 00:00:45.349", tz="UTC")
    assert set(files["wavelength"]) == {171}
    assert hva.parse_listing("").empty


def test_parse_listing_two_digit_fraction():
    # Older Helioviewer files (e.g. 2019) name the fraction in hundredths, not thousandths.
    html = '<a href="2019_03_06__23_59_10_98__SDO_AIA_AIA_171.jp2">x</a>'
    files = hva.parse_listing(html)
    assert len(files) == 1
    assert files.iloc[0]["time"] == pd.Timestamp("2019-03-06 23:59:10.98", tz="UTC")


def test_nearest_and_item_paths(tmp_path):
    files = hva.parse_listing(HTML)
    got = nearest(files, pd.to_datetime(["2024-05-10 00:00:40"], utc=True),
                  pd.Timedelta(minutes=1))
    assert list(got["name"]) == ["2024_05_10__00_00_45_349__SDO_AIA_AIA_171.jp2"]
    row = got.iloc[0]
    it = hva.item(row["name"], row["time"], 171, tmp_path)
    assert it.url == ("https://helioviewer.org/jp2/AIA/2024/05/10/171/"
                      "2024_05_10__00_00_45_349__SDO_AIA_AIA_171.jp2")
    assert it.path == tmp_path / "aia" / "171" / "2024" / "05" / row["name"]


def test_item_rejects_non_jp2(tmp_path):
    it = hva.item("x.jp2", pd.Timestamp("2024-05-10", tz="UTC"), 171, tmp_path)
    bad = tmp_path / "bad"
    bad.write_bytes(b"<html>not found</html>" + bytes(200_000))
    try:
        it.validate(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("an HTML page was accepted as a JP2")
    good = tmp_path / "good"
    good.write_bytes(hva.JP2_SIGNATURE + bytes(200_000))
    it.validate(good)


def test_nearest_index_matches_brute_force_including_ties():
    import numpy as np

    from solarsight.data.archive import _nearest_index

    rng = np.random.default_rng(0)
    base = np.datetime64("2024-05-01T00:00:00", "ns")
    for _ in range(500):
        times = np.sort(base + rng.integers(0, 30, rng.integers(1, 20)) * np.timedelta64(10, "s"))
        wanted = base + rng.integers(-5, 65, rng.integers(1, 20)) * np.timedelta64(5, "s")
        brute = np.abs(times[None, :] - wanted[:, None]).argmin(axis=1)  # first minimum
        np.testing.assert_array_equal(_nearest_index(times, wanted), brute)
