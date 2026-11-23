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
