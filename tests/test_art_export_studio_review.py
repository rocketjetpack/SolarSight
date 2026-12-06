"""solarsight.art.export, studio and review."""

import json

import numpy as np
import pytest
from PIL import Image

from solarsight.art import export, review, studio, tone


def test_print_spec_pixels_and_place():
    spec = export.PrintSpec(8.5, 11, "in", dpi=100, margin=0.5)
    assert spec.pixels == (850, 1100) and spec.margin_px == 50
    assert spec.image_area_px == (750, 1000)
    assert export.PrintSpec(21.0, 29.7, "cm", dpi=300).pixels == (2480, 3508)
    canvas = export.place(np.ones((20, 40)), spec, background=(0.1, 0.1, 0.1))
    assert canvas.shape == (1100, 850, 3)
    assert canvas[0, 0, 0] == pytest.approx(0.1) and canvas[550, 425, 0] == pytest.approx(1.0)
    assert export.ppi_for(4096, 13.65) == pytest.approx(300, rel=0.01)


def test_quantize_dither_preserves_mean_and_breaks_banding():
    flat = np.full((200, 200), 100.4 / 255)
    plain = export.quantize(flat, 8, dither=False)
    dithered = export.quantize(flat, 8, dither=True, seed=1)
    assert np.unique(plain).size == 1
    assert np.unique(dithered).size > 1
    assert dithered.mean() == pytest.approx(100.4, abs=0.1)
    assert export.quantize(np.ones((2, 2)), 16).dtype == np.uint16
    with pytest.raises(ValueError):
        export.quantize(flat, 12)


def test_png_and_tiff_round_trip_metadata(tmp_path):
    img = np.random.default_rng(0).random((32, 48, 3)).astype(np.float32)
    png = export.save_png(tmp_path / "a.png", img, dpi=200,
                          text={"Title": "t", "Colophon": {"x": 1}})
    text = export.read_png_text(png)
    assert text["Title"] == "t" and json.loads(text["Colophon"]) == {"x": 1}
    with Image.open(png) as im:
        assert im.size == (48, 32) and im.mode == "RGB"
        assert im.info.get("icc_profile") and round(im.info["dpi"][0]) == 200
    tif = export.save_tiff16(tmp_path / "a.tif", img, dpi=300, metadata={"mode": "documentary"})
    assert export.read_tiff_description(tif) == {"mode": "documentary"}
    import tifffile

    with tifffile.TiffFile(tif) as t:
        page = t.pages[0]
        assert page.dtype == np.uint16 and page.shape == (32, 48, 3)
        assert 34675 in page.tags  # InterColorProfile (ICC)


def test_ledger_and_colophon():
    ledger = studio.Ledger()
    ledger.record_toned(tone.chain(np.arange(16.0).reshape(4, 4),
                                   (tone.asinh_stretch, {"softening": 0.1}),
                                   (tone.gamma, {"g": 2})))
    ledger.record("fill gap", kind="repair", note="2014-09-02 missing", method="neighbour mean")
    ledger.record("grain", kind="addition", sigma=0.01)
    assert [e.step for e in ledger.entries] == ["asinh_stretch", "gamma", "fill gap", "grain"]
    assert len(ledger.of_kind("addition")) == 1
    with pytest.raises(ValueError):
        ledger.record("x", kind="magic")
    c = studio.Colophon(title="Dark Archive", mode="documentary", ledger=ledger.to_list())
    text = c.to_text()
    assert "Mode: documentary" in text and "[repair] fill gap" in text and "NASA/SDO" in text
    with pytest.raises(ValueError):
        studio.Colophon(title="x", mode="decorative")


def test_studio_run_records_everything(tmp_path):
    sketch = tmp_path / "sketch.py"
    sketch.write_text("print('hello')\n")
    st = studio.Studio("Dark Archive!", output_root=tmp_path / "out", source_root=tmp_path / "art")
    assert st.piece == "dark-archive"
    with st.run("first try", params={"softening": 0.02}, seed=7, sketch=sketch) as run:
        run.data("2014_01_03__00_00_06_84", wavelength=193, unit="dn_per_s")
        run.ledger.record("percentile_clip", low=1, high=99)
        a = run.rng.random()
        out = run.save_png("study.png", np.full((8, 8), 0.5))
        run.note("too flat; try a lower softening")
    assert a == np.random.default_rng(7).random()
    record = json.loads((run.dir / "run.json").read_text())
    assert record["status"] == "ok" and record["params"] == {"softening": 0.02}
    assert record["seed"] == 7 and record["outputs"] == ["study.png"]
    assert record["inputs"][0]["wavelength"] == 193
    assert "git_revision" in record and "git_dirty" in record
    assert (run.dir / "sketch.py").read_text() == "print('hello')\n"
    assert "too flat" in (run.dir / "notes.md").read_text()
    colophon = json.loads(export.read_png_text(out)["Colophon"])
    assert colophon["ledger"][0]["step"] == "percentile_clip"
    assert colophon["run"]["id"] == run.id
    journal = st.journal("Tried asinh; banding in CH.", heading="day 1")
    assert "banding" in journal.read_text()
    assert [r["id"] for r in st.runs()] == [run.id]


def test_run_snapshots_the_piece_sources(tmp_path):
    piece = tmp_path / "art" / "film"
    piece.mkdir(parents=True)
    (piece / "render.py").write_text("import look\n")
    (piece / "look.py").write_text("WIDTH = 1.6\n")
    (piece / "notes.md").write_text("not code\n")
    st = studio.Studio("film", output_root=tmp_path / "out", source_root=tmp_path / "art")
    with st.run("r", sketch=piece / "render.py") as run:
        pass
    assert (run.dir / "sources" / "look.py").read_text() == "WIDTH = 1.6\n"
    assert not (run.dir / "sources" / "notes.md").exists()
    record = json.loads((run.dir / "run.json").read_text())
    assert set(record["sources"]) == {str(piece / "look.py"), str(piece / "render.py")}
    assert all(len(h) == 64 for h in record["sources"].values())


def test_failed_run_is_recorded(tmp_path):
    st = studio.Studio("x", output_root=tmp_path)
    with pytest.raises(RuntimeError):
        with st.run("boom", sketch=None) as run:
            raise RuntimeError("bad")
    record = json.loads((run.dir / "run.json").read_text())
    assert record["status"] == "failed" and "bad" in record["error"]


def test_sweep():
    assert studio.sweep(a=[1, 2], b=["x", "y"]) == [
        {"a": 1, "b": "x"}, {"a": 1, "b": "y"}, {"a": 2, "b": "x"}, {"a": 2, "b": "y"}]
    assert studio.sweep() == [{}]


def test_contact_sheet_layout_and_labels(tmp_path):
    images = [np.full((30, 60), v) for v in (0.0, 0.5, 1.0)]
    sheet = review.contact_sheet(images, ["a=0", "a=.5", "a=1"], max_width=600)
    # 2 columns of 288 px cells, 144 px tall (the images' 1:2 aspect), 18 px labels, 8 px gaps.
    assert sheet.size == (600, 2 * (144 + 18 + 8) + 8)
    arr = np.asarray(sheet).astype(float)
    first = arr[8 + 10:8 + 134, 20:280]  # black image, row 0, column 0
    third = arr[178 + 10:178 + 134, 20:280]  # white image, row 1, column 0
    assert first.mean() < 5 and third.mean() > 250
    with pytest.raises(ValueError):
        review.contact_sheet(images, ["only one"])
    pair = review.side_by_side(images[0], images[2], ("before", "after"))
    assert pair.width == review.MAX_SHEET


def test_review_set_picks_distinct_regions(tmp_path):
    img = np.zeros((1024, 1024), dtype=np.float32)
    img[50:300, 700:950] = 1.0  # bright block, top right
    yy, xx = np.mgrid[0:1024, 0:1024]
    checker = (xx[600:1000, 50:450] // 4 + yy[600:1000, 50:450] // 4) % 2
    img[600:1000, 50:450] = 0.2 + 0.1 * checker
    paths = review.review_set(img, tmp_path / "rev", crop=256)
    names = {p.name for p in paths}
    assert {"thumb.png", "full.png", "crop_bright.png", "crop_dark.png", "crop_detail.png"} <= names
    index = json.loads((tmp_path / "rev/review.json").read_text())
    bright = index["crops"]["bright"]
    assert bright["x"] >= 512 and bright["y"] < 400
    with Image.open(tmp_path / "rev/full.png") as im:
        assert max(im.size) <= 1400
    with Image.open(tmp_path / "rev/crop_detail.png") as im:
        assert im.size == (256, 256)


def test_review_set_mask_confines_crops(tmp_path):
    img = np.zeros((512, 512), dtype=np.float32)
    img[:, :256] = np.linspace(0, 1, 256)[None, :]  # bright gradient, left half
    img[300:480, 300:480] = 0.05 + 0.05 * (np.arange(180)[None, :] % 2)  # dark texture, right
    mask = np.zeros_like(img, dtype=bool)
    mask[:, 256:] = True
    review.review_set(img, tmp_path / "rev", crop=128, mask=mask)
    crops = json.loads((tmp_path / "rev/review.json").read_text())["crops"]
    assert all(c["x"] >= 256 - 32 for name, c in crops.items() if name != "centre")
    with pytest.raises(ValueError):
        review.review_set(img, tmp_path / "rev2", mask=np.ones((10, 10), bool))


def test_placement_anchor_and_mask_embedding():
    spec = export.PrintSpec(8.5, 11, "in", dpi=100, margin=0.5)
    img = np.ones((100, 100))
    canvas, pl = export.place(img, spec, anchor=(0.5, 0.4), return_placement=True)
    assert canvas.shape == (1100, 850, 3) and pl.width == pl.height == 750
    assert pl.x0 == 50 and pl.y0 == 50 + round(0.4 * (1000 - 750))
    disk = np.zeros((100, 100), bool)
    disk[25:75, 25:75] = True
    m = pl.embed(disk)
    assert m.shape == (1100, 850) and m.dtype == bool
    assert m[pl.y0 + 375, pl.x0 + 375] and not m[5, 5]
    with pytest.raises(ValueError):
        pl.embed(np.zeros((10, 10), bool))


def test_restamp_rewrites_metadata_without_touching_pixels(tmp_path):
    st = studio.Studio("restamp", output_root=tmp_path)
    img = np.random.default_rng(0).random((16, 16, 3))
    with st.run("r", sketch=None, seed=3) as run:
        png = run.save_png("a.png", img)
        tif = run.save_tiff16("a.tif", img)
    before_png = np.asarray(Image.open(png)).copy()
    import tifffile

    before_tif = tifffile.imread(tif)
    new = run.colophon(title="Renamed", mode="documentary", statement="Edited statement.")
    run.restamp("a.png", new)
    run.restamp("a.tif", new)
    assert np.array_equal(np.asarray(Image.open(png)), before_png)
    assert np.array_equal(tifffile.imread(tif), before_tif)
    assert "Edited statement." in export.read_png_text(png)["Description"]
    assert export.read_tiff_description(tif)["Title"] == "Renamed"
    with Image.open(png) as im:
        assert im.info.get("icc_profile")


def test_colophon_summarises_many_inputs_and_latest_link(tmp_path, capsys):
    st = studio.Studio("many", output_root=tmp_path)
    with st.run("stack", sketch=None) as run:
        for k in range(30):
            run.data(f"2015_08_{k:02d}", wavelength=193, unit="relative_log",
                     time=f"2015-08-{k + 1:02d}T00:00:00")
        out = run.save_png("s.png", np.zeros((4, 4)))
    assert "[studio] run ok" in capsys.readouterr().out
    embedded = json.loads(export.read_png_text(out)["Colophon"])
    assert embedded["data"]["summary"]["count"] == 30
    assert embedded["data"]["summary"]["shared"] == {"wavelength": 193, "unit": "relative_log"}
    assert "30 inputs" in export.read_png_text(out)["Description"]
    record = json.loads((run.dir / "run.json").read_text())
    assert len(record["inputs"]) == 30  # full list kept
    latest = st.output_root / "latest"
    assert latest.is_symlink() and latest.resolve() == run.dir.resolve()
    assert len(st.runs()) == 1


def test_review_set_reuses_earlier_crops_and_centres_on_mask(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.random((600, 600)).astype(np.float32) * 0.2
    img[50:200, 400:550] = 1.0
    mask = np.zeros((600, 600), bool)
    mask[200:600, 0:400] = True  # room for four non-overlapping 128 px crops
    review.review_set(img, tmp_path / "a", crop=128, mask=mask)
    first = json.loads((tmp_path / "a/review.json").read_text())["crops"]
    centre = first["centre"]  # skipped only when it can't fit without overlapping
    assert centre["x"] < 400 - 64 and centre["y"] >= 200  # near the mask's centroid
    boxes = list(first.values())
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            assert abs(a["x"] - b["x"]) >= 128 or abs(a["y"] - b["y"]) >= 128
    review.review_set(img * 0.5, tmp_path / "b", crops=tmp_path / "a/review.json")
    second = json.loads((tmp_path / "b/review.json").read_text())["crops"]
    assert {k: (v["x"], v["y"]) for k, v in second.items()} == \
        {k: (v["x"], v["y"]) for k, v in first.items()}
    with pytest.raises(ValueError):
        review.review_set(np.zeros((300, 300)), tmp_path / "c", crops=tmp_path / "a/review.json")


def test_review_set_adapts_crop_size_to_fit_a_small_disk(tmp_path):
    yy, xx = np.mgrid[0:1650, 0:1275]
    disk = np.hypot(xx - 637, yy - 795) < 400
    rng = np.random.default_rng(1)
    img = np.where(disk, 0.3 + 0.4 * rng.random((1650, 1275)), 0.95).astype(np.float32)
    img[600:700, 500:600] = 1.0
    img[900:1000, 700:800] = 0.02
    review.review_set(img, tmp_path / "r", mask=disk)
    index = json.loads((tmp_path / "r/review.json").read_text())
    assert len(index["crops"]) >= 3 and index["crop"] < 318
    assert review.default_crop(4096, 4096) == 512 and review.default_crop(400, 400) == 128


def test_quantize_matches_the_reference_dithers():
    rng = np.random.default_rng(2)
    x = rng.uniform(-0.1, 1.1, (40, 50, 3)).astype(np.float32)
    # triangular (default): as it always was, two float64 draws, rounded
    r = np.random.default_rng(9)
    ref = np.clip(x.astype(np.float64), 0, 1) * 255 + r.random(x.shape) - r.random(x.shape)
    np.testing.assert_array_equal(export.quantize(x, 8, seed=9),
                                  np.clip(np.rint(ref), 0, 255).astype(np.uint8))
    # rectangular: one float32 draw, floored (the films' per-frame grain)
    r = np.random.default_rng(9)
    ref = np.floor(np.clip(x, 0, 1) * 255 + r.random(x.shape, dtype=np.float32))
    out = export.quantize(x, 8, seed=9, noise="rpdf")
    assert out.dtype == np.uint8 and out.shape == x.shape
    np.testing.assert_array_equal(out, np.clip(ref, 0, 255).astype(np.uint8))
    np.testing.assert_array_equal(out, export.quantize(x, 8, seed=9, noise="rpdf"))
    assert not np.array_equal(out, export.quantize(x, 8, seed=10, noise="rpdf"))
    assert export.quantize(x, 16, noise="rpdf").dtype == np.uint16


def test_quantize_edge_values():
    x = np.array([np.nan, np.inf, -np.inf, -0.5, 1.5, 1.0, 0.0])
    assert export.quantize(x, 8, seed=3, noise="rpdf").tolist() == [0, 255, 0, 0, 255, 255, 0]
    assert export.quantize(x, 8, dither=False).tolist() == [0, 255, 0, 0, 255, 255, 0]
    tpdf = export.quantize(x, 8, seed=3)  # +-1 of noise around the clipped values
    assert np.all(np.abs(tpdf.astype(int) - [0, 255, 0, 0, 255, 255, 0]) <= 1)
    assert export.quantize(np.full(8, 1.0, np.float32), 8, noise="rpdf").tolist() == [255] * 8
    with pytest.raises(ValueError):
        export.quantize(x, 8, noise="blue")
