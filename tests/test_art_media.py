"""solarsight.art.animate, vector and fields (vector/encoding tests need the 'art' extra)."""

import re
import shutil
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from solarsight.art import animate, fields

# --- animate --------------------------------------------------------------------------

def test_easing_endpoints_and_loop_phases():
    for kind in animate.EASINGS:
        assert animate.ease(0.0, kind) == pytest.approx(0.0)
        assert animate.ease(1.0, kind) == pytest.approx(1.0)
        assert animate.ease(0.5, kind) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        animate.ease(0.5, "bounce")
    phases = animate.loop_phases(4)
    assert phases.tolist() == [0.0, 0.25, 0.5, 0.75]


def test_timeline_paces_by_real_time_and_marks_gaps():
    t0 = datetime(2014, 1, 1, tzinfo=UTC)
    times = [t0, t0 + timedelta(days=1), t0 + timedelta(days=4)]  # a 3-day gap
    hold = animate.timeline(times, fps=2, seconds_per_day=1.0)
    assert len(hold) == 10  # 5 days of solar time at 2 frames per day
    assert [b.a for b in hold] == [0, 0, 1, 1, 1, 1, 1, 1, 2, 2]
    blank = animate.timeline(times, fps=2, seconds_per_day=1.0, gap="blank", max_gap_days=1.0)
    assert [b.a for b in blank] == [0, 0, 1, 1, 1, None, None, None, 2, 2]
    fade = animate.timeline(times, fps=4, seconds_per_day=1.0, transition=0.5)
    blended = [b for b in fade if b.a != b.b]
    assert blended and all(0 <= b.t <= 1 for b in blended)
    with pytest.raises(ValueError):
        animate.timeline(times[::-1], fps=2, seconds_per_day=1.0)


def test_render_beat_accumulate_and_slit_scan():
    frames = [np.full((2, 3), v, np.float32) for v in (0.0, 1.0, 0.5)]
    blank = np.zeros((2, 3), np.float32)
    assert animate.render_beat(animate.Beat(None, None, 0), frames, blank) is blank
    mid = animate.render_beat(animate.Beat(0, 1, 0.25), frames, blank)
    np.testing.assert_allclose(mid, 0.25)
    acc = list(animate.accumulate(frames, "max"))
    assert [float(a.max()) for a in acc] == [0.0, 1.0, 1.0]
    mean = list(animate.accumulate(frames, "mean"))[-1]
    np.testing.assert_allclose(mean, 0.5)
    trail = list(animate.accumulate(frames, "decay", decay=0.5))
    assert 0.5 < float(trail[-1].max()) < 1.0
    seq = [np.arange(6).reshape(2, 3) + 10 * k for k in range(4)]
    strip = animate.slit_scan(seq, index=1, axis=1)
    assert strip.shape == (2, 4) and strip[0].tolist() == [1, 11, 21, 31]


def test_frame_writer_encodes_h264(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    import imageio_ffmpeg

    writer = animate.FrameWriter(tmp_path / "frames", fps=12)
    for k in range(6):
        writer.add(np.full((33, 47, 3), k / 5, np.float32))  # odd size: needs padding
    out = writer.encode(tmp_path / "clip.mp4", codec="h264")
    n_frames, _ = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert out.exists() and n_frames == 6
    with pytest.raises(ValueError):
        writer.encode(tmp_path / "x", codec="gif")


def test_encode_raw_pipes_frames_and_transcode_scales(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    import imageio_ffmpeg

    frames = [np.full((48, 64, 3), 40 * i, np.uint8) for i in range(5)]
    out = animate.encode_raw(iter([frames[0].tobytes(), *frames[1:]]), tmp_path / "a.mp4",
                             64, 48, fps=10, crf=20, preset="ultrafast")
    assert out.exists() and imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 5
    small = animate.transcode(out, tmp_path / "b.mp4", 32, 24, preset="ultrafast")
    reader = imageio_ffmpeg.read_frames(str(small))
    assert next(reader)["size"] == (32, 24)
    reader.close()

    def failing():
        yield frames[0]
        raise KeyError("render failed")

    with pytest.raises(KeyError):  # the frame source's error, not a hung encoder
        animate.encode_raw(failing(), tmp_path / "c.mp4", 64, 48, fps=10, preset="ultrafast")


def _solid(i):
    return np.full((48, 64, 3), 30 * i, np.uint8).tobytes()


def test_raw_encoder_with_forked_workers_inside(tmp_path):
    """Workers forked while the encoder is open inherit its pipe: with the pool inside the
    ``with`` they exit first, so ffmpeg sees the end of the film (no hang)."""
    pytest.importorskip("imageio_ffmpeg")
    from concurrent.futures import ProcessPoolExecutor

    import imageio_ffmpeg

    with animate.RawEncoder(tmp_path / "f.mp4", 64, 48, fps=10, preset="ultrafast") as film:
        with ProcessPoolExecutor(2) as pool:
            for raw in animate.ordered_map(pool, _solid, range(6), ahead=4):
                film.write(raw)
    assert imageio_ffmpeg.count_frames_and_secs(str(film.out))[0] == 6


def test_ordered_map_keeps_order_and_a_bounded_window():
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    submitted, lock = [], threading.Lock()

    def work(i):
        with lock:
            submitted.append(i)
        time.sleep(0.001 * (i % 3))
        return i * i

    with ThreadPoolExecutor(4) as pool:
        out = []
        for i, r in enumerate(animate.ordered_map(pool, work, range(40), ahead=5)):
            out.append(r)
            assert len(submitted) <= i + 1 + 5  # never more than `ahead` beyond what was taken
    assert out == [i * i for i in range(40)]
    with ThreadPoolExecutor(2) as pool:
        assert list(animate.ordered_map(pool, work, [], ahead=3)) == []


# --- vector ---------------------------------------------------------------------------

@pytest.fixture
def vector():
    pytest.importorskip("shapely")
    from solarsight.art import vector

    return vector


def test_hatch_stays_inside_polygon_with_holes(vector):
    from shapely.geometry import Point, Polygon

    hole = [(15, 15), (25, 15), (25, 25), (15, 25)]
    ring = Polygon([(0, 0), (40, 0), (40, 40), (0, 40)], holes=[hole])
    lines = vector.hatch(ring, spacing=2.0, angle=30)
    assert len(lines) > 15
    grown = ring.buffer(1e-6)
    for line in lines:
        for x, y in line:
            assert grown.contains(Point(x, y))
    assert all(not Point(20, 20).buffer(4).contains(Point(*p)) for line in lines for p in line)
    assert vector.hatch(ring, spacing=0) == []


def test_page_transforms(vector):
    page = vector.LETTER
    assert page.drawable == (12.7, 12.7, 215.9 - 12.7, 279.4 - 12.7)
    a = vector.disk_to_page(page)
    centre = vector.transform(a, [(0, 0)])[0]
    np.testing.assert_allclose(centre, page.centre)
    edge = vector.transform(a, [(1.15, 0)])[0]
    assert edge[0] == pytest.approx(page.centre[0] + (215.9 - 2 * 12.7) / 2)
    f = vector.fit_to_page(page, (0, 0, 1000, 500))
    corners = vector.transform(f, [(0, 0), (1000, 500)])
    assert corners[0][0] == pytest.approx(12.7) and corners[1][0] == pytest.approx(215.9 - 12.7)
    np.testing.assert_allclose(vector.contour_to_xy(np.array([[1.0, 2.0]])), [[2.0, 1.0]])


def test_svg_is_plain_millimetre_paths_with_layers_and_metadata(vector, tmp_path):
    d = vector.Drawing(vector.LETTER)
    d.layer("fine", "#222222", 0.3)
    d.add([(20, 20), (60, 20), (60, 60)], "fine")
    d.add([(80, 80), (120, 80), (120, 120), (80, 120)], "bold", closed=True)
    path = d.save(tmp_path / "plot.svg", metadata={"title": "t", "ledger": [{"step": "x"}]})
    text = path.read_text()
    assert 'width="215.9mm"' in text and 'viewBox="0 0 215.9 279.4"' in text
    assert "transform" not in text and "<line" not in text and "<polyline" not in text
    assert len(re.findall(r'inkscape:groupmode="layer"', text)) == 2
    assert re.search(r'd="M 20\.000 20\.000 L 60\.000 20\.000 L 60\.000 60\.000"', text)
    assert vector.read_svg_metadata(path) == {"title": "t", "ledger": [{"step": "x"}]}


def test_optimize_cuts_travel_and_merges_touching_lines(vector):
    rng = np.random.default_rng(0)
    d = vector.Drawing(vector.LETTER)
    for _ in range(60):
        p = rng.uniform(20, 190, 2)
        d.add([p, p + rng.uniform(-5, 5, 2)], "pen1")
    d.add([(10, 250), (30, 250)], "pen2")
    d.add([(30, 250), (50, 255)], "pen2")  # touches the previous end: should merge
    result = vector.optimize(d, merge_tolerance=0.1)
    assert result["after"]["pen1"]["travel_mm"] < 0.5 * result["before"]["pen1"]["travel_mm"]
    assert result["after"]["pen2"]["paths"] == 1
    drawn = result["before"]["pen1"]["drawn_mm"]
    assert result["after"]["pen1"]["drawn_mm"] == pytest.approx(drawn, rel=1e-6)


def test_optimize_reloops_closed_paths(vector):
    square = np.array([(100, 100), (110, 100), (110, 110), (100, 110), (100, 100)], float)
    out = vector.optimize_paths([square], start=(111, 111))
    np.testing.assert_allclose(out[0][0], (110, 110))
    np.testing.assert_allclose(out[0][0], out[0][-1])


def test_clip_preview_and_page_clip(vector):
    segment = [np.array([(0, 0), (100, 0)])]
    box = [(10, -5), (50, -5), (50, 5), (10, 5)]
    lines = vector.clip(segment, box)
    assert len(lines) == 1
    assert lines[0][0][0] == pytest.approx(10) and lines[0][-1][0] == pytest.approx(50)
    outside = vector.clip(segment, box, keep="outside")
    assert len(outside) == 2
    d = vector.Drawing(vector.LETTER)
    d.add([(0, 50), (300, 50)])
    assert d.clip_to_page() == 0 and d.layers["pen1"].paths[0][0][0] == pytest.approx(12.7)
    img = vector.to_raster_preview(d, dpi=50)
    assert img.shape == (round(279.4 / 25.4 * 50), round(215.9 / 25.4 * 50), 3)
    assert img.min() < 0.5  # the line was drawn


@pytest.mark.skipif(shutil.which("uvx") is None, reason="uvx not available")
def test_vpype_stat_reads_our_svg(vector, tmp_path):
    d = vector.Drawing(vector.LETTER)
    d.add([(20, 20), (120, 20)], "a")
    d.add([(20, 40), (120, 40)], "b")
    path = d.save(tmp_path / "s.svg")
    try:
        report = vector.vpype_stat(path)
    except Exception as exc:  # offline machines can't fetch vpype
        pytest.skip(f"vpype unavailable: {exc}")
    assert "Layer 1" in report and "Layer 2" in report


# --- fields ---------------------------------------------------------------------------

def test_orientation_field_follows_stripes():
    yy, xx = np.mgrid[0:96, 0:96]
    stripes = np.sin(2 * np.pi * yy / 8.0)  # horizontal stripes: structures run along x
    angle, coherence = fields.orientation_field(stripes, sigma=3.0)
    centre = angle[30:66, 30:66]
    assert np.median(np.abs(np.cos(centre))) > 0.99  # along x (modulo pi)
    assert np.median(coherence[30:66, 30:66]) > 0.9
    across, _ = fields.orientation_field(stripes, sigma=3.0, mode="across")
    assert np.median(np.abs(np.sin(across[30:66, 30:66]))) > 0.99
    with pytest.raises(ValueError):
        fields.orientation_field(stripes, mode="diagonal")


def test_streamlines_follow_circles_and_keep_separation():
    yy, xx = np.mgrid[0:128, 0:128]
    angle = np.arctan2(yy - 64, xx - 64) + np.pi / 2  # tangent to circles about the centre
    seeds = fields.seed_grid((128, 128), 16)
    lines = fields.streamlines(angle, seeds, step=1.0, separation=6.0, max_length=300)
    assert len(lines) > 3
    for line in lines:
        r = np.hypot(line[:, 0] - 64, line[:, 1] - 64)
        assert r.std() < 1.5  # stays on its circle
    pts = np.vstack([ln[::3] for ln in lines])
    owner = np.concatenate([np.full(len(ln[::3]), k) for k, ln in enumerate(lines)])
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    for i, j in tree.query_pairs(4.0):
        assert owner[i] == owner[j]  # no two different lines closer than ~separation


def test_seeds_isolines_and_rings():
    mask = np.zeros((64, 64), bool)
    mask[20:44, 20:44] = True
    grid = fields.seed_grid((64, 64), 8, mask)
    assert len(grid) and mask[grid[:, 1].astype(int), grid[:, 0].astype(int)].all()
    rng = np.random.default_rng(0)
    rand = fields.seed_random((64, 64), 50, rng, mask=mask)
    assert mask[rand[:, 1].astype(int), rand[:, 0].astype(int)].all()
    yy, xx = np.mgrid[0:64, 0:64]
    iso = fields.isolines(np.hypot(xx - 32, yy - 32), [10.0, 20.0])
    r10 = np.hypot(iso[10.0][0][:, 0] - 32, iso[10.0][0][:, 1] - 32)
    assert abs(r10.mean() - 10) < 0.5
    rings = fields.mask_rings(mask, spacing=4, count=3)
    assert len(rings) == 3
    gx, mag = fields.gradient_field(xx.astype(float))
    assert np.allclose(np.cos(gx[10:54, 10:54]), 1, atol=1e-6) and mag.mean() > 0


def _greedy_order(vector, paths, merge_tolerance=0.1, start=(0.0, 0.0)):
    """optimize_paths as it was (a Python loop over the closed paths), the reference."""
    paths = [np.asarray(q, dtype=np.float64) for q in paths if len(q) >= 2]
    starts, ends = np.array([q[0] for q in paths]), np.array([q[-1] for q in paths])
    closed = np.array([len(q) >= 4 and np.allclose(q[0], q[-1]) for q in paths])
    used = np.zeros(len(paths), dtype=bool)
    pos, out, current = np.asarray(start, dtype=np.float64), [], None
    for _ in range(len(paths)):
        d_start = np.linalg.norm(starts - pos, axis=1)
        d_end = np.linalg.norm(ends - pos, axis=1)
        for i in np.flatnonzero(closed & ~used):
            d_start[i] = d_end[i] = float(np.min(np.linalg.norm(paths[i] - pos, axis=1)))
        i = int(np.argmin(np.where(used, np.inf, np.minimum(d_start, d_end))))
        used[i] = True
        q = paths[i]
        if closed[i]:
            q = vector._reloop(q, pos)
        elif d_end[i] < d_start[i]:
            q = q[::-1]
        if current is not None and np.linalg.norm(current[-1] - q[0]) <= merge_tolerance:
            current = np.vstack([current, q[1:]])
        else:
            if current is not None:
                out.append(current)
            current = q
        pos = current[-1]
    out.append(current)
    return out


def test_optimize_paths_matches_the_greedy_reference(vector):
    rng = np.random.default_rng(7)
    paths = []
    for _ in range(150):  # closed rings of many sizes, open walks, a few touching pairs
        a = np.linspace(0, 2 * np.pi, int(rng.integers(5, 40)))
        ring = np.stack([np.cos(a), np.sin(a)], 1) * rng.uniform(1, 6) + rng.uniform(0, 200, 2)
        ring[-1] = ring[0]
        paths.append(ring)
        walk = rng.uniform(0, 200, 2) + np.cumsum(rng.normal(0, 2, (int(rng.integers(2, 9)), 2)), 0)
        paths.append(walk)
    paths += [np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[1.05, 1.0], [3.0, 2.0]]),
              np.array([[5.0, 5.0]])]  # a single point is dropped
    got = vector.optimize_paths(paths, start=(100.0, 100.0))
    want = _greedy_order(vector, paths, start=(100.0, 100.0))
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b)
