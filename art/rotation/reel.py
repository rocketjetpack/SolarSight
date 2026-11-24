"""A short film (~108 s, 4K, 30 fps): a title; what the network is given and what it does, on
one day; the triptych from that day; the single Sun at 4K sweeping 171 -> 193 -> 304 A, each
with its feature's outlines; credits. One clock throughout (the triptych film's): the model's
day is the triptych's first frame, and the single Sun continues where the triptych stops.

Model section (``explain.capture_day``): the coronal-hole / active-region U-Net's real input
planes, the six most varied feature maps of each encoder and decoder stage (nearest-neighbour
enlarged, so each stage's resolution shows), and its two probability maps, outlined at their
thresholds (0.40). Then the second network, and what it learned from: a MAGFiLO training image
(GONG H-alpha, from the ground) with each annotator's filament outlines, the outlines carried
onto the SDO/AIA 304 frame paired with it, and the filament ensemble's map of the same day
joining the outputs. These become the triptych's first frame: each map, resampled to its
panel, moves into place, and the Suns fade in under the outlines.

    .venv/bin/python art/rotation/reel.py --tones-from <triptych run>/run.json [--stills]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--day", default="2024-05-08", help="the model's day = the triptych's start")
ap.add_argument("--sample", default="daily_2024_05_08", help="daily-cache sample of that day")
ap.add_argument("--tones-from", type=Path, required=True, help="triptych run.json")
ap.add_argument("--store", default="/mnt/ceph/users/kmclennan/solarsight/raw/helioviewer_4096")
ap.add_argument("--name", default="reel")
ap.add_argument("--workers", type=int, default=24)
ap.add_argument("--crf", type=int, default=16)
ap.add_argument("--stills", action="store_true", help="one still per beat, no film")
ap.add_argument("--band", action="store_true", help="keep the unrolled strip in the triptych")
args = ap.parse_args()

FPS = 30
# the model section is choreographed on a 600-frame timeline (plus the filament beat, GL frames
# inserted at G0) and played slower, beat by beat: channels 7 s, stacking 4.5 s, encoder 9 s,
# decoder 5 s, outputs 6 s, filaments (GONG -> AIA -> the ensemble) 15 s, into the triptych 6 s
G0, GL = 480, 450
WARP_OLD = [0, 120, 200, 345, 405, G0, G0 + GL, 600 + GL]
WARP_NEW = [0, 210, 345, 615, 765, 945, 945 + GL, 1125 + GL]
TITLE, EXPLAIN, TRIP, SINGLE, CREDITS = 150, WARP_NEW[-1], 450, 900, 150
SPAN = 300  # single Sun: frames per channel
ROOT = Path("data/processed/rotation/30fps-30s")
CLOCK = json.loads((ROOT / "clock.json").read_text())
EPOCH, DT = pd.Timestamp(CLOCK["epoch"]), pd.Timedelta(minutes=CLOCK["dt_minutes"])
DAY = pd.Timestamp(args.day, tz="UTC")
K0 = int(np.ceil((DAY - EPOCH) / DT))
K_END = K0 + TRIP + SINGLE + 1
END_DAY = (EPOCH + K_END * DT).normalize() + pd.Timedelta(days=1)

sys.argv = ["film.py", "--start", str(DAY.date()), "--end", str(END_DAY.date()), "--name",
            args.name, "--tape-start", "2024-01-01", *([] if args.band else ["--no-band"])]
sys.path.insert(0, "art/rotation")
import explain  # noqa: E402
import film  # noqa: E402
import look  # noqa: E402
import outlines as ol  # noqa: E402
from derotate import Disk  # noqa: E402
from hires import Hires  # noqa: E402

from solarsight.art import color, review  # noqa: E402
from solarsight.art.extremes import degradation_factors  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402
from solarsight.preprocessing.geometry import (  # noqa: E402
    canonical_center,
    canonical_radius,
    radius_grid,
)

H, W = look.CANVAS_H, look.CANVAS_W
SIZE = 2000  # the single Sun's panel
S_TOP, S_LEFT = (H - SIZE) // 2, (W - SIZE) // 2
SINGLE_ORDER = ("ar-171", "ch-193", "fil-304")
ACT_RAMP = color.ramp(["#07060b", "#3b3350", "#b9a9cc", "#f6f1e7"])
LINE = (0.36, 0.33, 0.42)
DISK_GREY = np.float32(0.07)  # the disk behind the probability maps, for place
STAGE_GAMMA = 0.6  # feature maps are sparse (ReLU): lift the mid-tones for display
VIGNETTE = (1.12, 1.27)  # single Sun: corona faded out between these radii (R_sun)

TITLE_LINES = [("SolarSight", 150, "#f1ece0", "medium"),
               ("the Sun near the maximum of cycle 25, and what neural networks find in it",
                50, "#b8b2a6", "regular"),
               ("SDO/AIA  ·  May–June 2024", 40, "#8a857b", "regular")]
CREDIT_LINES = [
    ("Images: NASA/SDO and the AIA science team (JSOC synoptic files; Helioviewer 4096 px "
     "JPEG2000)", 40),
    ("Coronal holes and active regions: a U-Net trained on SCSS-Net annotations", 40),
    ("Filaments: three U-Nets trained on MAGFiLO annotations (Ahmadzadeh et al. 2024), their "
     "probabilities averaged", 40),
    ("Hα images the filaments were outlined on: GONG, NSO Integrated Synoptic Program (NISP)",
     40),
    ("Every outline is a model prediction, not an observation; between daily predictions it "
     "is carried by differential rotation", 40),
]

# the U: front-tile centre and size per stage (4K px)
LAYOUT = {
    "input": (430, 700, 400), "stem": (860, 760, 280), "layer1": (1160, 900, 230),
    "layer2": (1420, 1040, 185), "layer3": (1650, 1170, 150), "layer4": (1860, 1290, 120),
    "decoder1": (2070, 1170, 150), "decoder2": (2300, 1040, 185),
    "decoder3": (2570, 900, 230), "decoder4": (2880, 760, 280), "decoder5": (3200, 680, 300),
}
OUT_POS = {"coronal_hole": (3590, 470, 360), "active_region": (3590, 1000, 360),
           "filament": (3590, 1530, 360)}
# the filament beat's example: a MAGFiLO training image with three annotators and a long
# filament clear in both H-alpha and 304 A, and the SDO/AIA frame paired with it in the cache
GONG_SAMPLE = "2015_03_25__01_55_54_gong_U"
MAGFILO = Path("data/processed/magfilo_v1")
GONG_TILE = 1000
GONG_XY = {"gong": (850, 1060), "aia": (2350, 1060)}
GONG_SUBS = [
    (45, 185, "it learned from people: filaments outlined by eye on hydrogen-alpha images from "
              "GONG, NSO's ground-based telescopes"),
    (190, 325, "their outlines, carried onto the SDO/AIA images taken within minutes, are what "
               "it was trained to reproduce"),
    (330, GL, "three U-Nets learned from 507 such images to find filaments in EUV alone; their "
              "average for 8 May 2024:"),
]
SKIPS = [("stem", "decoder4"), ("layer1", "decoder3"), ("layer2", "decoder2"),
         ("layer3", "decoder1")]
STAGES = ("stem", "layer1", "layer2", "layer3", "layer4", "decoder1", "decoder2", "decoder3",
          "decoder4", "decoder5")
APPEAR = {s: 200 + 30 * i for i, s in enumerate(STAGES[:5])} | {
    s: 350 + 14 * i for i, s in enumerate(STAGES[5:])}
DECK_ORDER = (171, 193, 211, 304, 335, 94, 131)  # input deck, front to back (then mu)
PANEL_X = {"ar-171": 0, "ch-193": 1, "fil-304": 2}
FEATURE_PANEL = {"active_region": "ar-171", "coronal_hole": "ch-193", "filament": "fil-304"}

P: dict = {}  # everything precomputed in the parent (read by the forked workers)


# -- small drawing helpers ----------------------------------------------------------------
def ss(e0: float, e1: float, x: float) -> float:
    return float(ol.smoothstep(e0, e1, x))


def lerp(a, b, u):
    return a + (b - a) * u


def text(s: str, size: int, hexc: str, weight: str = "regular") -> np.ndarray:
    """RGBA float patch of one line of text."""
    key = (s, size, hexc, weight)
    if key in P.setdefault("text", {}):
        return P["text"][key]
    font = ImageFont.truetype(look.font_path(weight), size)
    x0, y0, x1, y1 = font.getbbox(s)
    im = Image.new("RGBA", (x1 - x0 + 8, int(size * 1.35) + 8), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((4 - x0, 4), s, font=font, fill=hexc)
    P["text"][key] = np.asarray(im, np.float32) / 255
    return P["text"][key]


def put(canvas: np.ndarray, rgba_or_rgb: np.ndarray, x: float, y: float, alpha: float = 1.0,
        anchor: str = "c") -> None:
    """Composite onto canvas at (x, y): anchor c = centre, l = left-middle, t = top-centre."""
    if alpha <= 0:
        return
    img = rgba_or_rgb
    h, w = img.shape[:2]
    x0 = int(round(x - w / 2)) if anchor in "ct" else int(round(x))
    y0 = int(round(y - h / 2)) if anchor in "cl" else int(round(y))
    ya, yb, xa, xb = max(y0, 0), min(y0 + h, H), max(x0, 0), min(x0 + w, W)
    if ya >= yb or xa >= xb:
        return
    sub = img[ya - y0:yb - y0, xa - x0:xb - x0]
    if sub.shape[2] == 4:
        a = sub[..., 3:4] * alpha
        rgb = sub[..., :3]
    else:
        a, rgb = alpha, sub
    region = canvas[ya:yb, xa:xb]
    canvas[ya:yb, xa:xb] = region * (1 - a) + rgb * a


def tile(gray01: np.ndarray, size: int, ramp: np.ndarray | None = None,
         nearest: bool = False, border: bool = True) -> np.ndarray:
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    g = cv2.resize(gray01.astype(np.float32), (size, size), interpolation=interp)
    img = (color.apply_ramp(g, ramp) if ramp is not None else
           np.repeat(g[..., None], 3, axis=2)).astype(np.float32)
    if border:
        img[:2], img[-2:], img[:, :2], img[:, -2:] = LINE, LINE, LINE, LINE
    return img


def glow(prob: np.ndarray, feature: str) -> np.ndarray:
    return (ol.smoothstep(0.15, 0.9, prob)[..., None] *
            look.rgb(look.PALETTES[look.PALETTE][feature])).astype(np.float32)


def contour(prob: np.ndarray, thr: float, width: float) -> np.ndarray:
    gy, gx = np.gradient(prob)
    d = (prob - thr) / np.maximum(np.hypot(gx, gy), 1e-4)
    return ol.stroke(d, width).astype(np.float32)


def to_float(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32) / 255


def to_bytes(img: np.ndarray, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    q = np.floor(np.clip(img, 0, 1) * 255 + rng.random(img.shape, dtype=np.float32))
    return np.clip(q, 0, 255).astype(np.uint8).tobytes()


def line(canvas, a, b, alpha, width=3):
    if alpha > 0:
        layer = np.zeros(canvas.shape[:2], np.float32)
        cv2.line(layer, tuple(int(v) for v in a), tuple(int(v) for v in b), 1.0, width,
                 cv2.LINE_AA)
        m = layer[..., None] * alpha
        canvas[:] = canvas * (1 - m) + np.asarray(LINE, np.float32) * m


def out_tile(p: np.ndarray, on: np.ndarray, feature: str, thr: float, width: float):
    """An output tile: (glow over a faint disk, framed; its contour at thr; outline colour)."""
    size = OUT_POS[feature][2]
    g = cv2.resize(glow(p, feature) + DISK_GREY * on[..., None] * (p < 0.15)[..., None],
                   (size, size), interpolation=cv2.INTER_AREA)
    g[:2], g[-2:], g[:, :2], g[:, -2:] = LINE, LINE, LINE, LINE
    c = cv2.resize(contour(p, thr, width), (size, size), interpolation=cv2.INTER_AREA)[..., None]
    return g, c, look.rgb(look.PALETTES[look.PALETTE][feature])


def gong_example() -> dict:
    """The filament beat's tiles, all GONG_TILE px with the same disk framing (canonical
    radius): the GONG H-alpha image, masked to the disk (the archive JPEG carries NSO's text,
    logo and a limb circle outside it); each annotator's outlines on it (GONG-frame
    coordinates); the paired SDO/AIA 304 frame from the filament cache, in its AIA colours;
    the same outlines as stored for training (corrected onto AIA)."""
    from solarsight.data.gong import load_gray
    from solarsight.models.filaments import FilamentObservation

    row = pd.read_parquet(MAGFILO / "samples.parquet").set_index("sample_id").loc[GONG_SAMPLE]
    stem = Path(row["label_file"]).stem
    rec = FilamentObservation.model_validate_json(
        Path(f"data/annotations/filaments/magfilo/{stem}.json").read_text())
    n, geo = GONG_TILE, rec.geometry
    c, r = canonical_center(n), canonical_radius(n)
    rr = radius_grid(n)
    # GONG: area-resample so the disk radius becomes r, then shift its centre onto c
    gray = load_gray(Path(f"data/raw/gong/magfilo/{stem[:4]}/{stem}.jpg"))
    k = r / geo.radius_px
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    shift = np.float32([[1, 0, c - ((geo.cx + .5) * k - .5)], [0, 1, c - ((geo.cy + .5) * k - .5)]])
    g = cv2.warpAffine(small, shift, (n, n), flags=cv2.INTER_LINEAR)
    lo, hi = np.percentile(g[rr < 0.97], [1, 99.97])  # plage unclipped, the mottle not forced
    g = np.clip((g - lo) / (hi - lo), 0, 1)
    gong = np.dstack([np.repeat(g[..., None], 3, 2),  # NSO's limb circle lies at ~0.99 R
                      1 - ol.smoothstep(0.97, 0.982, rr)]).astype(np.float32)
    # AIA 304, paired with this GONG time in the cache (canonical 1024 px)
    wls = json.loads((MAGFILO / "preprocess_config.json").read_text())["wavelengths"]
    a = np.load(MAGFILO / "images.npy", mmap_mode="r")[int(row["sample_index"]),
                                                       wls.index(304)].astype(np.float32)
    a = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(a[rr <= 1.0], [0.5, 99.5])
    a = color.apply_ramp(np.clip((a - lo) / (hi - lo), 0, 1), color.aia_ramp(304))
    aia = np.dstack([a, 1 - ol.smoothstep(1.1, 1.26, rr)]).astype(np.float32)
    rgb = look.rgb(look.PALETTES[look.PALETTE]["filament"])

    def layer(polys) -> np.ndarray:
        m = np.zeros((n, n), np.float32)
        for p in polys:
            pts = np.round((c + np.asarray(p) * r) * 16).astype(np.int32)
            cv2.polylines(m, [pts], True, 1.0, 3, cv2.LINE_AA, shift=4)
        return np.dstack([np.broadcast_to(rgb, (n, n, 3)), 0.8 * m]).astype(np.float32)

    drawn = [i for i in rec.instances if not i.empty]
    aia_time = pd.to_datetime(Path(row["frame_304"]).name[:20], format="%Y_%m_%d__%H_%M_%S")
    return {
        "gong": gong, "aia": aia,
        "gong_lines": [layer([rec.source_points(f.polygon) for f in i.filaments])
                       for i in drawn],
        "gong_union": layer([rec.source_points(f.polygon) for i in drawn for f in i.filaments]),
        "aia_lines": layer([f.polygon for i in drawn for f in i.filaments]),
        "gong_label": f"GONG Hα 656.3 nm  ·  {rec.site}  ·  "
                      f"{rec.timestamp:%-d %B %Y, %H:%M} UT",
        "gong_note": f"{len(drawn)} annotators, each on their own (MAGFiLO)",
        "aia_label": f"SDO/AIA 304 Å  ·  {aia_time:%-d %B %Y, %H:%M} UT",
        "aia_note": "the filaments are dark here too, and broader",
    }


# -- precomputation (parent) ---------------------------------------------------------------
def prepare() -> None:
    film.load_stacks()
    days = pd.date_range(film.TAPE_START.normalize() - pd.Timedelta(days=2),
                         film.END.normalize() + pd.Timedelta(days=2))
    for wl in film.WLS:
        film.DEG[wl] = dict(zip(days, degradation_factors(wl, [d.to_pydatetime()
                                                                for d in days])))
    film.TONES.update({int(wl): tuple(v) for wl, v in
                       json.loads(args.tones_from.read_text())["params"]["tones"].items()})
    film.CAPTIONS = look.captions([look.VERSIONS[p] for p in film.PANELS])
    film.PREDICTIONS.extend(ol.load(film.TAPE_START, film.END,
                                    field_cache="data/processed/rotation/fields",
                                    workers=args.workers))
    if args.band:
        film.build_tape()
    t_single = (EPOCH + (K0 + TRIP) * DT, EPOCH + K_END * DT)
    P["hires"] = {look.VERSIONS[v][0]: Hires(args.store, look.VERSIONS[v][0], EPOCH, DT,
                                             *t_single) for v in SINGLE_ORDER}
    E = explain.capture_day(args.sample)
    P["explain"] = E
    wls = [int(w) for w in E["wavelengths"]]
    row = 460
    P["row_x"] = [(W - (7 * row + 6 * 40)) / 2 + row / 2 + j * (row + 40) for j in range(7)]
    P["row_size"] = row
    P["in_colour"] = {wl: tile(E["inputs"][j], row, color.aia_ramp(wl), border=False)
                      for j, wl in enumerate(wls)}
    P["in_grey"] = {wl: tile(E["inputs"][j], row, border=False) for j, wl in enumerate(wls)}
    P["mu"] = tile(E["mu"], LAYOUT["input"][2])
    P["stage"] = {s: [tile(m ** STAGE_GAMMA, LAYOUT[s][2], ACT_RAMP, nearest=True)
                      for m in E[f"stage_{s}"]] for s in STAGES}
    P["out_raw"] = {}
    on = radius_grid(E["probs"].shape[-1]) <= 1.0  # raw output beyond the limb is meaningless
    for j, f in enumerate(str(x) for x in E["features"]):
        P["out_raw"][f] = out_tile(E["probs"][j] * on, on, f, float(E["thresholds"][j]), 1.4)
    stores = ol._stores("data/processed/daily_v1")
    # the filament ensemble's map of the same day (stored daily prediction, 1024 px; masked
    # beyond the limb and faded past 60-70 deg from the central meridian, as in the film)
    daily = pd.read_parquet("data/processed/daily_v1/samples.parquet").set_index("sample_id")
    n = 1024
    canon = Disk(n, canonical_center(n), canonical_center(n), canonical_radius(n))
    p_fil = ol.probability(film.PREDICTIONS, stores, "filament",
                           pd.Timestamp(daily.at[args.sample, "time"]), canon)
    P["out_raw"]["filament"] = out_tile(
        p_fil, radius_grid(n) <= 1.0, "filament",
        float(stores[ol.SOURCES["filament"][0]][0]["thresholds"]["filament"]), 2.8)
    P["gong"] = gong_example()
    # the same predictions on the triptych's panels at its first frame
    s = look.PANEL / film.SIZE
    P["panel"] = {}
    for version in film.PANELS:
        wl, feats = look.VERSIONS[version]
        _, disk, used = film.log_intensity(wl, K0)
        big = Disk(look.PANEL, (disk.cx + .5) * s - .5, (disk.cy + .5) * s - .5, disk.radius * s)
        t_used = EPOCH + used * DT
        f = feats[0]
        prob = ol.probability(film.PREDICTIONS, stores, f, t_used, big)
        lines_only = look.overlay(np.zeros((look.PANEL, look.PANEL, 3), np.float32), t_used,
                                  big, feats, film.PREDICTIONS, scale=s)
        r = np.hypot(*big.coords())
        on_big = (r <= 1.0)[..., None]
        mask = (1 - ol.smoothstep(1.0, 1.006, r)).astype(np.float32)  # only the disk is drawn
        P["panel"][f] = (glow(prob, f) + DISK_GREY * on_big * (prob < 0.15)[..., None],
                         lines_only, mask)
    P["first"] = to_float(film.render(K0))
    P["single_text"] = {}


# -- sections ------------------------------------------------------------------------------
def title_frame(i: int) -> np.ndarray:
    canvas = np.zeros((H, W, 3), np.float32)
    a = ss(0, 30, i) * (1 - ss(120, 148, i))
    y = H / 2 - 170
    for s, size, hexc, weight in TITLE_LINES:
        put(canvas, text(s, size, hexc, weight), W / 2, y, a)
        y += size * 1.25 + 50
    return canvas


def deck(canvas, tiles, cx, cy, alpha, t_frames=None, depth_dim=0.13):
    """A stack of maps, front at (cx, cy), the rest up and to the right; the front tile
    cycles through the maps when ``t_frames`` is given."""
    n = len(tiles)
    size = tiles[0].shape[0]
    o = size * 0.06
    c, frac = 0, 0.0
    if t_frames is not None:
        c = int(t_frames // 24)
        frac = ss(16, 24, t_frames % 24)
    for j in range(n - 1, -1, -1):
        img = tiles[(c + j) % n]
        if j == 0 and frac > 0:
            img = img * (1 - frac) + tiles[(c + 1) % n] * frac
        put(canvas, img * max(1 - depth_dim * j, 0.25), cx + j * o, cy - j * o, alpha)


def filament_beat(canvas: np.ndarray, u: float) -> None:
    """GONG H-alpha with the annotators' outlines (one after another), then the outlines
    carried onto the paired AIA 304 frame; u counts frames from the beat's start (1:1)."""
    G = P["gong"]
    out = 1 - ss(400, 440, u)
    put(canvas, text("A second network: filaments", 72, "#f1ece0", "medium"), W / 2, 210,
        ss(30, 55, u) * out)
    for a0, a1, s in GONG_SUBS:
        put(canvas, text(s, 42, "#a8a296"), W / 2, 310,
            ss(a0, a0 + 15, u) * (1 - ss(a1 - 12, a1, u)))
    (gx, gy), (ax, ay) = GONG_XY["gong"], GONG_XY["aia"]
    below = GONG_TILE * 0.48
    put(canvas, G["gong"], gx, gy, ss(30, 60, u) * out)
    put(canvas, text(G["gong_label"], 36, "#c9c3b6"), gx, gy + below, ss(40, 65, u) * out)
    for j, lyr in enumerate(G["gong_lines"]):
        put(canvas, lyr, gx, gy, ss(75 + 22 * j, 100 + 22 * j, u) * out)
    put(canvas, text(G["gong_note"], 32, "#8a857b"), gx, gy + below + 55,
        ss(100, 125, u) * out)
    put(canvas, G["aia"], ax, ay, ss(185, 215, u) * out)
    put(canvas, text(G["aia_label"], 36, "#c9c3b6"), ax, ay + below, ss(195, 220, u) * out)
    carry = ss(215, 275, u)
    if 0 < carry < 1:  # a copy of the outlines travels from one image to the other
        put(canvas, G["gong_union"], lerp(gx, ax, carry), lerp(gy, ay, carry),
            ss(215, 225, u) * (1 - ss(268, 275, u)))
    # then dimmed, so the dark ribbons they mark show through
    put(canvas, G["aia_lines"], ax, ay, ss(268, 280, u) * (1 - 0.35 * ss(290, 320, u)) * out)
    put(canvas, text(G["aia_note"], 32, "#8a857b"), ax, ay + below + 55,
        ss(285, 310, u) * out)


def explain_frame(f: int) -> np.ndarray:
    canvas = np.zeros((H, W, 3), np.float32)
    E = P["explain"]
    wls = [int(w) for w in E["wavelengths"]]
    fade_all = 1 - ss(480, 510, f)
    head = ss(0, 20, f) * (1 - ss(180, 200, f))
    # 1-2: the seven channels, colour draining to grey, then stacking into the input
    if f < 200:
        put(canvas, text("What the network is given", 72, "#f1ece0", "medium"), W / 2, 210,
            head)
        put(canvas, text("SDO/AIA, 8 May 2024, 00:00 UT: seven extreme-ultraviolet channels, "
                         "512 × 512 px each", 42, "#a8a296"), W / 2, 310, head)
        put(canvas, text("it is given numbers, not colours: each channel is one plane of "
                         "brightness values", 42, "#a8a296"), W / 2, 1720,
            ss(70, 95, f) * (1 - ss(120, 140, f)))
        put(canvas, text("with two more kinds of plane, where each point lies on the disk and "
                         "which channels are present: 15 planes in all", 42, "#a8a296"),
            W / 2, 1720, ss(140, 160, f) * (1 - ss(185, 200, f)))
    grey = ss(70, 110, f)
    move = ss(120, 180, f)
    ix, iy, isz = LAYOUT["input"]
    o = isz * 0.06
    alpha_in = fade_all
    order = sorted(range(7), key=lambda j: -DECK_ORDER.index(wls[j]))  # back first
    if move > 0:
        put(canvas, P["mu"] * 0.25, ix + 7 * o, iy - 7 * o, ss(150, 180, f) * alpha_in)
    for j in order:
        wl = wls[j]
        appear = ss(8 * j, 8 * j + 20, f)
        img = P["in_colour"][wl] * (1 - grey) + P["in_grey"][wl] * grey
        depth = DECK_ORDER.index(wl)
        x = lerp(P["row_x"][j], ix + depth * o, move)
        y = lerp(H / 2 + 20, iy - depth * o, move)
        size = int(round(lerp(P["row_size"], isz, move)))
        if size != img.shape[0]:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        if move >= 1:
            img = img * max(1 - 0.13 * depth, 0.25)
        put(canvas, img, x, y, appear * alpha_in)
        if move < 1:
            put(canvas, text(f"{wl} Å", 40, "#c9c3b6"), x, y + size / 2 + 50,
                appear * (1 - move))
    if f >= 180:
        put(canvas, text("15 planes · 512 px", 34, "#8a857b"), ix, iy + isz / 2 + 50,
            ss(180, 200, f) * fade_all)
    # 3: the network, stage by stage, real feature maps
    if 200 <= f < 520:
        ehead = ss(200, 220, f) * fade_all
        put(canvas, text("What the network does", 72, "#f1ece0", "medium"), W / 2, 210, ehead)
        subs = [(200, 345, "encoder (ResNet-34): five stages, each a coarser summary of the "
                           "image in more feature maps"),
                (345, 405, "decoder: back up to full resolution, with fine detail carried "
                           "across from the encoder"),
                (405, 520, "output: for every pixel, the probability of a coronal hole and of "
                           "an active region; outlined where it passes 0.40")]
        for a0, a1, s in subs:
            put(canvas, text(s, 42, "#a8a296"), W / 2, 310,
                ss(a0, a0 + 15, f) * (1 - ss(a1 - 10, a1, f)) * fade_all)
        put(canvas, text("shown: this day's own feature maps, the six most varied of each "
                         "stage", 34, "#7d786f"), W / 2, 1980, ss(230, 260, f) * fade_all)
        # the path and the skip connections, behind the tiles
        path = ["input", *STAGES]
        for a, b in zip(path, path[1:]):
            line(canvas, LAYOUT[a][:2], LAYOUT[b][:2], ss(APPEAR[b] - 6, APPEAR[b] + 10, f)
                 * fade_all * 0.8)
        for a, b in SKIPS:
            line(canvas, LAYOUT[a][:2], LAYOUT[b][:2], ss(APPEAR[b], APPEAR[b] + 16, f)
                 * fade_all * 0.6, 2)
        for o_f in ("coronal_hole", "active_region"):
            line(canvas, LAYOUT["decoder5"][:2], OUT_POS[o_f][:2], ss(405, 420, f) * fade_all)
        for s in STAGES:
            a = ss(APPEAR[s], APPEAR[s] + 16, f) * fade_all
            if a <= 0:
                continue
            cx, cy, sz = LAYOUT[s]
            deck(canvas, P["stage"][s], cx, cy, a, t_frames=f - APPEAR[s])
            ch, res = (int(v) for v in E[f"channels_{s}"])
            put(canvas, text(f"{ch} maps · {res} px", 30, "#8a857b"), cx,
                cy + sz / 2 + 40, a)
        put(canvas, text("encoder", 40, "#c9c3b6", "medium"), 1150, 1480,
            ss(215, 235, f) * fade_all)
        put(canvas, text("decoder", 40, "#c9c3b6", "medium"), 2650, 1480,
            ss(350, 370, f) * fade_all)
    # 5: how the filament network learned (GONG -> AIA), then its map joins the outputs
    if G0 <= f < G0 + GL:
        filament_beat(canvas, f - G0)
    # 4, 6: the outputs, held through the filament beat, then onto the triptych
    g_clock = f if f < G0 else (G0 if f < G0 + GL else f - GL)
    if f >= 405:
        move = ss(480, 540, g_clock)
        swap = ss(480, 492, g_clock)
        glow_a = 1 - 0.75 * ss(545, 575, g_clock)
        for feat in ("active_region", "coronal_hole", "filament"):
            g, c, rgb = P["out_raw"][feat]
            if feat == "filament":
                a, ca = ss(G0 + 340, G0 + 370, f), ss(G0 + 370, G0 + 395, f)
            else:
                a, ca = ss(405, 430, f), ss(445, 470, f)
            if a <= 0:
                continue
            ox, oy, osz = OUT_POS[feat]
            panel = FEATURE_PANEL[feat]
            px = look.PANEL * PANEL_X[panel] + look.PANEL / 2
            py = look.PANEL_TOP + look.PANEL / 2
            x, y = lerp(ox, px, move), lerp(oy, py, move)
            size = int(round(lerp(osz, look.PANEL, move)))
            raw = g * (1 - ca * 0.4) + rgb * c * ca
            pg, pl, pm = P["panel"][feat]
            panel_img = np.dstack([pg * glow_a + pl, pm])  # transparent off the disk
            if size != look.PANEL:
                panel_img = cv2.resize(panel_img, (size, size), interpolation=cv2.INTER_AREA)
            if swap < 1:
                img = np.dstack([cv2.resize(raw, (size, size), interpolation=cv2.INTER_AREA),
                                 np.ones((size, size), np.float32)])
                img = img * (1 - swap) + panel_img * swap
            else:
                img = panel_img
            put(canvas, img, x, y, a)
            if g_clock < 500:
                name = look.NAMES[feat]
                put(canvas, text(name, 34, "#c9c3b6"), ox, oy + osz / 2 + 40,
                    a * (1 - ss(480, 495, g_clock)))
    # the Suns fade in under the outlines: the triptych's first frame
    b = ss(555, 599, g_clock)
    if b > 0:
        canvas = canvas * (1 - b) + P["first"] * b
    return canvas


def single_text(version: str) -> list:
    wl, feats = look.VERSIONS[version]
    items = [(text(look.NAMES[feats[0]], 54, look.KEY_TEXT), 160, H - 330, "l"),
             (text(f"SDO/AIA {wl} Å", 38, look.KEY_DIM), 160, H - 262, "l"),
             (text("outlines: model predictions", 30, look.KEY_DIM), W - 620, H - 120, "l")]
    x = 160
    for v in SINGLE_ORDER:
        on = v == version
        items.append((text(f"{look.VERSIONS[v][0]} Å", 32, look.KEY_TEXT if on else "#4a4740",
                           "medium"), x, H - 190, "l"))
        x += 150
    return items


def sun(version: str, k: int) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """(the Sun at SIZE px, toned and outlined; its alpha: the corona faded out radially
    between VIGNETTE radii and at the panel edges; film time)."""
    wl, feats = look.VERSIONS[version]
    lv, disk, ft, _ = P["hires"][wl].frame(k, SIZE)
    img = look.tone(lv, wl, film.TONES[wl], 0.0, disk, SIZE / 1024)
    img = look.overlay(img, ft, disk, feats, film.PREDICTIONS, scale=SIZE / 1024)
    alpha = (1 - ol.smoothstep(*VIGNETTE, np.hypot(*disk.coords()))) * look.edge_fade(SIZE, 80)
    return img, alpha.astype(np.float32), EPOCH + k * DT


def single_frame(j: int) -> np.ndarray:
    k = K0 + TRIP + j
    version = SINGLE_ORDER[min(j // SPAN, 2)]
    img, alpha, t = sun(version, k)
    dip = min(ss(0, 12, abs(j - SPAN)), ss(0, 12, abs(j - 2 * SPAN)))
    out = 1 - ss(SINGLE - 40, SINGLE - 2, j)
    zoom = ss(0, 30, j)
    canvas = np.zeros((H, W, 3), np.float32)
    if zoom < 1:  # from the triptych's 171 panel to the single Sun
        canvas = to_float(film.render(k)) * (1 - zoom)
        size = int(round(lerp(look.PANEL, SIZE, zoom)))
        x = lerp(look.PANEL / 2, W / 2, zoom)
        y = lerp(look.PANEL_TOP + look.PANEL / 2, H / 2, zoom)
        rgba = np.dstack([img, alpha])
        put(canvas, cv2.resize(rgba, (size, size), interpolation=cv2.INTER_AREA), x, y,
            ss(0, 6, j))
    else:
        canvas[S_TOP:S_TOP + SIZE, S_LEFT:S_LEFT + SIZE] = img * (alpha * dip)[..., None]
    stamped = look.stamp(canvas.copy(), t, look.DATE_SIZE, look.TIMELINE_DATE_TOP)  # as triptych
    canvas = canvas * (1 - zoom) + stamped * zoom
    cap = ss(15, 35, j) * dip
    for patch, x, y, anchor in single_text(version):
        put(canvas, patch, x, y, cap, anchor)
    sw =look.rgb(look.PALETTES[look.PALETTE][look.VERSIONS[version][1][0]])
    put(canvas, np.broadcast_to(sw, (4, 45, 3)).copy(), 100, H - 300, cap, "l")
    return canvas * out


def credits_frame(i: int) -> np.ndarray:
    canvas = np.zeros((H, W, 3), np.float32)
    a = ss(10, 35, i) * (1 - ss(120, 148, i))
    y = H / 2 - 45 * (len(CREDIT_LINES) - 1)
    for s, size in CREDIT_LINES:
        put(canvas, text(s, size, "#a8a296"), W / 2, y, a)
        y += 90
    return canvas


BOUNDS = np.cumsum([0, TITLE, EXPLAIN, TRIP, SINGLE, CREDITS])


def frame(i: int) -> bytes:
    s = int(np.searchsorted(BOUNDS, i, side="right") - 1)
    j = i - BOUNDS[s]
    if s == 2:
        return film.render(K0 + j)
    if s == 1:
        j = float(np.interp(j, WARP_NEW, WARP_OLD))
    img = (title_frame, explain_frame, None, single_frame, credits_frame)[s](j)
    return to_bytes(img, i)


def _e(old: float) -> int:
    return TITLE + int(round(np.interp(old, WARP_OLD, WARP_NEW)))


BEATS = {"title": 75, "e1-colour": _e(60), "e1-grey": _e(115), "e2-input": _e(195),
         "e3-encoder": _e(330), "e3-decoder": _e(404), "e4-output": _e(475),
         "e5-gong": _e(G0 + 160), "e5-carry": _e(G0 + 245), "e5-fil": _e(G0 + 390),
         "e6-move": _e(525 + GL), "e6-suns": _e(580 + GL), "triptych": TITLE + EXPLAIN + 200,
         "zoom": TITLE + EXPLAIN + TRIP + 15, "single-171": TITLE + EXPLAIN + TRIP + 150,
         "dip": TITLE + EXPLAIN + TRIP + SPAN - 4, "single-193": TITLE + EXPLAIN + TRIP + 450,
         "single-304": TITLE + EXPLAIN + TRIP + 750, "credits": int(BOUNDS[4]) + 75}


if __name__ == "__main__":
    started = time.time()
    prepare()
    n = int(BOUNDS[-1])
    print(f"prepared in {time.time() - started:.0f} s; {n} frames ({n / FPS:.1f} s); "
          f"triptych k {K0}..{K0 + TRIP - 1}, single k {K0 + TRIP}..{K0 + TRIP + SINGLE - 1}",
          flush=True)
    params = {"day": str(DAY), "sample": args.sample, "k0": K0, "frames": n,
              "band": args.band, "explain_warp": [WARP_OLD, WARP_NEW],
              "filament_example": GONG_SAMPLE,
              "sections": {"title": TITLE, "explain": EXPLAIN, "triptych": TRIP,
                           "single": SINGLE, "credits": CREDITS},
              "single_order": SINGLE_ORDER, "tones": film.TONES,
              "tones_from": str(args.tones_from), "store": args.store, "crf": args.crf,
              "clock": CLOCK}
    with Studio("rotation").run(f"reel-{args.name}", params=params, seed=0) as run:
        run.ledger.record("model", kind="selection",
                          note=f"runs/unet_7ch_scratch on {args.sample} (fp32, CPU): real "
                               "input planes, six most varied maps per stage, probabilities")
        run.ledger.record("filament-example", kind="selection",
                          note=f"MAGFiLO training image {GONG_SAMPLE}: the GONG H-alpha JPEG "
                               "masked to the disk (NSO's overlays lie outside it), each "
                               "annotator's polygons on it; the paired AIA 304 frame from "
                               "magfilo_v1 with the polygons as stored (corrected onto AIA); "
                               "the ensemble's stored daily prediction for the filament tile")
        run.ledger.record("triptych", kind="selection",
                          note="film.render (JSOC synoptic stacks), the cycle25 film's tones")
        run.ledger.record("single", kind="selection",
                          note="hires.Hires: Helioviewer 4096 px JP2s, QUALITY-excluded or "
                               "missing frames filled from neighbours")
        run.ledger.record("outlines", kind="addition",
                          note="daily model predictions carried by differential rotation")
        if args.stills:
            with ProcessPoolExecutor(min(args.workers, len(BEATS))) as pool:
                raws = list(pool.map(frame, BEATS.values()))
            sheet = []
            for (name, i), raw in zip(BEATS.items(), raws):
                im = Image.fromarray(np.frombuffer(raw, np.uint8).reshape(H, W, 3))
                im.save(run.path(f"beat-{i:04d}-{name}.png"))
                sheet.append(np.asarray(im.resize((960, 540), Image.LANCZOS)) / 255)
            review.contact_sheet(sheet, list(BEATS), columns=4).save(run.path("beats.png"))
        else:
            out = run.path(f"{args.name}.mp4")
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f",
                   "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i",
                   "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            t0 = time.time()
            with ProcessPoolExecutor(args.workers) as pool:  # forked after prepare()
                for done, raw in enumerate(pool.map(frame, range(n), chunksize=2), 1):
                    proc.stdin.write(raw)
                    if done % 300 == 0:
                        print(f"{done}/{n} frames, {time.time() - t0:.0f} s", flush=True)
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg failed")
            hd = run.path(f"{args.name}-1080p.mp4")
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i",
                            str(out), "-vf", "scale=1920:1080:flags=lanczos", "-c:v",
                            "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(hd)], check=True)
            print(out, hd, f"{n / FPS:.1f} s", flush=True)
