"""A short film (~83 s, 4K, 30 fps): a title; what the network is given and what it does, on
one day; the long film's two panels (active regions on 171 A | coronal holes on 193 A) from
that day; the single Sun at 4K sweeping 171 -> 193 A, each with its feature's outlines;
credits. One clock throughout (the long film's): the model's day is the panels' first frame,
and the single Sun continues where the panels stop.

Model section (``explain.capture_day``): the coronal-hole / active-region U-Net's real input
planes, the six most varied feature maps of each encoder and decoder stage (nearest-neighbour
enlarged, so each stage's resolution shows), and its two probability maps, outlined at their
thresholds (0.40). These become the panels' first frame: each map, resampled to its panel,
moves into place, and the Suns fade in under the outlines.

Until 2026-12-06 the reel also showed a filament network (what it learned from: GONG H-alpha
outlines carried onto AIA 304) and a 304 A pass; that model was removed (git history at
640dbc0).

    .venv/bin/python art/rotation/reel.py --tones-from <long film run>/run.json [--stills]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--day", default="2024-05-08", help="the model's day = the panels' start")
ap.add_argument("--sample", default="daily_2024_05_08", help="daily-cache sample of that day")
ap.add_argument("--tones-from", type=Path, required=True, help="the long film's run.json")
ap.add_argument("--store", default="/mnt/ceph/users/kmclennan/solarsight/raw/helioviewer_4096")
ap.add_argument("--name", default="reel")
ap.add_argument("--workers", type=int, default=24)
ap.add_argument("--crf", type=int, default=16)
ap.add_argument("--stills", action="store_true", help="one still per beat, no film")
ap.add_argument("--band", action="store_true", help="keep the unrolled strip on the panels")
args = ap.parse_args()

FPS = 30
# the model section is choreographed on a 600-frame timeline and played slower, beat by beat:
# channels 7 s, stacking 4.5 s, encoder 9 s, decoder 5 s, outputs 6 s, into the panels 6 s
WARP_OLD = [0, 120, 200, 345, 405, 480, 600]
WARP_NEW = [0, 210, 345, 615, 765, 945, 1125]
SINGLE_ORDER = ("ar-171", "ch-193")
SPAN = 300  # single Sun: frames per channel
TITLE, EXPLAIN, TRIP, SINGLE, CREDITS = 150, WARP_NEW[-1], 450, SPAN * len(SINGLE_ORDER), 150
ROOT = Path("data/processed/rotation/30fps-30s")
CLOCK = json.loads((ROOT / "clock.json").read_text())
EPOCH, DT = pd.Timestamp(CLOCK["epoch"]), pd.Timedelta(minutes=CLOCK["dt_minutes"])
DAY = pd.Timestamp(args.day, tz="UTC")
K0 = int(np.ceil((DAY - EPOCH) / DT))
K_END = K0 + TRIP + SINGLE + 1
END_DAY = (EPOCH + K_END * DT).normalize() + pd.Timedelta(days=1)

sys.path.insert(0, "art/rotation")
import explain  # noqa: E402
import film  # noqa: E402
import look  # noqa: E402
import outlines as ol  # noqa: E402
from derotate import Disk  # noqa: E402
from hires import Hires  # noqa: E402

from solarsight.art import animate, color, review  # noqa: E402
from solarsight.art.export import quantize  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402
from solarsight.preprocessing.geometry import radius_grid  # noqa: E402

H, W = look.CANVAS_H, look.CANVAS_W
SIZE = 2000  # the single Sun's panel
S_TOP, S_LEFT = (H - SIZE) // 2, (W - SIZE) // 2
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
OUT_POS = {"coronal_hole": (3590, 470, 360), "active_region": (3590, 1000, 360)}
SKIPS = [("stem", "decoder4"), ("layer1", "decoder3"), ("layer2", "decoder2"),
         ("layer3", "decoder1")]
STAGES = ("stem", "layer1", "layer2", "layer3", "layer4", "decoder1", "decoder2", "decoder3",
          "decoder4", "decoder5")
APPEAR = {s: 200 + 30 * i for i, s in enumerate(STAGES[:5])} | {
    s: 350 + 14 * i for i, s in enumerate(STAGES[5:])}
DECK_ORDER = (171, 193, 211, 304, 335, 94, 131)  # input deck, front to back (then mu)
FEATURE_PANEL = {"active_region": "ar-171", "coronal_hole": "ch-193"}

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


def to_float(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32) / 255


def to_bytes(img: np.ndarray, seed: int) -> bytes:
    return quantize(img, 8, seed=seed, noise="rpdf").tobytes()  # dither, moving like grain


def line(canvas, a, b, alpha, width=3):
    """An anti-aliased line, blended only inside its bounding box (the canvas is 4K)."""
    if alpha > 0:
        (ax, ay), (bx, by) = (tuple(int(v) for v in a), tuple(int(v) for v in b))
        pad = width + 2
        x0, y0 = max(min(ax, bx) - pad, 0), max(min(ay, by) - pad, 0)
        x1, y1 = min(max(ax, bx) + pad + 1, canvas.shape[1]), min(max(ay, by) + pad + 1,
                                                                    canvas.shape[0])
        if x0 >= x1 or y0 >= y1:
            return
        layer = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.line(layer, (ax - x0, ay - y0), (bx - x0, by - y0), 1.0, width, cv2.LINE_AA)
        m = layer[..., None] * alpha
        box = canvas[y0:y1, x0:x1]
        box[:] = box * (1 - m) + np.asarray(LINE, np.float32) * m


def out_tile(p: np.ndarray, on: np.ndarray, feature: str, thr: float, width: float):
    """An output tile: (glow over a faint disk, framed; its contour at thr; outline colour)."""
    size = OUT_POS[feature][2]
    disk = DISK_GREY * on[..., None] * (p < look.GLOW[0])[..., None]
    g = cv2.resize(look.glow(p, feature) + disk, (size, size), interpolation=cv2.INTER_AREA)
    g[:2], g[-2:], g[:, :2], g[:, -2:] = LINE, LINE, LINE, LINE
    c = cv2.resize(look.contour(p, thr, width), (size, size),
                   interpolation=cv2.INTER_AREA)[..., None]
    return g, c, look.rgb(look.PALETTES[look.PALETTE][feature])


# -- precomputation (parent) ---------------------------------------------------------------
def prepare() -> None:
    film.setup(str(DAY.date()), str(END_DAY.date()), tape_start="2024-01-01", band=args.band,
               tones_from=args.tones_from, workers=args.workers)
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
    stores = ol.load_stores("data/processed/daily_v1")
    # the same predictions on the panels at their first frame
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
        P["panel"][f] = (look.glow(prob, f) + DISK_GREY * on_big * (prob < look.GLOW[0])[..., None],
                         lines_only, mask)
    P["first"] = to_float(film.render(K0))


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
    # 4, 5: the outputs, then onto the panels
    if f >= 405:
        move = ss(480, 540, f)
        swap = ss(480, 492, f)
        glow_a = 1 - 0.75 * ss(545, 575, f)
        for feat in ("active_region", "coronal_hole"):
            g, c, rgb = P["out_raw"][feat]
            a, ca = ss(405, 430, f), ss(445, 470, f)
            if a <= 0:
                continue
            ox, oy, osz = OUT_POS[feat]
            px = look.panel_left(film.PANELS.index(FEATURE_PANEL[feat])) + look.PANEL / 2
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
            if f < 500:
                name = look.NAMES[feat]
                put(canvas, text(name, 34, "#c9c3b6"), ox, oy + osz / 2 + 40,
                    a * (1 - ss(480, 495, f)))
    # the Suns fade in under the outlines: the panels' first frame
    b = ss(555, 599, f)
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
    version = SINGLE_ORDER[min(j // SPAN, len(SINGLE_ORDER) - 1)]
    img, alpha, t = sun(version, k)
    # a dip to black at each change of channel
    dip = min(ss(0, 12, abs(j - m * SPAN)) for m in range(1, len(SINGLE_ORDER)))
    out = 1 - ss(SINGLE - 40, SINGLE - 2, j)
    zoom = ss(0, 30, j)
    canvas = np.zeros((H, W, 3), np.float32)
    if zoom < 1:  # from the first channel's panel to the single Sun
        canvas = to_float(film.render(k)) * (1 - zoom)
        size = int(round(lerp(look.PANEL, SIZE, zoom)))
        x0 = look.panel_left(film.PANELS.index(SINGLE_ORDER[0])) + look.PANEL / 2
        x = lerp(x0, W / 2, zoom)
        y = lerp(look.PANEL_TOP + look.PANEL / 2, H / 2, zoom)
        rgba = np.dstack([img, alpha])
        put(canvas, cv2.resize(rgba, (size, size), interpolation=cv2.INTER_AREA), x, y,
            ss(0, 6, j))
        stamped = look.stamp(canvas, t, look.DATE_SIZE, look.TIMELINE_DATE_TOP)  # as panels
        canvas = canvas * (1 - zoom) + stamped * zoom
    else:
        canvas[S_TOP:S_TOP + SIZE, S_LEFT:S_LEFT + SIZE] = img * (alpha * dip)[..., None]
        look.stamp(canvas, t, look.DATE_SIZE, look.TIMELINE_DATE_TOP, inplace=True)
    cap = ss(15, 35, j) * dip
    for patch, x, y, anchor in single_text(version):
        put(canvas, patch, x, y, cap, anchor)
    sw = look.rgb(look.PALETTES[look.PALETTE][look.VERSIONS[version][1][0]])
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
         "e5-move": _e(525), "e5-suns": _e(580), "panels": TITLE + EXPLAIN + 200,
         "zoom": TITLE + EXPLAIN + TRIP + 15, "single-171": TITLE + EXPLAIN + TRIP + 150,
         "dip": TITLE + EXPLAIN + TRIP + SPAN - 4, "single-193": TITLE + EXPLAIN + TRIP + 450,
         "credits": int(BOUNDS[4]) + 75}


if __name__ == "__main__":
    started = time.time()
    prepare()
    n = int(BOUNDS[-1])
    print(f"prepared in {time.time() - started:.0f} s; {n} frames ({n / FPS:.1f} s); "
          f"panels k {K0}..{K0 + TRIP - 1}, single k {K0 + TRIP}..{K0 + TRIP + SINGLE - 1}",
          flush=True)
    params = {"day": str(DAY), "sample": args.sample, "k0": K0, "frames": n,
              "band": args.band, "explain_warp": [WARP_OLD, WARP_NEW],
              "sections": {"title": TITLE, "explain": EXPLAIN, "panels": TRIP,
                           "single": SINGLE, "credits": CREDITS},
              "single_order": SINGLE_ORDER, "tones": film.TONES,
              "tones_from": str(args.tones_from), "store": args.store, "crf": args.crf,
              "clock": CLOCK}
    with Studio("rotation").run(f"reel-{args.name}", params=params, seed=0) as run:
        run.ledger.record("model", kind="selection",
                          note=f"runs/unet_7ch_scratch on {args.sample} (fp32, CPU): real "
                               "input planes, six most varied maps per stage, probabilities")
        run.ledger.record("panels", kind="selection",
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
            t0 = time.time()
            with animate.RawEncoder(out, W, H, fps=FPS, crf=args.crf) as film_out:
                with ProcessPoolExecutor(args.workers) as pool:  # forked after prepare()
                    for done, raw in enumerate(animate.ordered_map(
                            pool, frame, range(n), ahead=2 * args.workers), 1):
                        film_out.write(raw)
                        if done % 300 == 0:
                            print(f"{done}/{n} frames, {time.time() - t0:.0f} s", flush=True)
            hd = animate.transcode(out, run.path(f"{args.name}-1080p.mp4"))
            print(out, hd, f"{n / FPS:.1f} s", flush=True)
