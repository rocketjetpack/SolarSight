"""Single-frame mock-ups of presentation styles for the long film, all at one moment.

1  triptych: the film's own frame (film.py's render, the unrolled strip with its history)
2  one Sun, full height, the wavelength changing with each rotation: 171 A, a 171 -> 193 A
   cross-fade, 304 A; and the 171 A frame from Helioviewer's 4096 px JP2 (downsampled) next to
   the 1024 px synoptic stack (upsampled), for sharpness
4a the triptych as the models see it: each channel in grey, each model's probability as a glow
   in its colour, a faint line at its threshold
4b a pair: the Sun at 171 A with all three outlines | the models' view alone: the three
   probability fields as light on black

Probabilities: the daily predictions (scripts/daily_inference.py) carried by differential
rotation to the frame's time and blended between the two nearest days, as the outlines are;
masked beyond 1.0 R_sun; filaments faded from 60 to 70 deg from the central meridian.

    .venv/bin/python art/rotation/mock_styles.py [time] [jp2 directory]
"""

from __future__ import annotations

import glob
import json
import sys

import cv2
import numpy as np
import pandas as pd

WHEN = sys.argv[1] if len(sys.argv) > 1 else "2024-05-10T12:00"
JP2_DIR = sys.argv[2] if len(sys.argv) > 2 else None
sys.argv = ["film.py", "--start", "2024-01-01", "--end", "2026-01-01", "--name", "mock-styles"]
sys.path.insert(0, "art/rotation")
import film  # noqa: E402
import look  # noqa: E402
import outlines as ol  # noqa: E402
from derotate import Disk  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from solarsight.art.extremes import degradation_factors  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402

H, W = look.CANVAS_H, look.CANVAS_W
GLOW_LO, GLOW_HI = 0.15, 0.9  # probability -> glow opacity (smoothstep): faint below, full above
OUT = "outputs/art/rotation/mockups"


def setup() -> None:
    film.load_stacks()
    days = pd.date_range(film.START.normalize() - pd.Timedelta(days=2),
                         film.END.normalize() + pd.Timedelta(days=2))
    for wl in film.WLS:
        film.DEG[wl] = dict(zip(days, degradation_factors(wl, [d.to_pydatetime()
                                                                for d in days])))
    film.TONES.update(film.tones())
    film.CAPTIONS = look.captions([look.VERSIONS[p] for p in film.PANELS])
    film.PREDICTIONS.extend(ol.load(film.START, film.END, field_cache="data/processed/rotation/"
                                    "fields", workers=film.args.workers))
    film.build_tape()


def text(canvas, items):
    """items: (x, y, string, size, hex, weight)."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for x, y, s, size, hexc, weight in items:
        font = ImageFont.truetype(look.font_path(weight), size)
        draw.text((x, y), s, font=font, fill=hexc)
    a = np.asarray(layer, np.float32) / 255
    return canvas * (1 - a[..., 3:4]) + a[..., :3] * a[..., 3:4]


def panel_image(wl, k, size, from_jp2=None):
    """(log intensity at `size` px, its Disk, frame time). from_jp2: a 4096 px JP2 path."""
    v, disk, used = film.log_intensity(wl, k)
    t = film.EPOCH + used * film.DT
    if from_jp2 is None:
        s = size / 1024
        big = cv2.resize(v, (size, size), interpolation=cv2.INTER_CUBIC)
        return big, Disk(size, (disk.cx + .5) * s - .5, (disk.cy + .5) * s - .5,
                         disk.radius * s), t
    from solarsight.preprocessing.decode import decode_jp2, read_embedded_fits_keywords
    from solarsight.preprocessing.intensity import bytes_to_dn_per_s

    kw = read_embedded_fits_keywords(from_jp2)
    dn = bytes_to_dn_per_s(decode_jp2(from_jp2).astype(np.float64), wl)
    small = cv2.resize(dn, (size, size), interpolation=cv2.INTER_AREA)
    s = size / 4096
    lv = np.log10(np.maximum(small, 1e-3)).astype(np.float32) - np.float32(
        np.log10(film.DEG[wl][t.normalize()]))
    r = float(kw["RSUN_OBS"]) / float(kw["CDELT1"])
    return lv, Disk(size, (float(kw["CRPIX1"]) - 1 + .5) * s - .5,
                    (float(kw["CRPIX2"]) - 1 + .5) * s - .5, r * s), t


_STORES = ol._stores("data/processed/daily_v1")


def probability(feature, t, disk):
    """The model's probability for `feature` at time t on `disk`'s grid (0 off the disk)."""
    return ol.probability(film.PREDICTIONS, _STORES, feature, t, disk)


def glow(p):
    return ol.smoothstep(GLOW_LO, GLOW_HI, p)[..., None]


def grey(v, wl, level=0.5):
    lo, hi, g = film.TONES[wl]
    x = look.shoulder((v - lo) / (hi - lo)) ** g
    return (level * x)[..., None] * look.rgb(look.UNROLL_GREY)


def threshold_line(p, feature, scale):
    thr = {"coronal_hole": 0.4, "active_region": 0.4, "filament": 0.433}[feature]
    gy, gx = np.gradient(p)
    d = (p - thr) / np.maximum(np.hypot(gx, gy), 1e-4)  # approximate distance to the contour
    return ol.stroke(d, 1.6 * scale)[..., None]


def style1(k):
    raw = film.render(k)
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32) / 255


def style2(k, mode, from_jp2=None):
    """mode: a VERSIONS name, or ('fade', a, b, x) for a cross-fade."""
    size = 2000
    top, left = (H - size) // 2, (W - size) // 2
    canvas = np.zeros((H, W, 3), np.float32)
    versions = [mode] if isinstance(mode, str) else [mode[1], mode[2]]
    weights = [1.0] if isinstance(mode, str) else [1 - mode[3], mode[3]]
    t = film.EPOCH + k * film.DT
    acc = np.zeros((size, size, 3), np.float32)
    for version, wt in zip(versions, weights):
        wl, features = look.VERSIONS[version]
        v, disk, ft = panel_image(wl, k, size, from_jp2 if wl == 171 else None)
        img = look.tone(v, wl, film.TONES[wl])
        img = look.overlay(img, ft, disk, features, film.PREDICTIONS, scale=size / 1024)
        acc += wt * img
    canvas[top:top + size, left:left + size] = acc * look.edge_fade(size, 80)[..., None]
    canvas = look.stamp(canvas, t, 64, 60)
    lead = versions[int(np.argmax(weights))]
    wl, features = look.VERSIONS[lead]
    items = [(160, H - 330, look.NAMES[features[0]], 54, look.KEY_TEXT, "regular"),
             (160, H - 260, f"SDO/AIA {wl} Å", 38, look.KEY_DIM, "regular")]
    x = 160
    for v in look.TRIPTYCH:  # where in the cycle: the current channel bright
        label = f"{look.VERSIONS[v][0]} Å"
        on = v in versions and weights[versions.index(v)] >= 0.5
        items.append((x, H - 190, label, 32, look.KEY_TEXT if on else "#4a4740", "medium"))
        x += 150
    items.append((W - 620, H - 120, "outlines: model predictions", 30, look.KEY_DIM, "regular"))
    canvas = text(canvas, items)
    # the outline colour beside the feature name
    c = look.rgb(look.PALETTES[look.PALETTE][features[0]])
    canvas[H - 300:H - 296, 100:145] = c
    return canvas


def style4a(k):
    canvas = style1(k)  # keeps the band, captions and date; the panels are redrawn
    s = look.PANEL / 1024
    for i, p in enumerate(look.TRIPTYCH):
        wl, features = look.VERSIONS[p]
        v, disk, ft = panel_image(wl, k, look.PANEL)
        img = grey(v, wl)
        for f in features:
            pr = probability(f, ft, disk)
            c = look.rgb(look.PALETTES[look.PALETTE][f])
            img = 1 - (1 - img) * (1 - 0.85 * glow(pr) * c)  # screen: light added, never dims
            img = img * (1 - 0.5 * threshold_line(pr, f, s)) + c * 0.5 * threshold_line(pr, f, s)
        canvas[look.PANEL_TOP:look.PANEL_TOP + look.PANEL,
               i * look.PANEL:(i + 1) * look.PANEL] = img * look.edge_fade()[..., None]
    return canvas


def style4b(k):
    size = 1700
    top = (H - size) // 2 + 40
    canvas = np.zeros((H, W, 3), np.float32)
    t = film.EPOCH + k * film.DT
    v, disk, ft = panel_image(171, k, size)
    left = look.overlay(look.tone(v, 171, film.TONES[171]), ft, disk, look.FEATURES,
                        film.PREDICTIONS, scale=size / 1024)
    right = np.zeros((size, size, 3), np.float32)
    r = np.hypot(*disk.coords())
    right += (np.abs(r - 1) < 1.2 / disk.radius * 2)[..., None] * 0.18  # a faint limb
    for f in look.FEATURES:
        right += 0.95 * glow(probability(f, ft, disk)) * look.rgb(look.PALETTES[look.PALETTE][f])
    x0, x1 = 160, W - 160 - size
    canvas[top:top + size, x0:x0 + size] = left * look.edge_fade(size, 70)[..., None]
    canvas[top:top + size, x1:x1 + size] = np.clip(right, 0, 1)
    canvas = look.stamp(canvas, t, 64, 60)
    canvas = text(canvas, [
        (x0, top + size + 20, "the Sun, SDO/AIA 171 Å, with the models' outlines", 34,
         look.KEY_DIM, "regular"),
        (x1, top + size + 20, "what the models see: each model's confidence, as light", 34,
         look.KEY_DIM, "regular")])
    return canvas


def save(img, name):
    im = Image.fromarray(np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8))
    im.save(f"{OUT}/{name}-4k.png")
    im.resize((1920, 1080), Image.LANCZOS).save(f"{OUT}/{name}-1080p.png")
    return f"{OUT}/{name}-1080p.png"


if __name__ == "__main__":
    when = pd.Timestamp(WHEN, tz="UTC")
    k = int(round((when - film.EPOCH) / film.DT))
    with Studio("rotation").run("mock-styles", params={"time": str(when), "k": k,
                                                        "glow": [GLOW_LO, GLOW_HI]}) as run:
        setup()
        tag = f"{when:%Y-%m-%d}"
        print(save(style1(k), f"style1-triptych-{tag}"))
        print(save(style2(k, "ar-171"), f"style2-171-{tag}"))
        print(save(style2(k, ("fade", "ar-171", "ch-193", 0.5)), f"style2-fade-171-193-{tag}"))
        print(save(style2(k, "fil-304"), f"style2-304-{tag}"))
        if JP2_DIR:
            jp2 = sorted(glob.glob(f"{JP2_DIR}/*AIA_171.jp2"))[0]
            a = style2(k, "ar-171")
            b = style2(k, "ar-171", from_jp2=jp2)
            print(save(b, f"style2-171-from4096-{tag}"))
            y0, x0 = 700, 1500  # 1:1 crops, the same place, 1024 px upsampled vs 4096 averaged
            crop = np.concatenate([a[y0:y0 + 600, x0:x0 + 800], np.full((600, 8, 3), .15),
                                   b[y0:y0 + 600, x0:x0 + 800]], axis=1)
            Image.fromarray(np.rint(crop * 255).astype(np.uint8)).save(
                f"{OUT}/style2-sharpness-1024up-vs-4096-{tag}.png")
        print(save(style4a(k), f"style4a-glow-triptych-{tag}"))
        print(save(style4b(k), f"style4b-pair-{tag}"))
        run.ledger.record("mock", kind="note", note="presentation styles, one frame each; "
                          "probabilities carried by rotation and blended between days")
        run.note(json.dumps({"k": k, "tones": film.TONES}))
