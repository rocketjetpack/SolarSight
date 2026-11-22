"""Darkest Pass: per-pixel minimum of 193 Å over a window of daily frames, no derotation.

Usage: .venv/bin/python art/_studies/letter-study/sketch.py <step>
Steps are the sketch iterations, logged in journal.md.
"""

import sys

import numpy as np
import pandas as pd
from sunpy.coordinates.sun import carrington_rotation_time

from solarsight.art import color, review, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio

WL = 193
archive = SolarArchive()
studio = Studio("letter-study", source_root="art/_studies", output_root="outputs/art/_studies")

# Provisional two-ink ramp: cool iron-black -> warm pale grey. Paper is warmer and lighter.
INK = ["#141019", (0.42, 0.025, 300), (0.80, 0.02, 80), "#ece4d4"]
PAPER = np.array(color.hex_to_rgb("#f5f0e6"), dtype=np.float32)


def cr_start(n: int) -> pd.Timestamp:
    return pd.Timestamp(carrington_rotation_time(n).to_datetime()).tz_localize("UTC")


def window_ids(start: pd.Timestamp, days: float) -> list[str]:
    s = archive.samples
    t = pd.to_datetime(s["time"])
    ok = (t >= start) & (t < start + pd.Timedelta(days=days)) & s[f"available_{WL}"].astype(bool)
    return s.loc[ok].sort_values("time")["sample_id"].tolist()


def min_stack(ids: list[str], size: int, source: str = "cache"):
    """Running per-pixel minimum. Returns (minimum, argmin index, frames used, first frame)."""
    lo = arg = first = None
    for k, sid in enumerate(ids):
        f = archive.frame(sid, WL, size=size, source=source)
        if lo is None:
            lo, arg, first = f.data.copy(), np.zeros(f.shape, np.int16), f
        else:
            darker = f.data < lo
            lo[darker] = f.data[darker]
            arg[darker] = k
    return lo, arg, first


def render(lo: np.ndarray, frame, limits, ramp, paper=PAPER, edge: float = 1.0):
    toned = tone.percentile_clip(lo, limits=limits)
    rgb = color.apply_ramp(toned.image, ramp)
    disk = frame.on_disk(edge)
    rgb[~disk] = paper
    return rgb, toned


def step_rotations():
    """Iteration 1: every Carrington rotation 2119-2171, full 27.3-day window, 256 px."""
    ramp = color.ramp(INK, 1024)
    rep = color.lightness_report(ramp)
    with studio.run("rotations-all", params={"window": "1 CR", "size": 256, "ink": str(INK)}) as run:
        stacks, labels = [], []
        for n in range(2119, 2172):
            ids = window_ids(cr_start(n), (cr_start(n + 1) - cr_start(n)).total_seconds() / 86400)
            lo, _, f = min_stack(ids, 256)
            stacks.append((n, lo, f, len(ids)))
        disk = stacks[0][2].on_disk(0.98)
        allv = np.concatenate([s[1][disk] for s in stacks])
        pct = np.percentile(allv, [0.5, 1, 5, 25, 50, 75, 95, 99, 99.5])
        run.note(f"min-stack on-disk percentiles (0.5..99.5): {np.round(pct, 3).tolist()}")
        run.note(f"ramp lightness report: {rep}")
        limits = (float(pct[0]), float(pct[-1]))
        images = []
        for n, lo, f, k in stacks:
            images.append(render(lo, f, limits, ramp)[0])
            labels.append(f"CR{n} {str(f.time)[:10]} n={k}")
        review.contact_sheet(images, labels, columns=8).save(run.path("rotations.png"))
        run.ledger.record("minimum over window", window="one Carrington rotation", size=256)
        run.ledger.record("percentile_clip", limits=limits, note="shared by all rotations")


def step_windows(cr: int, size: int = 512):
    """Iteration 2: window length sweep (one variable) on one rotation."""
    ramp = color.ramp(INK, 1024)
    with studio.run(f"windows-cr{cr}", params={"cr": cr, "size": size}) as run:
        start = cr_start(cr)
        imgs, labels = [], []
        first = pd.Timestamp(archive.row(window_ids(start, 2)[0])["time"])
        for days in (1, 5, 9, 14, 27.3):
            ids = window_ids(first, days)
            lo, _, f = min_stack(ids, size)
            imgs.append((lo, f, days, len(ids)))
        disk = imgs[-1][1].on_disk(0.98)
        limits = tuple(float(v) for v in np.percentile(imgs[-1][0][disk], [0.5, 99.5]))
        out = []
        for lo, f, days, k in imgs:
            rgb, _ = render(lo, f, limits, ramp)
            out.append(rgb)
            labels.append(f"{days} d from {str(start)[:10]}, n={k}")
        review.contact_sheet(out, labels, columns=3).save(run.path("windows.png"))
        run.note(f"limits {limits}")


HALF = 27.2753 / 2  # days: the Sun carries a feature from east limb to west limb


def step_tied():
    """Iteration 3: the four densest half-rotation windows (13 frames each, a tie)."""
    ramp = color.ramp(INK, 1024)
    starts = ["2012-07-13 23:59:55.84", "2013-10-21 00:00:06.84",
              "2015-05-24 23:59:59.34", "2015-08-21 23:59:53.84"]
    with studio.run("densest-half-rotations", params={"days": HALF, "starts": starts}) as run:
        res = []
        for st in starts:
            ids = window_ids(pd.Timestamp(st, tz="UTC"), HALF)
            lo, _, f = min_stack(ids, 512)
            res.append((lo, f, st, ids))
        disk = res[0][1].on_disk(0.98)
        limits = tuple(float(v) for v in np.percentile(
            np.concatenate([r[0][disk] for r in res]), [0.5, 99.5]))
        imgs = [render(lo, f, limits, ramp)[0] for lo, f, _, _ in res]
        labels = [f"{st[:10]} +13.6 d n={len(ids)}" for _, _, st, ids in res]
        review.contact_sheet(imgs, labels, columns=2).save(run.path("tied.png"))
        run.note(f"limits {limits}")
        for _, _, st, ids in res:
            run.note(f"{st}: {ids}")


CHOSEN = "2015-08-21 23:59:53.84"  # one of four tied densest half-rotations; picked by eye


def step_tone():
    """Iteration 4: dark end of the ramp (rows) x gamma (columns), chosen window, 512 px."""
    inks = {"L.18": INK, "L.11": [(0.11, 0.03, 290), (0.40, 0.03, 300), (0.80, 0.02, 80), "#ece4d4"]}
    gammas = (0.8, 1.0, 1.3)
    with studio.run("tone-sweep", params={"inks": str(inks), "gammas": gammas}) as run:
        ids = window_ids(pd.Timestamp(CHOSEN, tz="UTC"), HALF)
        lo, _, f = min_stack(ids, 512)
        disk = f.on_disk(0.98)
        limits = tuple(float(v) for v in np.percentile(lo[disk], [0.5, 99.5]))
        imgs, labels = [], []
        for name, anchors in inks.items():
            ramp = color.ramp(anchors, 1024)
            run.note(f"{name}: {color.lightness_report(ramp)}")
            for g in gammas:
                x = tone.percentile_clip(lo, limits=limits).then(tone.gamma, g=g).image
                rgb = color.apply_ramp(x, ramp)
                rgb[~f.on_disk()] = PAPER
                imgs.append(rgb)
                labels.append(f"ink {name} gamma {g}")
        review.contact_sheet(imgs, labels, columns=3).save(run.path("tone.png"))
        run.note(f"limits {limits}; crushed low {(lo[disk] <= limits[0]).mean():.4f}, "
                 f"high {(lo[disk] >= limits[1]).mean():.4f}")


INK11 = [(0.11, 0.03, 290), (0.40, 0.03, 300), (0.80, 0.02, 80), "#ece4d4"]


def step_upper():
    """Iteration 5: upper limit (where the ramp reaches its lightest), L.11 ink, gamma 1."""
    uppers = (0.17, 0.0, -0.15)
    ramp = color.ramp(INK11, 1024)
    with studio.run("upper-limit", params={"uppers": uppers, "lower": -0.9}) as run:
        ids = window_ids(pd.Timestamp(CHOSEN, tz="UTC"), HALF)
        lo, _, f = min_stack(ids, 512)
        disk = f.on_disk(0.98)
        imgs, labels = [], []
        for hi in uppers:
            x = tone.percentile_clip(lo, limits=(-0.9, hi)).image
            rgb = color.apply_ramp(x, ramp)
            rgb[~f.on_disk()] = PAPER
            imgs.append(rgb)
            frac = float((lo[disk] >= hi).mean())
            labels.append(f"limits -0.9..{hi}  at top {frac:.1%}")
            run.note(f"upper {hi}: fraction of disk at or above {frac:.4f}; below -0.9 "
                     f"{float((lo[disk] <= -0.9).mean()):.4f}")
        review.contact_sheet(imgs, labels, columns=3).save(run.path("upper.png"))


def native_min_stack(ids: list[str], size: int, run=None):
    """Minimum over native 4096 px frames, each area-averaged to ``size`` first."""
    import cv2

    lo = arg = None
    for k, sid in enumerate(ids):
        f = archive.frame(sid, WL, size=4096)  # native JP2, float registration
        if run is not None:
            run.data_from(f)
        d = cv2.resize(f.data, (size, size), interpolation=cv2.INTER_AREA)
        if lo is None:
            lo, arg = d.copy(), np.zeros(d.shape, np.int16)
        else:
            darker = d < lo
            lo[darker] = d[darker]
            arg[darker] = k
    return lo, arg


def compose(lo, *, limits, ink, page=(2550, 3300), centre_y=0.45, paper=PAPER, gamma_g=1.0):
    """Tone, colour and place the disk on the page; returns (page rgb, page disk mask)."""
    S = lo.shape[0]
    c, R = (S - 1) / 2, 0.390625 * S
    yy, xx = np.mgrid[0:S, 0:S]
    r = np.hypot(xx - c, yy - c)
    alpha = np.clip(R - r + 0.5, 0, 1)[..., None]  # 1 px anti-aliased limb
    x = tone.percentile_clip(lo, limits=limits)
    if gamma_g != 1.0:
        x = x.then(tone.gamma, g=gamma_g)
    rgb = color.apply_ramp(x.image, color.ramp(ink, 4096))
    disk_rgb = rgb * alpha + paper * (1 - alpha)
    W, H = page
    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = paper
    cy = int(round(H * centre_y)) - S // 2
    cx = (W - S) // 2
    canvas[cy:cy + S, cx:cx + S] = disk_rgb
    mask = np.zeros((H, W), bool)
    mask[cy:cy + S, cx:cx + S] = r <= 0.97 * R
    return canvas, mask, x, (cx, cy)


def step_print(name="print", limits=(-0.9, 0.0), ink=None, disk_in=6.5, centre_y=0.45,
               gamma_g=1.0, tiff=False, title="Darkest Pass", statement=""):
    """Full-size letter render from native frames."""
    from solarsight.art import export

    ink = ink or INK11
    spec = export.PrintSpec(8.5, 11, "in", dpi=300)
    R_px = disk_in * spec.dpi / 2
    S = int(round(R_px / 0.390625))
    params = {"window_start": CHOSEN, "days": HALF, "limits": limits, "ink": str(ink),
              "disk_in": disk_in, "size": S, "centre_y": centre_y, "gamma": gamma_g,
              "spec": spec.describe()}
    with studio.run(name, params=params, seed=1) as run:
        ids = window_ids(pd.Timestamp(CHOSEN, tz="UTC"), HALF)
        run.ledger.record("window", kind="selection", start=CHOSEN, days=HALF, frames=len(ids),
                          note="one of four tied densest half-rotations (13 frames) in the "
                               "archive; chosen among the four by eye for legible stamping")
        run.ledger.record("frames", kind="selection", wavelength=WL, sample_ids=ids,
                          note="every available 193 A frame in the window; none dropped")
        lo, arg = native_min_stack(ids, S, run)
        run.ledger.record("native decode + float registration", source="Helioviewer JP2 4096 px",
                          unit="relative_log")
        run.ledger.record("area resample", size=S, note="each frame averaged to print "
                          "resolution before the minimum, so JPEG2000 noise is not selected")
        run.ledger.record("per-pixel minimum over frames", derotation="none",
                          note="no derotation: features are recorded where they were each day")
        canvas, mask, toned, origin = compose(lo, limits=limits, ink=ink, centre_y=centre_y,
                                              gamma_g=gamma_g)
        run.ledger.record_toned(toned)
        c, R = (S - 1) / 2, 0.390625 * S
        yy, xx = np.mgrid[0:S, 0:S]
        disk = np.hypot(xx - c, yy - c) <= R
        run.ledger.record("clip at top", kind="note",
                          fraction_of_disk=float((lo[disk] >= limits[1]).mean()),
                          note="pixels never darker than a typical single-day disk pixel "
                               "(relative_log 0) all take the ramp's lightest tone")
        run.ledger.record("ramp", anchors=str(ink), space="OKLab",
                          lightness=color.lightness_report(color.ramp(ink, 1024)))
        run.ledger.record("off-disk", paper="#f5f0e6", limb="1 px anti-aliased at 1.0 R_sun",
                          note="outer corona is censored in this data; left as paper")
        run.ledger.record("place", page="US letter portrait 8.5x11 in, 300 dpi",
                          disk_diameter_in=disk_in, centre_y_fraction=centre_y, origin=origin)
        run.ledger.record("dither + quantise", kind="transform", method="TPDF, export.quantize")
        np.save(run.path("minimum.npy"), lo)
        np.save(run.path("argmin.npy"), arg)
        colophon = run.colophon(title=title, mode="documentary", statement=statement)
        run.save_png("print.png", canvas, colophon=colophon)
        if tiff:
            run.save_tiff16("print.tif", canvas, colophon=colophon)
        review.review_set(canvas, run.path("review"), mask=mask)
        (run.path("colophon.txt")).write_text(colophon.to_text())
        print(run.dir)


STATEMENT = "Thirteen daily images of the Sun in extreme ultraviolet (193 Å, light from iron at about 1.5 million K), recorded by NASA's Solar Dynamics Observatory from 21 August to 3 September 2015, laid on one disk without correcting for rotation. Each point keeps only the darkest value any of the thirteen recorded there. Half a rotation is the time the Sun takes to carry a feature from one edge of its face to the other, so the corona's dark regions appear as rows of copies stepping west, one a day. Active regions, the brightest things on the disk, vanish. Pale flecks inside the dark stayed brighter than their surroundings every day the darkness passed over them. The SCSS-Net annotators outlined the southern band as a coronal hole on nearly every day they labelled, and the dark ground in the north only on some. This record keeps both and does not decide."


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "rotations":
        step_rotations()
    elif step == "windows":
        step_windows(int(sys.argv[2]))
    elif step == "tone":
        step_tone()
    elif step == "upper":
        step_upper()
    elif step == "print":
        step_print()
    elif step == "final":
        step_print("final", centre_y=0.47, tiff=True,
                   title="Darkest Pass, 21 August - 3 September 2015", statement=STATEMENT)
    elif step == "tied":
        step_tied()
