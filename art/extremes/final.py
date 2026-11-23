"""Extremes: full-size renders of the variations (native 4096 px frames area-averaged to
2560 px, so the disk is 2000 px: 6.67 in at 300 dpi, Darkest Pass's size).

    .venv/bin/python art/extremes/final.py <variant> [<variant> ...]
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "art/extremes")
from render import (  # noqa: E402
    DP_INK,
    EARLY,
    LATE,
    NIGHT,
    PAPER,
    brightest,
    darkest,
    darkest_when,
    quiet_level,
)
from sketch import floor_level  # noqa: E402
from stack import load  # noqa: E402

from solarsight.art import color, review  # noqa: E402
from solarsight.art.export import PrintSpec  # noqa: E402
from solarsight.art.sources import SolarArchive  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402
from solarsight.preprocessing.geometry import radius_grid  # noqa: E402

PRUSSIAN, SEPIA = "#1f4e6b", "#6b4a2b"
LETTER = PrintSpec(8.5, 11, "in", dpi=300)

VARIANTS = {
    "darkest-pass": dict(stack="dp-193-n2560", mode="darkest", upper=0.0,
                         title="Darkest Pass, 21 August - 3 September 2015 (corrected)"),
    "darkest-pass-light": dict(stack="dp-193-n2560", mode="darkest", upper=0.0, gamma=0.8,
                               title="Darkest Pass, 21 August - 3 September 2015 (corrected, "
                                     "lighter tone)"),
    "darkest-pass-may": dict(stack="dp-193-2015may-n2560", mode="darkest", upper=-0.1,
                             title="Darkest Pass, 25 May - 7 June 2015"),
    "darkest-pass-171": dict(stack="dp-171-n2560", mode="darkest", upper=0.0,
                             title="Darkest Pass, 171 Å, 21 August - 3 September 2015"),
    "darkest-when-may": dict(stack="dp-193-2015may-n2560", mode="darkest_when", upper=-0.1,
                             fade_power=1.0, title="Darkest When, 25 May - 7 June 2015"),
    "darkest-when": dict(stack="dp-193-n2560", mode="darkest_when", upper=0.0, fade_power=1.0,
                         title="Darkest When, 21 August - 3 September 2015"),
    "brightest-pass-335": dict(fade_power=0.8, stack="bp-335-n2560", mode="brightest",
                               title="Brightest Pass, 335 Å, 21 August - 3 September 2015"),
    "brightest-pass-211": dict(fade_power=0.8, stack="bp-211-n2560", mode="brightest",
                               title="Brightest Pass, 211 Å, 21 August - 3 September 2015"),
    "brightest-pass-94": dict(fade_power=0.8, stack="bp-94-n2560", mode="brightest",
                              title="Brightest Pass, 94 Å, 21 August - 3 September 2015"),
    "when-335": dict(stack="when-335-n2560", mode="brightest", square=True, chroma=0.75,
                     title="When, 335 Å, 2012-2015 (corrected)"),
    "when-211": dict(stack="when-211-n2560", mode="brightest", square=True, chroma=0.75,
                     title="When, 211 Å, 2012-2015"),
    "when-335-native": dict(stack="when-335-n4096", mode="brightest", square=True, chroma=0.9,
                            date_sigma=10.0, title="When, 335 Å, 2012-2015 (corrected)"),
    "when-211-native": dict(stack="when-211-n4096", mode="brightest", square=True, chroma=0.9,
                            date_sigma=10.0, title="When, 211 Å, 2012-2015"),
    "when-335-native-fade": dict(stack="when-335-n4096", mode="brightest", square=True,
                                 chroma=1.0, fade_power=1.0, date_sigma=10.0,
                                 crops="outputs/art/extremes/20261123-015712-when-335-native/"
                                       "review/review.json",
                                 title="When, 335 Å, 2012-2015 (corrected)"),
    "when-211-native-fade": dict(stack="when-211-n4096", mode="brightest", square=True,
                                 chroma=1.0, fade_power=1.0, date_sigma=10.0,
                                 crops="outputs/art/extremes/20261123-015823-when-211-native/"
                                       "review/review.json",
                                 title="When, 211 Å, 2012-2015"),
    "when-335-smooth": dict(stack="when-335-n2560", mode="brightest", square=True, chroma=1.0,
                            date_sigma=6.0, title="When, 335 Å, 2012-2015 (corrected)"),
    "when-211-smooth": dict(stack="when-211-n2560", mode="brightest", square=True, chroma=1.0,
                            date_sigma=6.0, title="When, 211 Å, 2012-2015"),
}


def place(disk_rgb: np.ndarray, ground, spec: PrintSpec, centre_y: float = 0.47):
    W, H = spec.pixels
    S = disk_rgb.shape[0]
    page = np.empty((H, W, 3), np.float32)
    page[:] = ground
    cy, cx = int(round(H * centre_y)) - S // 2, (W - S) // 2
    y0, x0 = max(cy, 0), max(cx, 0)
    sy, sx = y0 - cy, x0 - cx
    h, w = min(S - sy, H - y0), min(S - sx, W - x0)
    page[y0:y0 + h, x0:x0 + w] = disk_rgb[sy:sy + h, sx:sx + w]
    mask = np.zeros((H, W), bool)
    mask[y0:y0 + h, x0:x0 + w] = (radius_grid(S) <= 0.97)[sy:sy + h, sx:sx + w]
    return page, mask, (x0, y0)


def render(variant: str):
    v = VARIANTS[variant]
    s = load(v["stack"])
    cfg = s["config"]
    wl, S = cfg["wavelength"], s["value"].shape[0]
    disk = radius_grid(S) <= 0.98
    archive = SolarArchive(cfg["cache"])
    with Studio("extremes").run(variant, params={**v, "config": cfg}, seed=0) as run:
        for sid in s["ids"]:
            run.data(str(sid), wavelength=wl, source="native JP2 (Helioviewer)")
        run.ledger.record("frames", kind="selection", wavelength=wl, frames=len(s["ids"]),
                          first=str(s["times"][0]), last=str(s["times"][-1]),
                          note="every available frame in the window; QC-failed frames are "
                               "not available; nothing before Feb 2011 (early byte scaling)")
        run.ledger.record("unit", kind="transform", unit=cfg["unit"],
                          note="log10 DN/s over the aiapy V10 degradation factor of each "
                               "frame's date: a pixel's extreme is its own brightness, not "
                               "relative to that day's disk median")
        run.ledger.record("area-average", kind="transform", size=S,
                          note="each 4096 px frame averaged to the output grid before the "
                               "extreme, so compression noise is not what gets selected")
        run.ledger.record(f"per-pixel {cfg['kind']}imum", kind="transform", derotation="none",
                          note="features recorded where they were each day")
        clipped = float(s["censored"][disk].mean())
        if v["mode"] in ("darkest", "darkest_when"):
            lo = floor_level(s, archive, wl)
            hi = quiet_level(s, archive, wl) + v.get("upper", 0.0)
            run.ledger.record("clipped (floor)", kind="note", fraction_of_disk=clipped,
                              note="minimum is Helioviewer's byte 0: at or below the floor; "
                                   "printed at the darkest ink; its day is unknown")
            run.ledger.record("tone", kind="transform", lo=lo, hi=hi,
                              note="lo = the clip floor (darkest ink = as dark as the data "
                                   "records); hi = the window's median disk brightness "
                                   f"{v.get('upper', 0.0):+.2f} dex (lightest ink)")
            if v["mode"] == "darkest":
                rgb = darkest(s, lo, hi, gamma=v.get("gamma", 1.0))
                run.ledger.record("ramp", anchors=str(DP_INK), space="OKLab",
                                  note="Darkest Pass's two-ink ramp")
            else:
                rgb = darkest_when(s, lo, hi, early=PRUSSIAN, late=SEPIA, chroma_gain=1.2,
                                   fade_power=v.get("fade_power", 0.6),
                                   gamma=v.get("gamma", 1.0))
                run.ledger.record("colour by day", kind="transform", early=PRUSSIAN,
                                  late=SEPIA, chroma_gain=1.2,
                                  note="hue = day of the minimum within the window (first "
                                       "day prussian, last sepia), strongest in mid-tones; "
                                       "clipped pixels uncoloured")
            ground = np.asarray(color.hex_to_rgb(PAPER), np.float32)
        else:
            vals = np.where(s["censored"], np.nan, s["value"])
            lo, hi = (float(x) for x in np.nanpercentile(vals[disk], [0.1, 99.8]))
            run.ledger.record("clipped (ceiling)", kind="note", fraction_of_disk=clipped,
                              note="maximum is Helioviewer's byte 255: at or above the "
                                   "ceiling; printed at its bound (at least this bright), "
                                   "uncoloured (its date is unknown)")
            run.ledger.record("tone", kind="transform", lo=lo, hi=hi,
                              note="0.1 and 99.8 percentiles of the unclipped maxima on the "
                                   "disk, gamma 1/1.1 (When's)")
            rgb = brightest(s, lo, hi, chroma_gain=v.get("chroma", 1.0),
                            fade_power=v.get("fade_power", 0.35),
                            date_sigma=v.get("date_sigma", 0.0))
            if v.get("date_sigma"):
                run.ledger.record("date smoothing", kind="transform", sigma_px=v["date_sigma"],
                                  note="Gaussian over known dates (unknown stay unknown), "
                                       "colour only; lightness keeps full detail")
            run.ledger.record("colour by date", kind="transform", early=EARLY, late=LATE,
                              chroma_gain=v.get("chroma", 1.0),
                              fade_power=v.get("fade_power", 0.35),
                              note="When's inks: first frame ochre, last slate, strongest in "
                                   "mid-tones; off-limb maximum uncoloured")
            ground = np.asarray(NIGHT, np.float32)
        if v.get("square"):
            page, mask = rgb, radius_grid(S) <= 0.97
            dpi = 300
        else:
            page, mask, origin = place(rgb, ground, LETTER)
            run.ledger.record("place", page="US letter portrait 8.5 x 11 in, 300 dpi",
                              disk_diameter_in=round(0.78125 * S / 300, 2), origin=origin)
            dpi = LETTER.dpi
        colophon = run.colophon(title=v["title"], mode="documentary")
        run.save_png(f"{variant}.png", page, dpi=dpi, colophon=colophon)
        run.save_tiff16(f"{variant}.tif", page, dpi=dpi, colophon=colophon)
        review.review_set(page, run.path("review"), mask=mask, crops=v.get("crops"))
        run.path("colophon.txt").write_text(colophon.to_text())
        print(variant, "clipped", f"{clipped:.2%}", run.dir, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or list(VARIANTS):
        render(name)
