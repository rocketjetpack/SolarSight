"""Extremes sketches: contact sheets of the variations (1024 px stacks from the cache).

    .venv/bin/python art/extremes/sketch.py darkest    # Darkest Pass family
    .venv/bin/python art/extremes/sketch.py when       # When family
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "art/extremes")
from render import PAPER, brightest, darkest, darkest_when, quiet_level  # noqa: E402
from stack import load  # noqa: E402

from solarsight.art import review  # noqa: E402
from solarsight.art.sources import SolarArchive  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402
from solarsight.preprocessing.geometry import radius_grid  # noqa: E402

DISK = radius_grid(1024) <= 0.98


def floor_level(stack: dict, archive: SolarArchive, wavelength: int) -> float:
    """The clip floor in the stack's unit (median over frames), or the darkest 0.2% of the
    disk if the floor never binds."""
    unit = stack["config"]["unit"]
    floor = float(np.median([archive.table(str(s), wavelength, unit)[0] for s in stack["ids"]]))
    disk = radius_grid(stack["value"].shape[0]) <= 0.98
    if stack["censored"][disk].mean() > 0.001:
        return floor
    return max(floor, float(np.percentile(stack["value"][disk], 0.2)))


def limits_dark(name: str):
    s = load(name)
    cfg = s["config"]
    a = SolarArchive(cfg["cache"])
    return s, floor_level(s, a, cfg["wavelength"]), quiet_level(s, a, cfg["wavelength"])


def limits_bright(name: str):
    s = load(name)
    v = np.where(s["censored"], np.nan, s["value"])
    lo, hi = np.nanpercentile(v[DISK], [0.1, 99.8])
    return s, float(lo), float(hi)


def label(name: str, s: dict, extra: str = "") -> str:
    c = s["config"]
    return (f"{name} {c['wavelength']}A n={len(s['ids'])} clip {s['censored'][DISK].mean():.1%}"
            + (f" {extra}" if extra else ""))


def darkest_family():
    with Studio("extremes").run("darkest-family", seed=0) as run:
        imgs, labels = [], []
        s, lo, hi = limits_dark("dp-193-rel")
        imgs.append(darkest(s, -0.9, 0.0))  # the original's tone: relative_log, -0.9..0
        labels.append(label("original (rel, -0.9..0)", s))
        for name in ("dp-193", "dp-211", "dp-171", "dp-304", "dp-335", "dp-193-rot",
                     "dp-193-2012", "dp-193-2013", "dp-193-2015may"):
            s, lo, hi = limits_dark(name)
            imgs.append(darkest(s, lo, hi))
            labels.append(label(name, s, f"{lo:.2f}..{hi:.2f}"))
            run.ledger.record(name, kind="transform", lo=lo, hi=hi,
                              note="lo = clip floor (or darkest 0.2% if it never binds), "
                                   "hi = window's median disk brightness")
        for name in ("dp-193", "dp-211", "dp-171", "dp-304"):
            s, lo, hi = limits_dark(name)
            imgs.append(darkest_when(s, lo, hi))
            labels.append(label(f"darkest-when {name}", s))
        sheet = review.contact_sheet(imgs, labels, columns=4)
        sheet.save(run.path("darkest_family.png"))
        for (img, lab) in zip(imgs, labels):
            np.save(run.path(lab.split()[0] + "_" + lab.split()[1] + ".npy"), img)
        print(run.dir)


def when_family():
    with Studio("extremes").run("when-family", seed=0) as run:
        imgs, labels = [], []
        s, lo, hi = limits_bright("when-335-rel")
        imgs.append(brightest(s, lo, hi))
        labels.append(label("original (rel)", s))
        for name in ("when-335", "when-94", "when-171", "when-211", "when-193",
                     "bp-171", "bp-94", "bp-335", "bp-211", "bp-171-rot",
                     "when-335-mission", "when-94-mission", "when-171-mission"):
            try:
                s, lo, hi = limits_bright(name)
            except FileNotFoundError:
                continue
            imgs.append(brightest(s, lo, hi))
            labels.append(label(name, s, f"{lo:.2f}..{hi:.2f}"))
        sheet = review.contact_sheet(imgs, labels, columns=4)
        sheet.save(run.path("when_family.png"))
        print(run.dir)


if __name__ == "__main__":
    {"darkest": darkest_family, "when": when_family}[sys.argv[1]]()
    _ = PAPER
