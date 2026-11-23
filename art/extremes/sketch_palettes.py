"""Palette and tone sweeps for the Extremes variations (1024 px stacks).

    .venv/bin/python art/extremes/sketch_palettes.py
"""

from __future__ import annotations

import sys

sys.path.insert(0, "art/extremes")
from render import brightest, darkest, darkest_when  # noqa: E402
from sketch import limits_bright, limits_dark  # noqa: E402

from solarsight.art import review  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402

# date inks (early, late) for dark marks on paper: printmaking pairs
DARK_PAIRS = {
    "When ochre/slate": ("#b07a2a", "#4a5f73"),
    "indigo/madder": ("#2b3a78", "#8a2f2a"),
    "prussian/sepia": ("#1f4e6b", "#6b4a2b"),
    "violet/ochre": ("#4b2f6e", "#9a6a1f"),
}
# date inks for bright marks on night
BRIGHT_PAIRS = {
    "When ochre/slate": ("#b07a2a", "#4a5f73"),
    "copper/teal": ("#c0632f", "#2f8a8a"),
    "gold/ice": ("#d2a03c", "#7fa6c9"),
    "rose/blue": ("#c4566b", "#4f6fb3"),
}

with Studio("extremes").run("palettes", params={"dark": DARK_PAIRS, "bright": BRIGHT_PAIRS},
                            seed=0) as run:
    for name in ("dp-193", "dp-193-2015may"):
        s, lo, hi = limits_dark(name)
        imgs = [darkest(s, lo, hi)]
        labels = [f"{name} monochrome"]
        for pal, (e, l8) in DARK_PAIRS.items():
            imgs.append(darkest_when(s, lo, hi, early=e, late=l8, chroma_gain=1.4, fade_power=0.6))
            labels.append(f"{name} {pal}")
        review.contact_sheet(imgs, labels, columns=5).save(run.path(f"darkest_when_{name}.png"))
    for name in ("bp-335", "bp-211"):
        s, lo, hi = limits_bright(name)
        imgs, labels = [], []
        for pal, (e, l8) in BRIGHT_PAIRS.items():
            imgs.append(brightest(s, lo, hi, early=e, late=l8, chroma_gain=1.0))
            labels.append(f"{name} {pal}")
        review.contact_sheet(imgs, labels, columns=4).save(run.path(f"brightest_{name}.png"))
    s, lo, hi = limits_dark("dp-193-2015may")
    imgs, labels = [], []
    for g in (0.75, 1.0, 1.35):
        for top in (hi, hi - 0.1, hi - 0.2):
            imgs.append(darkest(s, lo, top, gamma=g))
            labels.append(f"gamma {g} upper {top:.2f}")
    review.contact_sheet(imgs, labels, columns=3).save(run.path("tone_2015may.png"))
    print(run.dir)
