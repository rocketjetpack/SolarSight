"""When: render the four-year max stacks at 4096 px with review sets.

Run (repo root): PYTHONPATH=art/years .venv/bin/python art/years/when_final.py [94 335]
"""

import sys

import numpy as np

from solarsight.art import review
from solarsight.art.studio import Studio
from solarsight.preprocessing.geometry import disk_mask
from when import render, time_fraction

WLS = [int(w) for w in sys.argv[1:]] or [94, 335]
EARLY, LATE = "#b07a2a", "#4a5f73"
KW = dict(value_gamma=1.1, chroma_gain=0.75, l_hi=0.93, fade_power=0.35, offlimb=1.08,
          glow=0.55)

with Studio("years").run("when-4096", params={"inks": [EARLY, LATE], **KW}, seed=0) as run:
    for wl in WLS:
        d = np.load(f"outputs/art/years/when_{wl}_4096.npz")
        frac = time_fraction(d["arg"].astype(np.int64), d["times"])
        img, params = render(d["max"], frac, EARLY, LATE, **KW)
        run.data(f"{wl} A, all observations", wavelength=wl, frames=len(d["ids"]),
                 first=str(d["times"][0]), last=str(d["times"][-1]), size=4096,
                 source="native JP2, registered in float")
        run.ledger.record(f"max over time {wl}", kind="transform", frames=len(d["ids"]),
                          note="per-pixel maximum at fixed disk positions; no derotation")
        run.ledger.record(f"colour by date {wl}", kind="transform", **params)
        statement = open(f"art/years/statement_when.md").read().split("\n\n")[2].replace("\n", " ")
        statement = statement.replace("335", str(wl)) if wl != 335 else statement
        col = run.colophon(title=f"When ({wl} Å)", mode="documentary", statement=statement)
        run.save_png(f"when_{wl}.png", img, dpi=300, colophon=col)
        run.path(f"colophon_{wl}.txt").write_text(col.to_text())
        review.review_set(img, run.path(f"review_{wl}"), mask=disk_mask(4096, 0.98))
