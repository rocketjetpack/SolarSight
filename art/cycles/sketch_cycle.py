"""C, The magnetic cycle in one frame: where the models find coronal holes, active regions and
filaments, by latitude and day, 2010-2026.

Rule: for every day of the sweep and every latitude bin, take the share of the visible solar
surface (within 70 deg of the central meridian, each pixel weighted by its true area, 1/mu)
that a model calls coronal hole, active region or filament (art/cycles/profiles.py). Smooth
along time over one rotation. Print the three shares as three inks overprinting on paper:
x = date, y = latitude, north up. Ink density: "soft" = 1 - exp(-share / full), which keeps
gradation where shares are high (polar caps); "clip" = min(share / full, 1) (first sketches).
These are model predictions (unet_7ch_scratch for coronal holes and active regions, the
filament U-Nets trained on MAGFiLO), not labels.

Run (repo root, after art/cycles/profiles.py):
    .venv/bin/python art/cycles/sketch_cycle.py [--profiles F] [--height 900] [--curve soft]
        [--print] [--name NAME]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solarsight.art import color, review
from solarsight.art.export import PrintSpec, place
from solarsight.art.studio import Studio

parser = argparse.ArgumentParser()
parser.add_argument("--profiles", type=Path,
                    default=Path("outputs/art/cycles/profiles_filament_1024_ensemble_0.5deg.npz"))
parser.add_argument("--height", type=int, default=900, help="sketch height (px)")
parser.add_argument("--curve", choices=["soft", "clip"], default="soft")
parser.add_argument("--smooth", type=int, default=27, help="days (coronal holes, active regions)")
parser.add_argument("--fil-smooth", type=int, default=27, help="days (filaments)")
parser.add_argument("--lat-sigma", type=float, default=1.0,
                    help="NaN-aware Gaussian smoothing along latitude (bins); fills bins left "
                         "empty where a grid pixel spans more than a bin near the limb")
parser.add_argument("--fil-lat-sigma", type=float, help="as --lat-sigma, for filaments "
                    "(default: same)")
parser.add_argument("--crops", type=Path, help="earlier review.json: reuse its crop windows")
parser.add_argument("--print", dest="print_size", action="store_true",
                    help="render at the print spec (36 x 10 in, 300 dpi, 0.75 in margin)")
parser.add_argument("--name")
args = parser.parse_args()

PAPER = np.array(color.hex_to_rgb("#f5f0e6"), dtype=np.float32)
INKS = {"coronal_hole": "#2f4b6e", "active_region": "#c0782a", "filament": "#1b1a1f"}
FULL = ({"coronal_hole": 0.30, "active_region": 0.08, "filament": 0.03} if args.curve == "soft"
        else {"coronal_hole": 0.35, "active_region": 0.10, "filament": 0.04})
SPEC = PrintSpec(36, 10, unit="in", dpi=300, margin=0.75)

data = np.load(args.profiles, allow_pickle=False)


def smooth_latitude(g: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution along latitude (axis 1): NaNs carry no weight; a bin stays NaN
    where less than 30% of the kernel's weight has data."""
    if sigma <= 0:
        return g
    from scipy.ndimage import convolve1d

    k = int(np.ceil(3 * sigma))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    num = convolve1d(np.nan_to_num(g, nan=0.0), w, axis=1, mode="constant")
    den = convolve1d(np.isfinite(g).astype(np.float64), w, axis=1, mode="constant")
    return np.where(den > 0.3 * w.sum(), num / np.maximum(den, 1e-9), np.nan).astype(np.float32)

thr, runs = json.loads(str(data["thresholds"])), json.loads(str(data["runs"]))
days = pd.to_datetime(pd.Series(data["times"]), utc=True).dt.normalize()
first = days.min()
n_days = (days.max() - first).days + 1
col = (days - first).dt.days.to_numpy()
nb = len(data["edges"]) - 1
name = args.name or (f"cycle-{args.profiles.stem.removeprefix('profiles_')}-{args.curve}-"
                     + f"fil{args.fil_smooth}-"
                     + ("print" if args.print_size else f"h{args.height}"))

with Studio("cycles").run(name, params={"profiles": str(args.profiles), "runs": runs,
                                        "curve": args.curve, "full": FULL, "inks": INKS,
                                        "smooth_days": args.smooth, "thresholds": thr,
                                        "filament_smooth_days": args.fil_smooth,
                                        "lat_sigma_bins": args.lat_sigma,
                                        "filament_lat_sigma_bins": args.fil_lat_sigma,
                                        "print": args.print_size, "height": args.height},
                          seed=0) as run:
    if args.print_size:
        width_px, height_px = SPEC.pixels
        inner_w = width_px - 2 * int(round(SPEC.margin * SPEC.dpi))
        inner_h = height_px - 2 * int(round(SPEC.margin * SPEC.dpi))
        out_w, out_h = inner_w, inner_h
    else:
        out_w, out_h = n_days, args.height
    canvas = np.tile(PAPER, (out_h, out_w, 1)).astype(np.float32)
    for k, ink in INKS.items():
        g = np.full((n_days, nb), np.nan, np.float32)
        sigma = (args.fil_lat_sigma if k == "filament" and args.fil_lat_sigma is not None
                 else args.lat_sigma)
        g[col] = smooth_latitude(data[k], sigma)
        days_k = args.fil_smooth if k == "filament" else args.smooth
        if days_k > 1:
            g = pd.DataFrame(g).rolling(days_k, center=True,
                                        min_periods=max(days_k // 3, 1)).mean().to_numpy()
        share = np.nan_to_num(g.T[::-1], nan=0.0)  # (latitude north-up, day)
        share = cv2.resize(share, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        if args.curve == "soft":
            a = 1 - np.exp(-np.clip(share, 0, None) / FULL[k])
        else:
            a = np.clip(share / FULL[k], 0, 1)
        tint = np.array(color.hex_to_rgb(ink), dtype=np.float32)
        canvas *= 1 - a[..., None] * (1 - tint)  # overprint: ink multiplies paper
        run.ledger.record(f"{k} share", kind="transform", threshold=thr[k], full=FULL[k],
                          curve=args.curve, ink=ink, run=runs["filament" if k == "filament"
                                                              else "chs"],
                          note="share of visible area within 70 deg of the central meridian, "
                               "1/mu weighted; model predictions, not labels")
    run.ledger.record("latitude smoothing", kind="repair", sigma_bins=args.lat_sigma,
                      filament_sigma_bins=args.fil_lat_sigma,
                      note="NaN-aware Gaussian along latitude; fills bins left empty near the "
                           "limb, where one grid pixel spans more than a bin")
    run.ledger.record("rolling mean", kind="transform", days=args.smooth,
                      filament_days=args.fil_smooth,
                      note="per latitude bin, centred; gaps shorter than a third of the window "
                           "bridged, longer gaps left as paper")
    run.ledger.record("resample", kind="transform", note=f"{n_days} days x {nb} bins -> "
                      f"{out_w} x {out_h} px, bilinear on the shares before inking")
    if args.print_size:
        page = place(canvas, SPEC, background=tuple(PAPER))
        colophon = run.colophon(title="The Magnetic Cycle (draft)", mode="interpretive")
        run.save_tiff16("cycle.tif", page, dpi=SPEC.dpi, colophon=colophon)
        run.save_png("cycle.png", page, dpi=SPEC.dpi, colophon=colophon)
        review.review_set(page, run.path("review"), crops=args.crops)
    else:
        run.save_png("cycle.png", canvas)
        review.review_set(canvas, run.path("review"))
    print(run.dir)
