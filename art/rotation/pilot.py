"""Rotation pilot: AIA at film cadence with the models' outlines carried across the disk
(5 days from 2015-03-28, raw synoptic files on disk).

Rule (draft): every film frame is the Sun as AIA saw it at one wavelength at that moment (JSOC
synoptic, level 1.5, 1024 px, DN/s corrected for detector degradation), in AIA's false colour
for that channel, one tone curve for the whole film. Over it, the outlines of what the models
found (coronal holes and active regions from the seven-channel model, filaments from the
filament ensemble; all see all seven channels), carried by differential rotation between their
daily runs. A key in the corner names the channel and the outlines; the date and time (UT) sit
at the top centre. Versions and look: look.py; frame composition and gaps: frames.py.

Film clock (default): 30 fps, 60 s per 27.2753-day synodic rotation -> one film frame every
21.8 min of solar time; disk centre moves ~1.4 px per frame. `fps=` and `rot=` change it.

    .venv/bin/python art/rotation/pilot.py stills [wavelength]
    .venv/bin/python art/rotation/pilot.py film [variant] [version ... | triptych] [fps=30] [rot=60]

`triptych`: ar-171 | ch-193 | fil-304 side by side, rendered from the data, one date/time.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "art/rotation")
import look  # noqa: E402
import outlines as ol  # noqa: E402
from frames import compose  # noqa: E402

from solarsight.art import review  # noqa: E402
from solarsight.art.animate import FrameWriter  # noqa: E402
from solarsight.art.extremes import degradation_factors  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402

RAW = Path("data/raw/aia_synoptic")
START, DAYS = pd.Timestamp("2015-03-28", tz="UTC"), 5.0


def _option(name: str, default: float) -> float:
    """`name=value` on the command line (read at import, so worker processes agree)."""
    for arg in sys.argv[1:]:
        if arg.startswith(f"{name}="):
            return float(arg.split("=", 1)[1])
    return default


FPS, ROT_SECONDS, PERIOD = int(_option("fps", 30)), _option("rot", 60), 27.2753
DT = pd.Timedelta(days=PERIOD / (FPS * ROT_SECONDS))
CLOCK = f"{FPS}fps-{ROT_SECONDS:g}s"
WORKERS = 24
# (lo, hi, gamma) in log10 DN/s, degradation-corrected, from the sweeps on 2015-03-30:
# 171 disk 0.5% 1.54, median 2.11, 99.9% 3.29, corona at 1.1-1.2 R 1.44;
# 193 disk 0.5% 1.35, median 2.23, 99.9% 3.34, corona 1.78 (bright haze at lower black points);
# 304 disk 0.5% 1.25, median 1.78, 99.9% 2.79, corona 0.62
TONES = {171: (1.3, 3.3, 1.4), 193: (1.35, 3.4, 1.5), 304: (1.0, 2.9, 1.4)}


def index(wl: int) -> pd.DataFrame:
    days = pd.date_range(START - pd.Timedelta(days=1), START + pd.Timedelta(days=DAYS + 1))
    paths = [p for d in days for p in sorted((RAW / f"{d:%Y/%m/%d}").glob(f"AIA*_{wl:04d}.fits"))]
    times = [pd.Timestamp(f"{p.name[3:11]} {p.name[12:14]}:{p.name[14:16]}", tz="UTC")
             for p in paths]
    return pd.DataFrame({"path": paths, "time": times}).sort_values("time", ignore_index=True)


def log_intensity(dn: np.ndarray, t: pd.Timestamp, wl: int) -> np.ndarray:
    return np.log10(np.maximum(dn / DEGRADATION[wl][t.normalize()], 1e-3))


def panel(t: pd.Timestamp, version: str, variant: str):
    wl, features = look.VERSIONS[version]
    dn, disk, how, n = compose(t, FILES[wl], DT, variant)
    if dn is None:
        return None, how, n
    img = look.tone(log_intensity(dn, t, wl), wl, TONES[wl])
    return KEYS[version](look.overlay(img, t, disk, features, PREDICTIONS)), how, n


def film_frame(args):
    k, variant, version = args
    t = START + k * DT
    if version == "triptych":
        parts = [panel(t, v, variant) for v in look.TRIPTYCH]
        if any(img is None for img, _, _ in parts):
            return k, None, "missing", 0
        img = np.concatenate([p for p, _, _ in parts], axis=1) * look.seams()[None, :, None]
        how = "filled" if any(h == "filled" for _, h, _ in parts) else "observed"
        n = min(nf for _, _, nf in parts)
    else:
        img, how, n = panel(t, version, variant)
        if img is None:
            return k, None, how, n
    return k, look.stamp(img, t), how, n


def setup(wavelengths) -> None:
    days = pd.date_range(START - pd.Timedelta(days=1), START + pd.Timedelta(days=DAYS + 1))
    for wl in wavelengths:
        FILES[wl] = index(wl)
        DEGRADATION[wl] = dict(zip(days, degradation_factors(wl, [d.to_pydatetime()
                                                                  for d in days])))


FILES, DEGRADATION, KEYS = {}, {}, {}
PREDICTIONS = ol.load(START, START + pd.Timedelta(days=DAYS))

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "stills"
    if mode == "stills":
        wl = int(sys.argv[2]) if len(sys.argv) > 2 else 171
        versions = [v for v, (w, _) in look.VERSIONS.items() if w == wl]
        variants = []
    else:
        names = [*look.VERSIONS, "triptych"]
        args = [a for a in sys.argv[2:] if "=" not in a]
        variants = [a for a in args if a not in names] or ["shutter4"]
        versions = [a for a in args if a in names] or names
    panels = sorted({p for v in versions for p in (look.TRIPTYCH if v == "triptych" else (v,))})
    setup({look.VERSIONS[p][0] for p in panels})
    KEYS.update({p: look.key(*look.VERSIONS[p]) for p in panels})
    params = {"start": str(START), "days": DAYS, "fps": FPS, "seconds_per_rotation": ROT_SECONDS,
              "period_days": PERIOD, "dt_minutes": DT.total_seconds() / 60,
              "tones": {str(k): v for k, v in TONES.items()}, "palettes": look.PALETTES,
              "palette": look.PALETTE, "width": look.WIDTH, "halo": look.HALO,
              "halo_dark": look.HALO_DARK, "limb_fade": look.LIMB_FADE,
              "versions": {v: [look.VERSIONS[v][0], list(look.VERSIONS[v][1])] for v in panels},
              "triptych": list(look.TRIPTYCH) if "triptych" in versions else None,
              "seam_px": look.SEAM, "stamp": {"size": look.STAMP_SIZE, "top": look.STAMP_TOP},
              "key_font": look.font_path(),
              "predictions": [p.sample_id for p in PREDICTIONS]}
    name = f"pilot-{mode}" + (f"-{wl}" if mode == "stills" else f"-{CLOCK}")
    with Studio("rotation").run(name, params=params, seed=0) as run:
        run.ledger.record("source", kind="selection",
                          files={str(w): len(f) for w, f in FILES.items()},
                          note="JSOC AIA synoptic, level 1.5, 1024 px; DN / EXPTIME; "
                               "QUALITY bits excluded as in the training cache QC")
        run.ledger.record("degradation", kind="transform", note="aiapy V10 factor per day")
        run.ledger.record("colour", kind="transform",
                          note="sunpy sdoaia<wavelength> (AIA convention); false colour, EUV "
                               "has none")
        run.ledger.record("outlines", kind="addition",
                          note="daily model predictions carried by Howard differential "
                               "rotation and blended between days; exact at prediction times; "
                               f"faded out between {look.LIMB_FADE} R")
        run.ledger.record("key", kind="addition",
                          note="channel, outline colours and 'outlines: model predictions'")
        run.ledger.record("date", kind="addition",
                          note="film time (UT, to the minute) centred at the top; the centre of "
                               "each film frame's interval (gap frames: the time they stand for)")
        if "triptych" in versions:
            run.ledger.record("seams", kind="addition", seam_px=look.SEAM,
                              note="triptych seams faded to black (193 A corona reaches its "
                                   "panel edges)")
        if mode == "stills":
            t = START + pd.Timedelta(days=2.5)
            dn, disk, how, _ = compose(t, FILES[wl], DT, "nearest")
            r = np.hypot(*disk.coords())
            on = r < 0.98
            v = log_intensity(dn, t, wl)
            p = np.percentile(v[on], [0.5, 5, 50, 99, 99.9])
            stats = {"disk_p0.5_5_50_99_99.9": p.round(3).tolist(),
                     "annulus_1.1_1.2_p50": float(np.median(v[(r > 1.1) & (r < 1.2)])),
                     "corner_p50": float(np.median(v[r > 1.35]))}
            print(stats)
            run.ledger.record("stats", kind="note", **stats)
            # sweep relative to the disk's percentiles; 171's choice was (p0.5 - 0.24, p99.9, 1.4)
            sweep = {f"lo{dl:+.2f} g{g}": (float(p[0] + dl), float(p[4]), g)
                     for dl in (-0.4, -0.25, -0.1) for g in (1.0, 1.4)}
            review.contact_sheet([look.tone(v, wl, s) for s in sweep.values()],
                                 [f"{k} {tuple(round(x, 2) for x in s)}" for k, s in sweep.items()],
                                 columns=3).save(run.path("tones.png"))
            if wl in TONES:
                base = look.tone(v, wl, TONES[wl])
                cells = [KEYS[v](look.overlay(base, t, disk, look.VERSIONS[v][1], PREDICTIONS))
                         for v in versions]
                review.contact_sheet(cells, versions, columns=len(cells)).save(
                    run.path("versions.png"))
                run.save_png("still.png", cells[0])
                review.review_set(cells[0], run.path("review"), mask=on)
        else:
            n = int(pd.Timedelta(days=DAYS) / DT)
            for version in versions:
                for variant in variants:
                    label = f"{version}-{variant}-{CLOCK}"
                    writer = FrameWriter(run.path(f"frames_{label}"), fps=FPS)
                    hows, prev, change, stills = [], None, [], []
                    jobs = [(k, variant, version) for k in range(n)]
                    with ProcessPoolExecutor(WORKERS) as pool:
                        for k, img, how, nf in pool.map(film_frame, jobs, chunksize=2):
                            hows.append((how, nf))
                            if img is None:
                                img = prev
                            if prev is not None:
                                change.append(float(np.abs(img - prev).mean()))
                            writer.add(img)
                            prev = img
                            if k % (n // 4) == 0:
                                stills.append(img)
                    out = writer.encode(run.path(f"{label}.mp4"), codec="h264", crf=16)
                    writer.remove_frames()
                    kinds = pd.Series([h for h, _ in hows]).value_counts().to_dict()
                    per = float(np.mean([nf for h, nf in hows if h == "observed"]))
                    run.ledger.record(label, kind="repair" if kinds.get("filled") else "transform",
                                      frames=n, how=kinds, frames_per_film_frame=per,
                                      mean_abs_change=float(np.mean(change)))
                    review.contact_sheet(stills, [f"{label} {i}" for i in range(len(stills))],
                                         columns=len(stills)).save(run.path(f"{label}_strip.png"))
                    print(label, kinds, f"{per:.1f} frames each, change {np.mean(change):.4f}",
                          out, flush=True)
        print(run.dir)
