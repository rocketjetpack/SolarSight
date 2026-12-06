"""Render a long triptych film from stacks (stack.py) and the models' daily predictions.

Per film frame k (time EPOCH + k*DT), each panel (active regions on 171 A | coronal holes on
193 A | filaments on 304 A) comes from its stack: log10 DN/s minus log10 of the aiapy V10
degradation factor (flat after June 2020, as in the current JSOC table: no correction after
that), one tone curve per channel for the whole film, AIA's false colour, the model's outlines
(daily predictions carried by differential rotation; outline fields cached on disk).
16:9 canvas (3840 x 2160; the 3:1 strip was awkward to display): panels side by side at 1280
px (data upsampled 1.25x, cubic, in log intensity; outlines and text drawn at final size),
edges faded, captions in the band below, the date and time above; plus a 1080p copy. Frames
are dithered to 8 bits in the workers and piped to ffmpeg, one H.264 segment per month
(resumable: finished segments are kept), then joined without re-encoding.

Tone (--tone-start/--tone-end, default the film's span): from the stacks' disk percentiles,
by the pilot's choices relative to the disk's 0.5% and 99.9% points:
171: (p0.5 - 0.24, p99.9 + 0.01, 1.4); 193: (p0.5, p99.9 + 0.06, 1.5);
304: (p0.5 - 0.25, p99.9 + 0.11, 1.4).
--tones-from <run.json> reuses an earlier run's tones instead (the sample shifts whenever a
stack's observed/filled frames change, e.g. after a repair, and the tones key the segments).
A frame missing from a stack (no data within 12 h either side) holds that panel's last frame.

    python art/rotation/film.py --start 2024-05-01 --end 2024-06-01 --name may-2024
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "art/rotation")
import look  # noqa: E402
import outlines as ol  # noqa: E402
from derotate import Disk, b0_deg, rotation_deg, to_disk  # noqa: E402
from scipy.ndimage import distance_transform_edt, map_coordinates  # noqa: E402

from solarsight.art import animate, review  # noqa: E402
from solarsight.art.export import quantize  # noqa: E402
from solarsight.art.extremes import degradation_by_day  # noqa: E402
from solarsight.art.studio import Studio  # noqa: E402

RULES = {171: (-0.24, 0.01, 1.4), 193: (0.0, 0.06, 1.5), 304: (-0.25, 0.11, 1.4)}
PANELS = look.TRIPTYCH
WLS = sorted({look.VERSIONS[p][0] for p in PANELS})
SIZE = 1024
ROOT = Path("data/processed/rotation")
# The film's state, set by configure() / setup() in the parent before the workers fork (they
# read it): clock, span, options, then the data.
CLOCK_DIR: Path = ROOT / "30fps-30s"
CLOCK: dict = {}
EPOCH: pd.Timestamp | None = None
DT: pd.Timedelta | None = None
FPS: float | None = None
START: pd.Timestamp | None = None
END: pd.Timestamp | None = None
TAPE_START: pd.Timestamp | None = None
DETAIL: dict[int, float] = {}
BAND = True  # the unrolled strip in the top band
STACKS: dict[int, dict[int, tuple[np.ndarray, int]]] = {}  # wl -> k -> (stack, row)
INDEX: dict[int, pd.DataFrame] = {}
TONES, DEG = {}, {}
CAPTIONS: tuple = ()
PREDICTIONS: list = []
TAPE: dict = {}  # the unrolled strip: image, labels, title


def configure(start, end, *, clock: str = "30fps-30s", root: Path = ROOT, tape_start=None,
              detail: dict[int, float] | None = None, band: bool = True) -> None:
    """The film's clock (``<root>/<clock>/clock.json``), span [start, end) (UTC), where the
    unrolled strip begins (default ``start``), local detail per channel, and whether the
    strip is drawn."""
    global CLOCK_DIR, CLOCK, EPOCH, DT, FPS, START, END, TAPE_START, BAND
    CLOCK_DIR = Path(root) / clock
    CLOCK = json.loads((CLOCK_DIR / "clock.json").read_text())
    EPOCH = pd.Timestamp(CLOCK["epoch"])
    DT = pd.Timedelta(minutes=CLOCK["dt_minutes"])
    FPS = CLOCK["fps"]
    START, END = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    TAPE_START = pd.Timestamp(tape_start, tz="UTC") if tape_start else START
    DETAIL.clear()
    DETAIL.update(detail or {})
    BAND = band


def setup(start, end, *, clock: str = "30fps-30s", root: Path = ROOT, tape_start=None,
          detail: dict[int, float] | None = None, band: bool = True, tones_from=None,
          tone_start=None, tone_end=None, workers: int = 24) -> None:
    """Everything a frame needs: ``configure``, the stacks, degradation, tones (from
    ``tones_from``, a run.json, else from the stacks over [tone_start, tone_end), default the
    span), captions, the outline fields (cached under ``<root>/fields``) and the strip."""
    global CAPTIONS
    configure(start, end, clock=clock, root=root, tape_start=tape_start, detail=detail,
              band=band)
    for state in (STACKS, INDEX, TONES, DEG, TAPE):
        state.clear()
    PREDICTIONS.clear()
    load_stacks()
    # the strip's history and the tone sample read back this far
    first = min(START, TAPE_START, pd.Timestamp(tone_start, tz="UTC") if tone_start else START)
    for wl in WLS:
        DEG[wl] = degradation_by_day(wl, first, END)
    if tones_from:
        TONES.update({int(wl): tuple(v) for wl, v in
                      json.loads(Path(tones_from).read_text())["params"]["tones"].items()})
    else:
        TONES.update(tones(tone_start, tone_end))
    CAPTIONS = look.captions([look.VERSIONS[p] for p in PANELS])
    PREDICTIONS.extend(ol.load(TAPE_START, END, field_cache=Path(root) / "fields",
                               workers=workers))
    if BAND:
        started = time.time()
        build_tape(workers)
        print(f"tape: {TAPE['image'].shape[1]} columns in {time.time() - started:.0f} s",
              flush=True)


def load_stacks() -> None:
    for wl in WLS:
        rows, refs = [], {}
        for p in pd.period_range(TAPE_START.tz_localize(None), END.tz_localize(None) -
                                 pd.Timedelta(seconds=1), freq="M"):
            base = CLOCK_DIR / str(wl) / f"{p:%Y-%m}"
            if not base.with_suffix(".parquet").exists():
                raise SystemExit(f"no stack for {wl} {p:%Y-%m}: run stack.py first")
            index = pd.read_parquet(base.with_suffix(".parquet"))
            stack = np.load(base.with_suffix(".npy"), mmap_mode="r")
            for row, k in enumerate(index["k"]):
                refs[int(k)] = (stack, row)
            rows.append(index)
        STACKS[wl] = refs
        INDEX[wl] = pd.concat(rows).set_index("k")


def frame_ks() -> list[int]:
    k0, k1 = int(np.ceil((START - EPOCH) / DT)), int(np.ceil((END - EPOCH) / DT))
    return list(range(k0, k1))


def log_intensity(wl: int, k: int) -> tuple[np.ndarray, Disk, int]:
    """The panel's stack frame (degradation applied), its disk, and the k actually used (a
    missing frame holds the last one before it)."""
    used = k
    while used in STACKS[wl] and INDEX[wl].at[used, "how"] == "missing":
        used -= 1
    if used not in STACKS[wl]:
        raise ValueError(f"{wl}: no frame at or before {k}")
    stack, row = STACKS[wl][used]
    meta = INDEX[wl].loc[used]
    day = (EPOCH + used * DT).normalize()
    v = np.asarray(stack[row], np.float32) - np.float32(np.log10(DEG[wl][day]))
    return v, Disk(SIZE, float(meta["cx"]), float(meta["cy"]), float(meta["radius"])), used


def tones(tone_start=None, tone_end=None) -> dict[int, tuple[float, float, float]]:
    t0 = pd.Timestamp(tone_start, tz="UTC") if tone_start else START
    t1 = pd.Timestamp(tone_end, tz="UTC") if tone_end else END
    out = {}
    for wl in WLS:
        ks = [k for k in INDEX[wl].index
              if t0 <= EPOCH + k * DT < t1 and INDEX[wl].at[k, "how"] == "observed"]
        pick = [ks[i] for i in np.linspace(0, len(ks) - 1, min(48, len(ks))).astype(int)]
        values = []
        for k in pick:
            v, disk, _ = log_intensity(wl, k)
            on = np.hypot(*disk.coords()) < 0.98
            values.append(v[on][::4])
        p0, p999 = np.percentile(np.concatenate(values), [0.5, 99.9])
        dl, dh, g = RULES[wl]
        out[wl] = (round(float(p0 + dl), 3), round(float(p999 + dh), 3), g)
    return out


def tape_chunk(qs) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Columns of the unrolled strip: column q is the surface at the centre of the disk at
    time END - (q + 0.5)/px_day, from the nearest 193 A stack frame (shifted by differential
    rotation for the difference), and whether each model marks it there (outline fields,
    carried between daily runs as on the panels)."""
    lat = look.unroll_lat()
    grey = np.zeros((len(qs), len(lat)), np.float32)
    masks = np.zeros((len(qs), len(look.TL_ORDER), len(lat)), bool)
    ref = Disk(SIZE, 511.5, 511.5, 400.0)
    for i, q in enumerate(qs):
        tq = END - pd.Timedelta(days=(q + 0.5) / look.UNROLL_PX_DAY)
        k = int(round((tq - EPOCH) / DT))
        v, disk, used = log_intensity(look.UNROLL_WL, k)
        ft = EPOCH + used * DT
        delta = (tq - ft).total_seconds() / 86400
        x, y, _ = to_disk(lat, -rotation_deg(lat, 1.0) * delta, b0_deg(ft))
        grey[i] = map_coordinates(v, [disk.cy - y * disk.radius, disk.cx + x * disk.radius],
                                  order=1)
        x0, y0, _ = to_disk(lat, np.zeros_like(lat), b0_deg(tq))
        for j, feature in enumerate(look.TL_ORDER):
            d, _ = ol.distance(PREDICTIONS, feature, tq, ref, (x0[:, None], y0[:, None]))
            masks[i, j] = d[:, 0] < 0
    return list(qs), grey, masks


def build_tape(workers: int = 24) -> None:
    days = (END - TAPE_START).total_seconds() / 86400
    n = int(np.ceil(days * look.UNROLL_PX_DAY))
    cols = n + look.UNROLL_W + 2  # beyond the tape's start: empty
    lat_n = look.UNROLL_H
    grey = np.zeros((lat_n, cols), np.float32)
    masks = np.zeros((len(look.TL_ORDER), lat_n, cols), bool)
    chunks = [range(a, min(a + 64, n)) for a in range(0, n, 64)]
    with ProcessPoolExecutor(workers) as pool:
        for qs, g, m in pool.map(tape_chunk, chunks):
            grey[:, qs] = g.T
            masks[:, :, qs] = m.transpose(1, 2, 0)
    lo, hi, g = TONES[look.UNROLL_WL]
    x = np.clip((grey - lo) / (hi - lo), 0, 1) ** g
    x[:, n:] = 0
    img = (look.UNROLL_GREY_LEVEL * x)[..., None] * look.rgb(look.UNROLL_GREY)
    strokes = []
    for j, feature in enumerate(look.TL_ORDER):
        d = distance_transform_edt(~masks[j]) - distance_transform_edt(masks[j])
        strokes.append((d.astype(np.float32), np.ones_like(d, np.float32),
                        look.rgb(look.PALETTES[look.PALETTE][feature])))
    TAPE["image"] = look.draw_strokes(img, strokes, 2.4, 6.0).astype(np.float16)
    TAPE["labels"] = look.unroll_labels(END, cols, TAPE_START).astype(np.float16)
    TAPE["title"] = look.unroll_title()


def render(k: int) -> bytes:
    """One 16:9 frame: three panels at PANEL px (the 1024 px data upsampled, cubic, in log
    intensity; outlines drawn at the panel's size), edges faded, captions below, date above."""
    t = EPOCH + k * DT
    s = look.PANEL / SIZE
    canvas = np.zeros((look.CANVAS_H, look.CANVAS_W, 3), np.float32)
    for i, p in enumerate(PANELS):
        wl, features = look.VERSIONS[p]
        v, disk, used = log_intensity(wl, k)
        v = cv2.resize(v, (look.PANEL, look.PANEL), interpolation=cv2.INTER_CUBIC)
        big = Disk(look.PANEL, (disk.cx + 0.5) * s - 0.5, (disk.cy + 0.5) * s - 0.5,
                   disk.radius * s)
        img = look.overlay(look.tone(v, wl, TONES[wl], DETAIL.get(wl, 0.0), big, s),
                           EPOCH + used * DT, big, features, PREDICTIONS, scale=s)
        canvas[look.PANEL_TOP:look.PANEL_TOP + look.PANEL, i * look.PANEL:(i + 1) * look.PANEL] = \
            img * look.edge_fade()[..., None]
    canvas[look.PANEL_TOP + look.PANEL:] = CAPTIONS[1]
    if BAND:
        look.draw_unrolled(canvas, t, TAPE["image"], TAPE["labels"], END, TAPE["title"],
                           inplace=True)
    look.stamp(canvas, t, look.DATE_SIZE, look.TIMELINE_DATE_TOP, inplace=True)
    # dither, moving like grain
    return quantize(canvas, 8, seed=k, noise="rpdf").tobytes()


def encode_segment(ks: list[int], out: Path, workers: int = 24, crf: int = 16) -> None:
    tmp = out.with_name(f".{out.name}")
    with animate.RawEncoder(tmp, look.CANVAS_W, look.CANVAS_H, fps=FPS, crf=crf,
                            extra=("-f", "mp4")) as segment:
        with ProcessPoolExecutor(workers) as pool:  # forked after the globals are set
            for frame in animate.ordered_map(pool, render, ks, ahead=2 * workers):
                segment.write(frame)
    tmp.rename(out)


def film_params(ks: list[int], tones_from=None, tone_start=None, tone_end=None,
                crf: int = 16) -> dict:
    """The run's parameters (run.json); all but a few also key the segments (segment_key)."""
    params = {"start": str(START), "end": str(END), "clock": CLOCK, "panels": list(PANELS),
              "tones": {str(k): v for k, v in TONES.items()}, "tone_rules": RULES,
              "tone_span": [tone_start or str(START), tone_end or str(END)],
              "tones_from": str(tones_from) if tones_from else None,
              "shoulder_knee": look.SHOULDER_KNEE,
              "detail": {"amount": DETAIL, "sigmas": look.DETAIL_SIGMAS, "k": look.DETAIL_K,
                         "limb": look.DETAIL_LIMB},
              "palette": look.PALETTES[look.PALETTE], "width": look.WIDTH, "halo": look.HALO,
              "halo_dark": look.HALO_DARK, "limb_fade": look.LIMB_FADE, "seam_px": look.SEAM,
              "stamp": {"size": look.DATE_SIZE, "top": look.TIMELINE_DATE_TOP},
              "unrolled": {"wl": look.UNROLL_WL, "lat_max": look.UNROLL_LAT,
                           "height": look.UNROLL_H, "px_day": look.UNROLL_PX_DAY,
                           "grey": look.UNROLL_GREY, "level": look.UNROLL_GREY_LEVEL,
                           "tape_start": str(TAPE_START)}, "crf": crf,
              "frames": len(ks), "predictions": len(PREDICTIONS)}
    if not BAND:
        params["band"] = False
    return params


def segment_key(params: dict) -> str:
    """Segments are reused while this holds (the span, frame count and where the tones came
    from are left out: a longer film reuses its months)."""
    return hashlib.sha1(json.dumps({k: v for k, v in params.items() if k not in (
        "start", "end", "frames", "predictions", "tones_from")}, sort_keys=True,
        default=str).encode()).hexdigest()[:8]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--clock", default="30fps-30s", help="stack directory under --root")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tone-start")
    parser.add_argument("--tone-end")
    parser.add_argument("--tones-from", type=Path, help="run.json whose tones to reuse")
    parser.add_argument("--no-band", action="store_true",
                        help="no unrolled strip in the top band")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--crf", type=int, default=16)
    parser.add_argument("--detail", default="", help="local detail per channel, e.g. "
                        "'171=0.3,193=0.3,304=0.2' (default none)")
    parser.add_argument("--tape-start", help="where the unrolled strip begins (default "
                        "--start; earlier gives a test segment the full film's history)")
    args = parser.parse_args()
    detail = {int(a): float(b) for a, b in (x.split("=") for x in args.detail.split(",") if x)}
    setup(args.start, args.end, clock=args.clock, root=args.root, tape_start=args.tape_start,
          detail=detail, band=not args.no_band, tones_from=args.tones_from,
          tone_start=args.tone_start, tone_end=args.tone_end, workers=args.workers)
    ks = frame_ks()
    params = film_params(ks, args.tones_from, args.tone_start, args.tone_end, args.crf)
    segdir = Path("outputs/art/rotation/segments") / f"{args.name}-{segment_key(params)}"
    segdir.mkdir(parents=True, exist_ok=True)
    with Studio("rotation").run(f"film-{args.name}", params=params, seed=0) as run:
        counts = {str(wl): INDEX[wl].loc[[k for k in ks if k in INDEX[wl].index], "how"]
                  .value_counts().to_dict() for wl in WLS}
        run.ledger.record("source", kind="selection", counts=counts,
                          note="JSOC AIA synoptic, level 1.5, 1024 px; DN / EXPTIME; QUALITY "
                               f"bits excluded as in the training cache QC; {CLOCK['variant']} "
                               "per film frame; stacks by stack.py")
        run.ledger.record("degradation", kind="transform",
                          note="aiapy V10 factor per day; the table (local and current JSOC) "
                               "is flat after 2020-06-01, so no correction after that")
        run.ledger.record("tone", kind="transform", tones=params["tones"], rules=RULES,
                          shoulder_knee=look.SHOULDER_KNEE,
                          note="highlights above the knee roll off instead of clipping")
        if DETAIL:
            run.ledger.record("detail", kind="transform", amount=DETAIL,
                              note="local contrast (MGN's local term, scales "
                                   f"{look.DETAIL_SIGMAS} px at 1024) added around the tone, "
                                   "weighted to vanish in the dark, at white and off the limb")
        run.ledger.record("colour", kind="transform",
                          note="sunpy sdoaia<wavelength> (AIA convention); false colour")
        run.ledger.record("gaps", kind="repair",
                          note="frames.py: neighbours rotated to the film time and blended "
                               "(filled); missing frames hold the panel's last frame")
        run.ledger.record("outlines", kind="addition",
                          note="daily model predictions (not labels) carried by Howard "
                               "differential rotation and blended between days; exact at "
                               f"prediction times; faded out between {look.LIMB_FADE} R")
        run.ledger.record("layout", kind="addition",
                          note="16:9; captions per panel; film time centred at the top; panel "
                               "edges faded")
        run.ledger.record("unrolled", kind="transform",
                          note="top band: the 193 A surface at the centre of the disk, one "
                               "column per 1/px_day day, from the nearest stack frame shifted "
                               "by Howard rotation; sine latitude, true proportions, newest at "
                               "left; neutral grey; the models' regions outlined (outline "
                               "fields, carried between daily runs); starts empty at "
                               f"{TAPE_START.date()}")
        periods = pd.period_range(START.tz_localize(None), END.tz_localize(None) -
                                  pd.Timedelta(seconds=1), freq="M")
        segments, stills = [], []
        for p in periods:
            m0 = max(START, p.start_time.tz_localize("UTC"))
            m1 = min(END, (p + 1).start_time.tz_localize("UTC"))
            seg_ks = [k for k in ks if m0 <= EPOCH + k * DT < m1]
            out = segdir / f"{p:%Y-%m}.mp4"
            if not out.exists():
                started = time.time()
                encode_segment(seg_ks, out, args.workers, args.crf)
                print(f"{p:%Y-%m}: {len(seg_ks)} frames in {time.time() - started:.0f} s",
                      flush=True)
            else:
                print(f"{p:%Y-%m}: segment exists", flush=True)
            segments.append(out)
            mid = seg_ks[len(seg_ks) // 2]
            stills.append(np.frombuffer(render(mid), np.uint8).reshape(
                look.CANVAS_H, look.CANVAS_W, 3).astype(np.float32)[::4, ::4] / 255)
        listing = run.path("segments.txt")
        listing.write_text("".join(f"file '{s.resolve()}'\n" for s in segments))
        final = run.path(f"{args.name}.mp4")
        subprocess.run([animate.ffmpeg_exe(), "-y", "-loglevel", "error", "-f",
                        "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
                        "-movflags", "+faststart", str(final)], check=True)
        review.contact_sheet(stills, [f"{p:%Y-%m} mid" for p in periods],
                             columns=min(4, len(stills))).save(run.path("months.png"))
        hd = animate.transcode(final, run.path(f"{args.name}-1080p.mp4"))  # plays anywhere
        print(final, hd, len(ks), "frames", f"{len(ks) / FPS / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
