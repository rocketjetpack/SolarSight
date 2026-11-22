"""Tracks, step 3: the film and the still.

Film: every tracked feature leaves a line through the positions where the model found it,
day by day, as the Sun carried it across the disk. Segments fade with a 30-day half-life.
Between observations the newest segment grows toward the next observed position
(interpolated, declared). Backdrop: the rolling darkest pass (per-pixel minimum of 193 A over
the previous half rotation), dim. Active regions warm, coronal holes cool; width ~ sqrt(area).

Still: all four years of tracks at once, active regions coloured by date (ochre 2012 ->
slate 2015), over a dim four-year minimum.

Run (repo root):
  PYTHONPATH=art/tracks .venv/bin/python art/tracks/render.py sketch
  PYTHONPATH=art/tracks .venv/bin/python art/tracks/render.py film
  PYTHONPATH=art/tracks .venv/bin/python art/tracks/render.py still
"""

from __future__ import annotations

import subprocess
import sys
from collections import deque

import cv2
import numpy as np
import pandas as pd

from solarsight.art import color, review, tone
from solarsight.art.animate import ffmpeg_exe
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio
from solarsight.preprocessing.geometry import canonical_center, canonical_radius, radius_grid

SIZE = 2048
FPS = 24
import os

FRAMES_PER_DAY = int(os.environ.get("FRAMES_PER_DAY", "2"))
TRACKS_PATH = os.environ.get("TRACKS", "outputs/art/tracks/tracks.parquet")
CACHE = os.environ.get("CACHE", "data/processed/scss_net_v2")
HALF_LIFE = 30.0
WINDOW_DAYS = 27.2753 / 2
NIGHT = np.array([0.02, 0.018, 0.026], np.float32)
COL = {"active_region": color.hex_to_rgb("#f2c46d").astype(np.float32),
       "coronal_hole": color.hex_to_rgb("#8fb8e8").astype(np.float32)}
BACK_RAMP = color.ramp(["#050407", (0.24, 0.012, 60), (0.44, 0.016, 70)], 1024)  # dim on purpose
BACK_LIM = (-0.75, 0.9)

tr = pd.read_parquet(TRACKS_PATH).sort_values("time")
tr = tr[tr.track_len >= 2].copy()
T0 = tr.time.min().normalize()
tr["day"] = (tr.time - T0).dt.total_seconds() / 86400


def disk_px(lat, lon_cm, b0, size=SIZE):
    la, lo, b = np.radians(lat), np.radians(lon_cm), np.radians(b0)
    X, Y, Z = np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)
    yu = Y * np.cos(b) - Z * np.sin(b)
    c0, R = canonical_center(size), canonical_radius(size)
    return np.stack([c0 + X * R, c0 - yu * R], -1)


tr[["px", "py"]] = disk_px(tr.lat.values, tr.lon_cm.values, tr.b0.values)
amax = tr.area_true_px.quantile(0.98)
tr["width"] = 1.5 + 4.5 * np.sqrt(np.clip(tr.area_true_px / amax, 0, 1))
TRACKS = {tid: g[["day", "px", "py", "width", "feature", "lat", "lon_cm", "b0"]].to_numpy(object)
          for tid, g in tr.groupby("track_id")}
ARC_STEPS = 12


def arc(p_lat, p_lon, p_b0, q_lat, q_lon, q_b0, f_end=1.0, size=SIZE):
    """Points along the feature's path between two observations (lat, central-meridian
    longitude and B0 interpolated), so the segment follows its latitude circle on the sphere."""
    f = np.linspace(0.0, f_end, max(2, int(ARC_STEPS * f_end) + 2))
    return disk_px(p_lat + f * (q_lat - p_lat), p_lon + f * (q_lon - p_lon),
                   p_b0 + f * (q_b0 - p_b0), size)


def draw_tracks(day_now, size=SIZE, scale=1.0, fade=True):
    """Alpha buffers per feature for the moment day_now."""
    bufs = {f: np.zeros((size, size), np.uint8) for f in COL}
    heads, segs = [], []
    for pts in TRACKS.values():
        days = pts[:, 0].astype(float)
        if days[0] > day_now:
            continue
        if fade and day_now - days[-1] > 6 * HALF_LIFE:
            continue
        feat = pts[0, 4]
        wid = pts[:, 3].astype(float) * scale
        lat, lon, b0 = (pts[:, j].astype(float) for j in (5, 6, 7))
        k = int(np.searchsorted(days, day_now, side="right"))
        for i in range(1, k):
            a = 0.5 ** ((day_now - days[i]) / HALF_LIFE) if fade else 1.0
            line = arc(lat[i-1], lon[i-1], b0[i-1], lat[i], lon[i], b0[i], 1.0, size)
            segs.append((days[i], feat, line, wid[i] * (0.35 + 0.65 * a), a))
        if k < len(days):
            f = (day_now - days[k-1]) / (days[k] - days[k-1])
            line = arc(lat[k-1], lon[k-1], b0[k-1], lat[k], lon[k], b0[k], f, size)
            segs.append((day_now, feat, line, wid[k], 1.0))
            heads.append((feat, line[-1], wid[k]))
    for _, feat, line, w, a in sorted(segs, key=lambda s: s[0]):
        cv2.polylines(bufs[feat], [np.round(line * 16).astype(np.int32)], False,
                      int(round(255 * a)), max(1, int(round(w))), cv2.LINE_AA, shift=4)
    for feat, h, w in heads:
        cv2.circle(bufs[feat], tuple(np.round(h * 16).astype(int)), int(round(16 * (w + 1.5))),
                   255, -1, cv2.LINE_AA, shift=4)
    return bufs


def composite(back_rgb, bufs):
    out = back_rgb.copy()
    for feat, b in bufs.items():
        a = (b.astype(np.float32) / 255.0)[..., None]
        out = out * (1 - a) + COL[feat] * a
    return out


def backdrop(lo, size=SIZE):
    up = cv2.resize(lo, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = color.apply_ramp(tone.percentile_clip(up, limits=BACK_LIM).image, BACK_RAMP)
    rgb[radius_grid(size) > 1.0] = NIGHT
    return rgb


def date_label(img, day, size=SIZE):
    t = T0 + pd.Timedelta(days=day)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.putText(mask, f"{t.year}  {t.month:02d}", (int(0.04 * size), int(0.96 * size)),
                cv2.FONT_HERSHEY_SIMPLEX, size / 1600, 255, max(1, size // 1000), cv2.LINE_AA)
    a = (mask.astype(np.float32) / 255.0)[..., None]
    img[:] = img * (1 - a) + np.array([0.55, 0.53, 0.5], np.float32) * a


def frames(archive, day_start=0.0, day_end=None, step=1.0 / FRAMES_PER_DAY, size=SIZE):
    """Yield (day, rgb) for the film: rolling darkest pass + fading tracks."""
    ids = archive.sample_ids(wavelength=193)
    times = [(pd.Timestamp(archive.row(i)["time"]) - T0).total_seconds() / 86400 for i in ids]
    day_end = day_end if day_end is not None else times[-1] + 1
    window, j, back = deque(), 0, None
    lo = None
    for day in np.arange(day_start, day_end, step):
        changed = False
        while j < len(ids) and times[j] <= day:
            window.append((times[j], archive.frame(ids[j], 193).data))
            j += 1
            changed = True
        while window and window[0][0] < day - WINDOW_DAYS:
            window.popleft()
            changed = True
        if changed and window:
            lo = np.min(np.stack([w[1] for w in window]), 0)
            back = backdrop(lo, size)
        if back is None:
            continue
        img = composite(back, draw_tracks(day, size, size / SIZE))
        date_label(img, day, size)
        yield day, img


def encode(gen, path, size=SIZE):
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{size}x{size}", "-r", str(FPS), "-i", "-", "-vf",
           "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow",
           "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    for _, img in gen:
        proc.stdin.write(np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8).tobytes())
        n += 1
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return n


LEDGER = [
    ("model detections", "transform", dict(run="unet_7ch_scratch", threshold="run's chosen 0.4",
     min_area="SPoCA minima (CH 3000, AR 1500 arcsec^2)", note="predictions, not labels")),
    ("spherical centroids", "transform", dict(weight="1/mu", frame="Carrington, B0/L0 from sunpy")),
    ("tracking", "transform", dict(rotation="Snodgrass magnetic rate", gate_ar="4 + 1/day deg",
     gate_ch="7 + 1.5/day deg", max_miss_days=6)),
    ("trail fade", "transform", dict(half_life_days=HALF_LIFE, width="0.35 + 0.65*alpha")),
    ("arcs", "addition", dict(note="segments drawn along the latitude circle between observed "
                                   "positions (lat, lon, B0 interpolated)")),
    ("growing segment", "addition", dict(note="head interpolated linearly between observed "
                                              "positions of the same track")),
    ("head dots", "addition", dict(note="marks each live feature's current position")),
    ("backdrop", "transform", dict(window_days=WINDOW_DAYS, channel=193, limits=BACK_LIM,
     note="rolling per-pixel minimum, deliberately dim")),
    ("date label", "addition", dict(note="year and month, bottom left")),
]

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sketch"
    archive = SolarArchive(CACHE)
    with Studio("tracks").run(mode, params={"half_life": HALF_LIFE, "fpd": FRAMES_PER_DAY,
                                             "tracks": TRACKS_PATH, "cache": CACHE}) as run:
        run.data("SolarSight archive 2012-2015", detections=int(len(tr)),
                 tracks=int(tr.track_id.nunique()))
        for step, kind, kw in LEDGER:
            run.ledger.record(step, kind=kind, **kw)
        if mode == "sketch":
            picks = set(np.linspace(30, 1430, 12).astype(int))
            imgs, labels = [], []
            for day, img in frames(archive, step=1.0, size=1024):
                if int(day) in picks:
                    imgs.append(img); labels.append(str((T0 + pd.Timedelta(days=day)).date()))
            review.contact_sheet(imgs, labels, columns=4).save(run.path("frames.png"))
        elif mode == "still":
            S = 4096
            lo = None
            for sid in archive.sample_ids(wavelength=193):
                f = archive.frame(sid, 193).data
                lo = f if lo is None else np.minimum(lo, f)
            back = backdrop(lo, S)
            run.ledger.record("still backdrop", kind="transform", note="four-year minimum, 193 A, dim")
            early, late = color.to_oklab("#cf7a2c"), color.to_oklab("#4f80b8")
            canvas = back.copy()
            # coronal holes first, faint and neutral
            for feat, alpha in (("coronal_hole", 0.20),):
                m = np.zeros((S, S), np.uint8)
                for pts in TRACKS.values():
                    if pts[0, 4] != feat:
                        continue
                    lat, lon, b0 = (pts[:, j].astype(float) for j in (5, 6, 7))
                    for i in range(1, len(pts)):
                        line = arc(lat[i-1], lon[i-1], b0[i-1], lat[i], lon[i], b0[i], 1.0, S)
                        cv2.polylines(m, [np.round(line * 16).astype(np.int32)], False, 255,
                                      max(1, int(round(pts[i, 3] * S / SIZE * 0.6))), cv2.LINE_AA, shift=4)
                a = alpha * (m.astype(np.float32) / 255)[..., None]
                canvas = canvas * (1 - a) + np.array([0.62, 0.68, 0.76], np.float32) * a
            # active regions in monthly layers, coloured by date, screened
            ar = {tid: pts for tid, pts in TRACKS.items() if pts[0, 4] == "active_region"}
            months = sorted({int(pts[0, 0] // 30.44) for pts in ar.values()})
            span = max(months)
            for mo in months:
                m = np.zeros((S, S), np.uint8)
                for pts in ar.values():
                    if int(pts[0, 0] // 30.44) != mo:
                        continue
                    lat, lon, b0 = (pts[:, j].astype(float) for j in (5, 6, 7))
                    for i in range(1, len(pts)):
                        line = arc(lat[i-1], lon[i-1], b0[i-1], lat[i], lon[i], b0[i], 1.0, S)
                        cv2.polylines(m, [np.round(line * 16).astype(np.int32)], False, 255,
                                      max(1, int(round(pts[i, 3] * S / SIZE * 0.7))), cv2.LINE_AA, shift=4)
                f = mo / span
                lab = np.array([0.74, *(1.25 * ((1 - f) * early[1:] + f * late[1:]))])
                rgb = color.oklab_to_srgb(color.gamut_map(lab)).astype(np.float32)
                a = 0.24 * (m.astype(np.float32) / 255)[..., None]
                canvas = 1 - (1 - canvas) * (1 - a * rgb)
            run.ledger.record("still colour", kind="transform", active_regions="date of first "
                              "detection, ochre 2012 -> blue 2015, screened at 0.24",
                              coronal_holes="neutral blue-grey at 0.20")
            run.save_png("tracks_still.png", canvas, dpi=300)
            review.review_set(canvas, run.path("review"))
        elif mode == "film":
            n = encode(frames(archive), run.path("tracks.mp4"))
            print("frames", n, "seconds", n / FPS)
