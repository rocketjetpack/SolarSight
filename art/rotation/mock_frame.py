"""One 16:9 frame of the long film at a given time, for checking the layout before a render.

Uses that month's stacks (stack.py) and cached outline fields; tones from the month alone (the
film sets them from its whole span, so the final frame can differ slightly in tone). The top
band is one of: `timeline` (the models' daily areas, look.timeline), `butterfly`, `unrolled`
(bands.py).

    python art/rotation/mock_frame.py 2024-05-10T12:00 [name] [--band timeline|butterfly|unrolled]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "art/rotation")
import look  # noqa: E402
import outlines as ol  # noqa: E402
from derotate import Disk  # noqa: E402

from solarsight.art.extremes import degradation_factors  # noqa: E402

ROOT = Path("data/processed/rotation/30fps-30s")
RULES = {171: (-0.24, 0.01, 1.4), 193: (0.0, 0.06, 1.5), 304: (-0.25, 0.11, 1.4)}
SPAN = (pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC"))
OUT = Path("outputs/art/rotation/mockups")


def film_time(when: pd.Timestamp) -> pd.Timestamp:
    clock = json.loads((ROOT / "clock.json").read_text())
    epoch, dt = pd.Timestamp(clock["epoch"]), pd.Timedelta(minutes=clock["dt_minutes"])
    return epoch + int(round((when - epoch) / dt)) * dt, int(round((when - epoch) / dt))


def base(when: pd.Timestamp) -> tuple[np.ndarray, pd.Timestamp, dict]:
    """The canvas without the top band: panels and captions. Also returns the tones used."""
    t, k = film_time(when)
    preds = ol.load(t - pd.Timedelta(days=1), t + pd.Timedelta(days=1),
                    field_cache="data/processed/rotation/fields")
    s = look.PANEL / 1024
    on = np.hypot(*Disk(1024, 511.5, 511.5, 400).coords()) < 0.98
    canvas = np.zeros((look.CANVAS_H, look.CANVAS_W, 3), np.float32)
    tones = {}
    for i, p in enumerate(look.TRIPTYCH):
        wl, features = look.VERSIONS[p]
        index = pd.read_parquet(ROOT / str(wl) / f"{t:%Y-%m}.parquet").set_index("k")
        stack = np.load(ROOT / str(wl) / f"{t:%Y-%m}.npy", mmap_mode="r")
        deg = float(np.log10(degradation_factors(wl, [t.to_pydatetime()])[0]))
        pick = range(0, len(index), max(1, len(index) // 24))
        p0, p999 = np.percentile(np.concatenate([np.asarray(stack[j], np.float32)[on][::4]
                                                 for j in pick]) - deg, [0.5, 99.9])
        dl, dh, g = RULES[wl]
        tones[wl] = (p0 + dl, p999 + dh, g)
        meta = index.loc[k]
        v = np.asarray(stack[index.index.get_loc(k)], np.float32) - deg
        v = cv2.resize(v, (look.PANEL, look.PANEL), interpolation=cv2.INTER_CUBIC)
        big = Disk(look.PANEL, (meta.cx + .5) * s - .5, (meta.cy + .5) * s - .5,
                   meta.radius * s)
        img = look.overlay(look.tone(v, wl, tones[wl]), t, big, features, preds, scale=s)
        canvas[look.PANEL_TOP:look.PANEL_TOP + look.PANEL,
               i * look.PANEL:(i + 1) * look.PANEL] = img * look.edge_fade()[..., None]
    canvas[look.PANEL_TOP + look.PANEL:] = look.captions([look.VERSIONS[p]
                                                          for p in look.TRIPTYCH])[1]
    return canvas, t, tones


def save(canvas: np.ndarray, name: str) -> Path:
    im = Image.fromarray(np.rint(np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / f"{name}-4k.png")
    im.resize((1920, 1080), Image.LANCZOS).save(OUT / f"{name}-1080p.png")
    return OUT / f"{name}-1080p.png"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    band = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--band=")), "timeline")
    when = pd.Timestamp(args[0] if args else "2024-05-10T12:00", tz="UTC")
    name = args[1] if len(args) > 1 else f"{band}-{when:%Y-%m-%d}"
    canvas, t, tones = base(when)
    if band == "timeline":
        areas = pd.read_parquet("data/processed/rotation/areas_daily.parquet")
        canvas = look.draw_timeline(canvas, t, look.timeline(areas, *SPAN))
    else:
        import bands

        canvas = getattr(bands, band)(canvas, t, SPAN, tones)
    canvas = look.stamp(canvas, t, look.DATE_SIZE, look.TIMELINE_DATE_TOP)
    print(save(canvas, name), t)
