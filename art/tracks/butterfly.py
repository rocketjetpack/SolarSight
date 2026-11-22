"""Wings: Maunder's butterfly diagram, drawn by the model's detections, 2010-2026.

Every detection becomes a dot at its date (x) and heliographic latitude (y):
active regions warm, coronal holes cool and fainter. Dots are screened, so dense places
glow. Nothing else is drawn except a hairline at the equator.

Run (repo root): .venv/bin/python art/tracks/butterfly.py [sketch|final]
"""

import sys

import cv2
import numpy as np
import pandas as pd

from solarsight.art import color, review
from solarsight.art.studio import Studio

MODE = sys.argv[1] if len(sys.argv) > 1 else "sketch"
SCALE = 0.25 if MODE == "sketch" else 1.0
W, H = int(9000 * SCALE), int(3000 * SCALE)
LAT_MAX = 75.0
MARGIN = int(150 * SCALE)
NIGHT = np.array(color.hex_to_rgb("#07060b"), np.float32)
AR = np.array(color.hex_to_rgb("#f0b65e"), np.float32)
CH = np.array(color.hex_to_rgb("#7fa8d8"), np.float32)

tr = pd.read_parquet("outputs/art/tracks/tracks_daily.parquet").sort_values("time")
T0, T1 = tr.time.min().normalize(), tr.time.max().normalize() + pd.Timedelta(days=1)
span = (T1 - T0).total_seconds()


def xy(t, lat):
    x = MARGIN + (W - 2 * MARGIN) * ((t - T0).dt.total_seconds().to_numpy() / span)
    y = H / 2 - (H / 2 - MARGIN) * (lat.to_numpy() / LAT_MAX)
    return np.stack([x, y], -1)


def layer(feature, radius_px, alpha):
    """One soft dot per detection at (date, latitude), radius ~ sqrt(true area); screened."""
    buf = np.zeros((H, W), np.float32)
    sub = tr[tr.feature == feature]
    amax = sub.area_true_px.quantile(0.98)
    pts = xy(sub.time, sub.lat)
    rad = np.maximum(1.0, radius_px * np.sqrt(np.clip(sub.area_true_px.to_numpy() / amax, 0, 1)))
    for r in np.unique(np.round(rad * 2) / 2):  # draw dots of equal size together
        sel = np.round(rad * 2) / 2 == r
        stamp = np.zeros((H, W), np.uint8)
        for x, y in pts[sel]:
            cv2.circle(stamp, (int(round(x * 16)), int(round(y * 16))), int(round(r * 16)),
                       255, -1, cv2.LINE_AA, shift=4)
        buf = 1 - (1 - buf) * (1 - alpha * stamp / 255.0)
    return buf


with Studio("tracks").run(f"wings-{MODE}", params={"W": W, "H": H, "lat_max": LAT_MAX}) as run:
    run.data("daily tracks 2010-2026", tracks=int(tr.track_id.nunique()),
             detections=int(len(tr)))
    run.ledger.record("axes", kind="transform", x="date, linear", y="heliographic latitude, "
                      f"linear, +-{LAT_MAX} deg", note="no ticks or labels; equator hairline")
    run.ledger.record("dots", kind="transform", note="one soft dot per detection at (date, "
                      "latitude); radius ~ sqrt(true area); screened (AR 0.45, CH 0.30)")
    a_ch = layer("coronal_hole", 7 * SCALE + 0.5, 0.30)
    a_ar = layer("active_region", 6 * SCALE + 0.5, 0.45)
    img = np.empty((H, W, 3), np.float32)
    img[:] = NIGHT
    for a, col, gain in ((a_ch, CH, 0.75), (a_ar, AR, 1.0)):
        img = 1 - (1 - img) * (1 - gain * a[..., None] * col)
    eq = int(round(H / 2))
    img[eq, MARGIN:W - MARGIN] = img[eq, MARGIN:W - MARGIN] * 0.6 + 0.4 * np.array([0.5, 0.48, 0.45])
    run.save_png(f"wings_{MODE}.png", img, dpi=300)
    if MODE == "sketch":
        review.contact_sheet([img], ["Wings sketch"], columns=1).save(run.path("sheet.png"))
    else:
        review.review_set(img, run.path("review"))
