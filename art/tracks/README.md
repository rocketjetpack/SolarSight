# Drift, Skein and Wings

Three pieces from the model's own detections (predictions of `runs/unet_7ch_scratch`, not
labels): each coronal hole and active region found on a day is reduced to a centroid on the
sphere, and centroids are linked into tracks as the Sun carries them across the disk.
Concept: [`brief.md`](brief.md).

- **Drift** (film): every tracked feature leaves a fading line (30-day half-life) over a dim
  rolling darkest pass. Two versions: 2012-2015 (2 frames per day) and 2010-2026 (1 frame
  per day). [`statement_drift.md`](statement_drift.md)
- **Skein** (still): all four years of 2012-2015 tracks at once.
  [`statement_skein.md`](statement_skein.md)
- **Wings** (still): Maunder's butterfly diagram drawn by the detections, 2010-2026.
  [`statement_wings.md`](statement_wings.md)

## Regenerate

2012-2015 (the 868 SCSS-Net dates):

```
.venv/bin/python art/tracks/detect.py      # model detections -> outputs/art/tracks/detections.parquet
.venv/bin/python art/tracks/track.py       # link into tracks -> outputs/art/tracks/tracks.parquet
PYTHONPATH=art/tracks .venv/bin/python art/tracks/render.py film    # Drift (also: sketch)
PYTHONPATH=art/tracks .venv/bin/python art/tracks/render.py still   # Skein
```

2010-2026 (the daily sweep; needs `data/processed/daily_v1` and its stored predictions from
`scripts/daily_inference.py`):

```
.venv/bin/python art/tracks/validate_daily.py     # check the model across the mission first
.venv/bin/python art/tracks/detect_daily.py       # -> outputs/art/tracks/detections_daily.parquet
.venv/bin/python art/tracks/track.py outputs/art/tracks/detections_daily.parquet outputs/art/tracks/tracks_daily.parquet
TRACKS=outputs/art/tracks/tracks_daily.parquet CACHE=data/processed/daily_v1 FRAMES_PER_DAY=1 \
  PYTHONPATH=art/tracks .venv/bin/python art/tracks/render.py film   # Drift, full mission
.venv/bin/python art/tracks/butterfly.py final    # Wings (also: sketch)
```

`review_film.py <run_dir>` pulls review stills from an encoded film and stamps the colophon.
`validate_daily.py` reproduces the solar cycle from the detections (active regions per day,
their mean latitude, the polar share of coronal holes) before anything is rendered from them.

Needs `runs/unet_7ch_scratch/best.pt` (local only; checkpoints are not in git).
Renders and intermediate tables: `outputs/art/tracks/`.
