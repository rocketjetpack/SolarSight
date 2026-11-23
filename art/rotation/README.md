# Rotation: runbook

The long film: cycle 25 maximum (2024-2025) as a 16:9 triptych (active regions on 171 Å,
coronal holes on 193 Å, filaments on 304 Å) at 2 rotations per film minute, with the models'
outlines carried across the disks, the unrolled Sun (193 Å) in the top band and captions
below. Concept, decisions and iterations: `brief.md`, `journal.md`.

Run everything from the repository root with `.venv/bin/python`. Each render is a Studio run in
`outputs/art/rotation/<run-id>/` holding `run.json` (parameters, git state, ledger),
`sketch.py` and `sources/` (every `.py` of this folder, so the modules a run imported are kept
with it).

## From nothing to the film

| Step | Command | Makes | Time / size |
|---|---|---|---|
| 1. Daily sweep (Helioviewer, all 7 channels, ~00 UT) | `scripts/fetch_daily_frames.py`, `scripts/build_daily_cache.py` | `data/processed/daily_v1` | days; ~50 GB raw |
| 2. Daily model predictions | `scripts/daily_inference.py --run runs/unet_7ch_scratch`; `scripts/daily_inference.py --name filament_1024_ensemble --run runs/filament_unet_scratch_1024 runs/filament_1024_lr5e4_s43 runs/filament_1024_lr5e4_s44` | `daily_v1/predictions_*.npy` | minutes on the GPU |
| 3. Synoptic stacks (JSOC, 4 frames per film frame, averaged; raw deleted per month) | `art/rotation/stack.py --start 2024-01 --end 2026-01 --fps 30 --rot 30` | `data/processed/rotation/30fps-30s/<wl>/<YYYY-MM>.npy` | ~12 min/month; ~6 GB/month |
| 4. Outline fields | built on first use by `film.py` (or `outlines.load(..., field_cache=)`) | `data/processed/rotation/fields/<sample>.npy` | ~4 min; 18 GB |
| 5. Film | `art/rotation/film.py --start 2024-01-01 --end 2026-01-01 --name cycle25` (`--detail '171=0.3,193=0.3,304=0.2'` for the local-detail option) | run dir: `<name>.mp4` (4K), `<name>-1080p.mp4`; segments in `outputs/art/rotation/segments/` | ~2.3 h |

Optional:
- `art/rotation/mock_frame.py <time> [--band=timeline|butterfly|unrolled]`: one 16:9 frame from
  the stacks, for layout checks; `areas.py` makes the timeline's daily areas.
- `art/rotation/pilot.py`: the 2015 pilot (single-channel films and stills, 3:1 triptych) from
  raw synoptic files (`scripts/fetch_aia_synoptic.py`).
- 4096 px frames for larger renders (single Sun at 4K, print):
  `scripts/fetch_helioviewer_jp2.py --start 2024-01 --end 2026-01 --wavelengths 171 --clock
  data/processed/rotation/30fps-30s --per-frame 1 --purpose ...` (~26 GB per channel).

Downloads go through `solarsight.data.download.Downloader`: parallel workers under one
throughput limit (`--max-mbps`; JSOC default 40 MB/s, Helioviewer 20 MB/s), resumable, each file
checked before it lands. Sources: `solarsight.data.aia_synoptic` (JSOC synoptic FITS),
`solarsight.data.helioviewer_archive` (Helioviewer's static JP2 tree).

## What is not in the repository

- **Model checkpoints** (`runs/*/best.pt`): local only (too large for GitHub). Without them,
  step 2 cannot be redone; the stored predictions (`daily_v1/predictions_*`) are then the
  record of what the models saw.
- **Data** (`data/raw`, `data/processed`): re-derivable from the public archives by steps 1-4.
- **Fonts**: the key, captions and date use Fira Sans (installed in `~/.local/share/fonts`);
  without it the text falls back to matplotlib's DejaVu Sans and the film looks different.
- **Degradation**: aiapy's V10 table (`data/calibration/`), flat after 2020-06-01 (as is the
  current table on JSOC): no correction after mid-2020; tone curves are set from the film's
  own span.

## Code here

| File | Role |
|---|---|
| `stack.py` | fetch and compose month stacks (`frames.compose`), delete raw |
| `film.py` | render the 16:9 triptych film (tape for the unrolled band, segments, joins, 1080p copy) |
| `look.py` | tone (shoulder, optional detail), outlines' strokes, captions, date, timeline and unrolled bands |
| `outlines.py` | the models' daily outlines as signed-distance fields, carried by rotation |
| `derotate.py` | differential rotation (Howard 1990) of disk coordinates |
| `frames.py` | which synoptic files stand for a film frame; gap fill |
| `bands.py`, `mock_frame.py`, `areas.py` | top-band alternatives and single-frame checks |
| `pilot.py` | the 2015 pilot |
