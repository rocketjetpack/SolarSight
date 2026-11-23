# Art pieces

Data-driven artwork made from SolarSight's data and models, with the data-art skill
(`.claude/skills/data-art/`) and the `solarsight.art` toolkit.

| Piece | Form | Folder | Made from |
|---|---|---|---|
| **Darkest Pass** | still | [`darkest-pass/`](darkest-pass/) | 193 Å, per-pixel minimum over half a rotation (Aug-Sep 2015) |
| **Seven Passes** | still (~26 in) + build-up loop | [`seven-passes/`](seven-passes/) | the same window in all seven AIA channels |
| **When** | still | [`years/`](years/) | per-pixel maximum over 2012-2015, coloured by date |
| **Script** | still | [`years/`](years/) | every labelled coronal hole of 2012-2015, in date order |
| **Drift** | film (2 versions) | [`tracks/`](tracks/) | the model's detections tracked across the disk, 2012-2015 and 2010-2026 |
| **Skein** | still | [`tracks/`](tracks/) | four years of those tracks at once |
| **Wings** | still (30 × 10 in) | [`tracks/`](tracks/) | the butterfly diagram drawn by the model's detections, 2010-2026 |
| **Extremes** (Darkest Pass and When, corrected, and variations: Brightest Pass, Darkest When, new windows and channels) | stills | [`extremes/`](extremes/) | per-pixel minimum or maximum over a window, censoring-aware, in degradation-corrected brightness |
| **Rotation** (in progress) | film, 16:9 4K (+1080p) | [`rotation/`](rotation/) | cycle 25 maximum (2024-2025) in 171, 193 and 304 Å at two rotations a minute, with the models' outlines and the unrolled Sun; JSOC synoptic data. Runbook: [`rotation/README.md`](rotation/README.md) |

## Conventions

- Run every script from the repository root (`.venv/bin/python art/<piece>/<script>.py`).
- Renders go to `outputs/art/<piece>/<run-id>/` (git-ignored), each with a `run.json` holding
  parameters, data ids, git revision and a copy of the script that made it.
- In each folder: `brief.md` (the concept and the decisions behind it), `journal.md` (the
  iterations and what each review showed), `statement*.md` (title, statement, colophon).

## Data the pieces need

- Downloads go through `solarsight.data.download.Downloader` (parallel, one MB/s limit,
  resumable): `scripts/fetch_aia_synoptic.py` (JSOC synoptic FITS) and
  `scripts/fetch_helioviewer_jp2.py` (Helioviewer's 4096 px JP2 archive). Each render keeps a
  copy of every `.py` in its piece folder (`<run>/sources/`).

- `data/processed/scss_net_v2`: the 2012-2015 training cache (Darkest Pass, Seven Passes,
  When, Script, the 2012-2015 tracks), read through `solarsight.art.sources.SolarArchive`.
  Native-resolution pieces also read the frame store `data/raw/helioviewer`.
- `data/processed/daily_v1` and its `predictions_unet_7ch_scratch.npy` (the 2010-2026 daily
  sweep: `scripts/fetch_daily_frames.py`, `scripts/build_daily_cache.py`,
  `scripts/daily_inference.py`): the full-mission Drift and Wings.
- `runs/unet_7ch_scratch/best.pt`: the coronal-hole / active-region model behind the tracks
  pieces. Checkpoints are not in git (they're too large for GitHub); this one exists only
  in the local `runs/` folder.

## Removed

The films *The Narrows* (`art/passage/`) and *The Turning* (`art/turning/`), and exploration
sketches that didn't become pieces, were removed on 2026-11-22. They are in git history up to
commit `80d3918`; their renders remain in `outputs/art/` locally.
