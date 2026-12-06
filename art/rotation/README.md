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
| 5. Film | `art/rotation/film.py --start 2024-01-01 --end 2026-01-01 --name cycle25` (`--detail '171=0.3,193=0.3,304=0.2'` for the local-detail option; `--tones-from <run>/run.json` to keep an earlier run's tones, e.g. after repairing a stack, so its segments are reused) | run dir: `<name>.mp4` (4K), `<name>-1080p.mp4`; segments in `outputs/art/rotation/segments/` | ~2.3 h |

Short film (~108 s, 4K): `art/rotation/reel.py --tones-from <cycle25 run>/run.json` (`--stills` renders one frame per beat first); needs the stacks, the outline fields, the 4096 shard store for the single-Sun span, and for the filament section the MAGFiLO records, the GONG JPEGs (`data/raw/gong/magfilo/`) and the `magfilo_v1` cache.

Optional:
- `art/rotation/mock_styles.py [time]`: one frame of each presentation style (the film's own
  frame via `film.render`, for layout checks).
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
| `film.py` | render the 16:9 triptych film (tape for the unrolled band, segments, joins, 1080p copy); `film.setup(start, end, ...)` prepares a frame's data for other scripts (reel, mock_styles) |
| `look.py` | tone (shoulder, optional detail), outlines' strokes, probability glow and contour, captions, date, unrolled band |
| `outlines.py` | the models' daily outlines as signed-distance fields, carried by rotation |
| `derotate.py` | differential rotation (Howard 1990) of disk coordinates (`view`/`carry`: one grid, many sources) |
| `frames.py` | which synoptic files stand for a film frame; gap fill (`fill`, also used by `hires.py`) |
| `mock_styles.py` | single-frame mock-ups of presentation styles |
| `hires.py` | film frames from the 4096 px JP2 shard store (decode, DN/s, QUALITY gaps filled) |
| `single.py` | the single Sun at 4K, one channel (style 2) |
| `explain.py` | the coronal-hole / active-region U-Net's real inputs, feature maps and outputs on one day |
| `reel.py` | the short film: title, the model on one day, what the filament network learned from (GONG Hα outlines carried onto AIA 304), 15 s triptych, 30 s single Sun 171 -> 193 -> 304, credits |

## Storage

Working data stays on local disk (fast, not backed up); bulk and expensive-to-rebuild data
goes to Ceph (`/mnt/ceph/users/<me>/solarsight/`), never to `/mnt/home`.

- Large files (the monthly stacks, checkpoints): `scripts/archive_data.py copy <dir> --to <ceph
  dir>`: copied unchanged, verified by SHA-256, `ARCHIVE.json` records the hashes.
- Trees of small files (raw JP2/FITS): `scripts/archive_data.py pack <dir> --to <ceph dir>
  --depth N`: zip shards, members stored uncompressed (`solarsight.data.shards`), one manifest
  row per file; read any file with `ShardStore(dir).read("<shard>/<member>")`.
- 4096 px frames: `scripts/fetch_helioviewer_jp2.py ... --store <ceph dir>` writes them straight
  into shards `aia_<wl>_<YYYY-MM>`; decode with `decode_jp2(bytes, reduce=1)` (2048 px).
- `scripts/archive_data.py verify <dir>` re-checks a store or a copy. Local files are only
  deleted with `--delete-local`, after verification.

## Known issues (to explore)

### Pointing jerks in the triptych (found 2026-11-24, not fixed)

All three Suns jump together for a frame or a few, in the rendered `cycle25` film. Measured
on the film itself: each panel's frame-to-frame phase-correlation shift (1080p film scaled to
960 px wide, inner 280 px of each panel), minus a 31-frame running median (the steady
rotation); a pointing error moves all three panels at once, so take the minimum over panels.
Before the fix: 38 frames over 0.3 px, 18 over 0.5 px, 1 over 1 px (at 960 px).

1. **Quarterly, a few hours mid-day UT** (likely scheduled spacecraft manoeuvres;
   unconfirmed): 2024-01-10, 04-10, 07-24, 10-02; 2025-01-15, 07-23, 10-01. JSOC synoptic
   level-1.5 files have the disk 12-24 px (1024 scale) off the header centre while QUALITY is
   clean; the shutter average of differently offset files doubles the limb; gap fills on either
   side inherit part of the offset. Worst: 2024-01-10 21:06, ~14 px at 4K in one frame.
2. **Daily one-frame twitch, ~2 px at 4K, 06:40-08:50 UT**, on runs of days in late January
   and late July / early August (both years). Same weeks and hours as the near-empty
   Helioviewer 4096 JP2s rejected by the fetcher (e.g. 07:19 UT daily, 2024-01-17..31). Cause
   unknown.

Ideas, roughly in order of effort:

- **Detect** frames whose pointing differs from their neighbours: phase-correlate each stack
  frame against its neighbours (k-1, k+1) carried to its time by differential rotation
  (`derotate.warp`), on-disk only, median over the three channels (solar activity differs by
  channel, pointing doesn't). For multi-frame events, back it with a limb fit on 304 Å
  (steepest outward drop on ~720 rays in 0.92-1.08 R, robust circle fit): clean on the quiet
  disk (median 0.24 px at 1024) and finds the quarterly events, but too noisy for the 2 px
  twitches; the 171 and 193 limbs are too soft (+-2-4 px).
- **Repair**, choose one:
  - refill flagged frames from good neighbours within 12 h (as other gaps; simplest; loses
    those frames' own data, invisible at 30 fps);
  - shift flagged frames back by the measured offset (keeps the data; cannot undo a doubled
    limb from averaging);
  - re-fetch the raw synoptic files for the flagged windows (small) and register each file by
    its own limb before the shutter average (most faithful).
- **Flag independently of the images**: query JSOC level-1 metadata for the pointing and
  spacecraft-mode keywords (e.g. ACS_MODE, SAT_Y0/SAT_Z0) or SDO's manoeuvre calendar, to
  confirm the cause and catch events the image tests miss.
- **Find the daily twitch's cause**: read the raw synoptic headers around 07-09 UT on, e.g.,
  2024-01-26 and the near-empty JP2s at 07:19 UT.
- **Re-render** only the affected months with `film.py --tones-from <run.json>` (about 10
  months, ~1 h), then re-run the film measurement: no all-panel jumps over ~0.3 px.
- **The single-Sun film** (`single.py`) reads Helioviewer frames of the same spacecraft: add
  the same check there. Its May 2024 test has no jumps (steady 1.1-1.3 px per frame at 960 px).

### Other open points

- The 4096 shards miss 327 rejected near-empty files and 53 frame times with no file: the
  fetcher could fall back to the next-nearest good file (36 s cadence) and rewrite only the
  affected shards.
- Helioviewer frames set QUALITY bit 30 on every frame (not excluded); some also carry
  excluded bits (non-science mode, calibration, missing data), which `single.py` treats as
  gaps.
- The single-Sun test uses one frame per film frame (no shutter average) and covers two weeks
  in 15 s; half speed (60 s per rotation) would let the 4K detail be seen, still with real
  frames (`--per-frame 2` in the fetcher).

## Removed (2026-11-24)

The 2015 pilot (`pilot.py`, the 3:1 triptych from raw synoptic files) and the top-band
explorations (`mock_frame.py`, `bands.py`: the butterfly band and the first unrolled strip;
`areas.py` and `look.timeline`: the two-year timeline) were superseded by `stack.py` +
`film.py` and the unrolled strip (`film.build_tape`). Their runs keep copies of them
(`outputs/art/rotation/<run>/sources/`), as does git history.
