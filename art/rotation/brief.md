# Brief: Rotation (a year of 171 A with the models' outlines)

## Why

The rolling-window films stack many days into each frame; the repetition hides what the
models do. This piece shows the Sun as AIA saw it, turning smoothly at one rotation per minute
for a year, with what the models find drawn over it: coronal holes, active regions and
filaments, detected from all seven EUV channels, outlined on the 171 A image.

## Rule (draft)

Every film frame is the Sun at 171 A at that moment (JSOC AIA synoptic: level 1.5, 1024 px,
DN/s corrected for degradation), in AIA's 171 false colour, one tone curve for the whole film.
Over it, the outlines of the models' detections, carried by differential rotation between
model runs. Film clock: 30 fps, 60 s per 27.2753-day synodic rotation (one frame every
21.8 min of solar time; ~1.4 px of motion per frame at disk centre).

## Data

- 171 A: JSOC synoptic FITS, 2-min cadence (the finest synoptic cadence; 1-min would need
  4096 px level-1 files, ~5 TB a year). Full dynamic range, no 8-bit floor or ceiling.
- Outlines (pilot): stored daily-sweep predictions (`unet_7ch_scratch` for coronal holes and
  active regions, 512 px; three-run filament ensemble, 1024 px). Model predictions, not
  labels. Option: run the models every 1-3 h on synoptic seven-channel inputs (needs a
  domain check against the Helioviewer-trained inputs).

## Mapping

| Data | Visual |
|---|---|
| 171 A DN/s (degradation-corrected), log | lightness through sdoaia171 (convention; EUV has no colour) |
| Model detection (thresholded probability) | 1.6 px outline, dark 4 px halo; cyan coronal hole, magenta active region, mint filament |
| Time | film time, 1 rotation per minute |
| Filament model's validity (labels within 70 deg of central meridian) | filament outlines fade 60-70 deg |

Mode: documentary (images), interpretive overlay (model predictions, named as such).

## Ledger plan

- selection: synoptic files, QUALITY bits excluded as in the training cache QC;
- transform: DN/EXPTIME, degradation (aiapy V10), log tone, sdoaia171;
- repair: gap frames from neighbours rotated to the film time (each within 12 h);
- addition: outlines between model runs (rotated and blended; exact at run times).

## Format

1024 x 1024, 30 fps, H.264 (and ProRes master), one year = 24,105 frames = 13.4 min.

## The long film (chosen 2026-11-23)

Cycle 25 maximum, 2024-01-01 to 2026-01-01, as a triptych (active regions on 171 A | coronal
holes on 193 A | filaments on 304 A), 30 fps, 30 s per rotation (each frame 43.6 min of the
Sun, four synoptic frames averaged): 24,100 frames, 13.4 min. Outlines: the models' daily
predictions on the daily sweep, carried by rotation. Degradation: none after mid-2020 (the
official table is flat from 2020-06-01); one tone per channel set from the 2024-25 data.
Pipeline: `stack.py` (fetch, compose, store month by month) then `film.py` (render, encode).

## Two panels (2026-12-06)

The filament model was removed from the project (it did not make the coronal-hole model more
accurate: report §12.2; code and runs in git history at 640dbc0), so the film lost its 304 A
filament panel and became two panels, active regions on 171 A | coronal holes on 193 A,
centred at the same 1280 px. The reel lost its filament section (GONG H-alpha outlines carried
onto AIA 304) and its 304 A single-Sun pass (~83 s instead of ~108 s). The filament rows of
the mapping above and the ensemble under Data are history; renders made before this date show
three panels.
