# Journal: Cycles (2010-2026 sketches)

Runs live in `outputs/art/cycles/<run-id>`. Quick-sketch scale for four concepts (A, B, C, F);
see `brief.md`. Shared inputs: `extract.py` (193 Å central-meridian strips, thumbnails,
half-rotation minima, yearly medians; 5,919 days, 442 half-rotations, 17 years) and the
models' daily predictions (`scripts/daily_inference.py`: `unet_7ch_scratch` for coronal holes
and active regions; `filament_512_lr5e4_s42` for filaments, run 2026-11-22).

## 2026-11-22 — first pass

- **A, Bartels Wheel** (`wheel-3000-lat90-2010-2026`): reads as a vinyl record. ~215 turns in
  3000 px leaves ~7 px per turn for 180 deg of latitude; no recurrence visible. A faint cross
  along the axes (angle sampling aliasing). Missing days are white arcs that read as scratches.
- **B, Two Cycles** (`slits-h1200-lat90`): vertical day-to-day streaks hide everything; the
  wavy top and bottom edges are the annual B0 swing hiding each pole in turn (true; keep).
- **F, Darkness catalogue** (`darkness-160`): off-disk corona not masked; its minimum fills
  every tile's corners with dark squares and washes out the 2017-2021 rows.

## 2026-11-22 — second pass (one change each)

- **A**: 2x supersampling (cross mostly gone), latitude +-60, cycle 24 only
  (`wheel-3000-lat60-2010-2019-ss2`): still a record. Then the recurrence test, one value per
  longitude per turn (mean over |lat| <= 40) (`wheel-band-3000-lat40-2010-2026-ss2`): wood
  grain, with bright and dark patches persisting across neighbouring turns, which is the
  27-day recurrence. Weak: 0.5 deg sampling is blocky at the rim (~13 px per sample); needs
  finer longitude steps and a 10,000+ px canvas; needs a caption.
- **B**: 27-day rolling median per latitude (`slits-h1200-lat90-med27`): both cycles appear (pale
  equatorial band widening at the maxima; dark polar caps at the minimum, north 2017-2020,
  south 2015-2019). Weak: white hairlines at missing days dominate; polar streak noise; the AR
  wings are soft.
- **F**: disk mask (`darkness-160`, second run): clean; a calendar of darkness that reads at two
  distances. Weak: monotony across 442 tiles; the 2010 row is short and pale.

## 2026-11-22 — C, first pass

- **C, magnetic cycle** (`cycle-filament-512-lr5e4-s42-h900`): the polar holes as caps that
  vanish at both maxima and regrow (the reversal), active-region wings interlocking with them,
  filaments in the active latitudes and some near the polar-hole edges around the maxima.
  Weak: filament marks blocky at 1:1 (1 deg bins stretched 5x; sparse after smoothing); polar
  caps saturate flat (full ink at 35% share); vertical streaks near the poles. The filament
  model has not been checked near the poles, so the polar-crown reading is a hint, not a result.

## Ranking after the sketches

C (most striking and the strongest scientific story), F (cleanest, closest to Darkest Pass),
B (needs gap handling), A (needs a large canvas and a caption to work).

## 2026-11-23 — C toward the final

Inputs changed: filaments from the 1024 px three-seed ensemble (`scripts/daily_inference.py
--name filament_1024_ensemble`, mean probability, threshold 0.433); profiles split out into
`profiles.py` (cached per B0, 16 processes, ~3 min) so rendering iterates in seconds.

- **Ink curve** (`...-0-5deg-clip-h900` vs `...-soft-h900`): soft density 1 - exp(-share/full)
  keeps gradation in the polar caps, which were flat under the clip. Kept.
- **Latitude repair**: white hairlines at the polar caps were empty 0.5 deg bins (near the limb a
  512 px pixel spans > 0.5 deg of latitude). NaN-aware Gaussian along latitude (1 bin) fills
  them; ledger kind "repair".
- **Filament smoothing sweep** (1, 5, 9, 27 days; same window compared): 27 makes blocks, 1 is
  rain (day-to-day detection flicker), 5 shows each filament as its own mark. Kept 5; coronal
  holes and active regions stay at 27 (fields vs marks). Filaments read as *vertical* marks: a
  filament spans several degrees of latitude on any day and crosses the disk in ~10 days.
- **Print draft** 36 x 10 in, 300 dpi (`...-soft-fil5-print`): reads from across the room; at
  1:1 the filament marks are soft smudges. The data's grain is 0.5 deg x 1 day = ~7 x 1.7 px at
  this size, so the softness is the resolution budget, not a bug. 0.25 deg bins
  (`...-0-25deg-...`) alias into a regular horizontal comb inside every mark (bins get one or
  two 1024 px rows alternately) — rejected.
- **Model limit, must be disclosed**: on the MAGFiLO test split the filament ensemble's
  tolerant F1 is 0.66-0.75 up to 60 deg latitude; at 60-75 deg the test set has 1,349 label
  pixels and the model finds a third of them; above 75 deg there are no labels and no
  predictions (`outputs/analysis/filament_model_probes/summary.json`). The absence of filament
  ink poleward of ~60 deg is the model's blindness, not the Sun's: no "rush to the poles" claim.
- Next: print size to match the grain (~24 in wide), and whether to show the model's latitude
  limit (a faint change of paper beyond 60 deg would be honest about mediation, not furniture).

## 2026-11-23 — F at print size

`darkness-512-print`: every half-rotation minimum at its native 512 px (no resampling), 27 x 17
grid pasted 1:1 at the optical centre of a 54 x 36 in sheet, 300 dpi, 1.5 in margins; limb
anti-aliased (8 x 8 supersampled coverage blended with paper). At 1:1 each disk shows the
chevron trails dark features leave as they rotate through the window, and the polar caps;
across the room the grid reads as the cycle in darkness. Weak: the 2010 row is short (SDO
starts in May) and pale; the pale rows around 2019-2020 are unexplained (quiet minimum or
calibration drift; not checked); monotony by design.

## 2026-11-23 — what the Darkness Catalogue's rows show

Measured from `extract_193.npz` and `daily_v1/frames.parquet` (193 Å):
- **Grey rows 2017-2021 are the 8-bit floor.** Helioviewer's 193 Å bytes bottom out at
  20 DN/s. The raw on-disk median fell from ~150 DN/s (2011-2014) to ~55 (2019): detector
  ageing x1.7 (aiapy V10 degradation 0.95 -> 0.56) times the dimmer minimum corona x1.6
  (degradation-corrected median 160-175 -> 97). In relative_log the floor rises from -0.88 to
  -0.44, and in 2018-2020 the darkest 2% of every half-rotation minimum sits on it (-0.53,
  -0.46, -0.47). The ink runs to -0.9, so clipped holes print mid-grey. The minimum's large
  polar holes are there but cannot print darker than the floor.
- **The pale 2010 row is our processing error.** Every 193 Å frame from June 2010 to January
  2011 is flagged `inversion_outlier` (inverted mean / header DATAMEAN/EXPTIME = 3.1-4.0, vs
  1.02 afterwards; median byte ~160 vs ~95): Helioviewer's early JP2s use a different byte
  scaling than the one `bytes_to_dn_per_s` inverts. `extract.py` did not drop flagged frames.
- **Real:** the darkest rows are the declining phases (2015-2016, 2025-2026), when
  low-latitude coronal-hole area peaks (Jang et al. 2016, arXiv 1610.02944; Veronig et al.
  2021, Sol. Phys.; from abstracts, not read in full).
- **Real, geometric:** the polar caps follow B0 (corr -0.48): south cap darker Dec-May (B0 ~ -6
  deg), north cap Aug-Oct (B0 ~ +6 deg). Rows are calendar years of ~27 half-rotations, so
  the columns line up by season.
- Options: fix or drop 2010; keep the floor and disclose it, or print floor pixels in their
  own ink so the viewer sees where the archive could not record how dark it was.

## 2026-11-23: housekeeping

Removed `sketch_slits.py` and `sketch_wheel.py` (forms explored, not used by the C or F prints;
nothing referenced them). Their renders remain in `outputs/art/cycles/` (`*-slits-*`,
`*-wheel-*`); each run folder holds a copy of the script that made it.
