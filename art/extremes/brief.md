# Brief: Extremes (variations on Darkest Pass and When)

## Why

Darkest Pass and When are the two strongest stills: one disk, one per-pixel extreme over a
window of days, no derotation, so the rotating Sun prints its own record. Both were "not
quite there". This family keeps their concept and design and works on two fronts: get the
data right, then push visual appeal within the same rules.

## Audit (2026-11-23), what was wrong

Both used `relative_log` (each frame divided by that day's disk median) and treated
Helioviewer's clipped bytes as numbers.
- **Darkest Pass:** 1.5% of the disk's minimum was the 8-bit floor (byte 0), at a different
  level in each frame (relative floor -0.80 to -0.71), so coronal-hole cores broke into flat
  plateaus set by which day had the highest median. The ramp began at -0.9, below anything
  the data can reach: the darkest 11% of the ink was never used. And dividing by the day's
  median let bright active regions elsewhere on the disk decide which day a pixel was
  "darkest" (8.7% of pixels change their darkest day in physical units).
- **When:** 6.9% (94 Å) and 2.7% (335 Å) of the disk's maxima were the 8-bit ceiling: 85% and
  47% of the brightest 0.2%. Their date, the piece's colour, was set by which frame had the
  dimmest median, not by the Sun (335 Å clipped pixels skewed to early dates: mean 0.18 of
  the span vs 0.32). Over four years the median also moves with the cycle, and 335 Å lost
  half its sensitivity.
- Fine: the 13 Darkest Pass frames carry no QC flags, are all level 1.5; registration is
  consistent; When's frames are QC-passed.

## Correct rule (all variations)

`solarsight.art.extremes` (tested) and `art/extremes/stack.py`:
- unit `intensity` = log10 DN/s / aiapy degradation factor (V10 table) of the frame's date:
  a pixel's extreme is its own brightness;
- clipped bytes are bounds: an extreme that is a clipped value is marked censored, its date
  unknown; ties go to the earliest frame (8-bit data ties often);
- frames area-averaged from 4096 to 2560 px before the extreme, so compression noise is not
  what the extreme selects (a 1:1 comparison showed native minima are mostly grain);
- nothing before Feb 2011 (Helioviewer's early byte scaling; flagged `inversion_outlier`).

Rendering: the darkest ink is the clip floor ("as dark as the data can record"); clipped
minima print there. Clipped maxima print at full lightness, uncoloured.

## Variations (one sentence each)

1. **Darkest Pass, corrected**: the original window and ink, true blacks, lighter tone
   (gamma 0.8) to keep the original's air.
2. **Darkest Pass, 25 May - 7 June 2015**: another of the four densest windows, where a long
   filament channel stamps into fern-like fronds.
3. **Darkest When**: Darkest Pass coloured by the day of each minimum (prussian early, sepia
   late): the crossing of the two works.
4. **Brightest Pass**: When's rule (maximum, coloured by date) on Darkest Pass's window:
   strings of active-region copies shading from ochre to slate. Pairs with 1 as a diptych.
5. **Darkest Pass, 171 Å**: the same window in cooler plasma; a dense hatching of dark threads.
6. **When, corrected**: four-year maximum with saturated pixels uncoloured; date field
   smoothed for colour only, so the cycle's drift reads instead of confetti.

Rejected in sketches: 304 Å and 335 Å minima (network noise; 335 Å quiet Sun sits on the
floor), full-rotation windows (trails merge), full-mission When (34-40% of the disk saturates
at 94/171 Å over 16 years; degradation table ends 2020), When's inks for dark marks on paper
(muddy).

Mode: documentary (Darkest Pass family), documentary positions with interpretive colour
(When family: date as hue).

Precedents: the two originals; Ross's *Solar Burn* (one fixed rule over time); solargraphy.
