# Journal: Extremes

Runs in `outputs/art/extremes/<run-id>`; stacks cached in `outputs/art/extremes/stacks/`.

## 2026-11-23 — audit and first sketches (1024 px, cache)

- Audit numbers in `brief.md`. Built `solarsight.art.extremes` (censoring-aware extremes,
  mergeable, deterministic ties; `tests/test_art_extremes.py`) and the `intensity` unit in
  `SolarArchive`.
- `darkest-family`: corrected 193 Å vs original: same image with real blacks. 211 Å deepest
  but 8.3% clipped (flat black). 171 Å a woolly texture of thin dark threads. 304 Å network
  noise; 335 Å almost all dark (its quiet Sun is 0.1-0.2 dex above the floor in 2015). Full
  rotation: trails merge. **May 2015 window: fern-like fronds from a filament channel**, the
  strongest new image. Darkest-When in When's inks: muddy.
- `when-family`: corrected 335 Å close to the original; 211 Å an equally good When with little
  clipping; 94/171 Å blow out (13-17% saturated). Full mission fails (saturation, table end).
  **Brightest Pass** (max over Darkest Pass's window, coloured by day): strings of glowing
  copies; 335/211 Å beads, 94 Å blobs.
- `palettes`: Darkest-When works in prussian/sepia (cyanotype over sepia; indigo/madder garish).
  Brightest Pass keeps When's ochre/slate (copper/teal brighter but a grading cliché). Tone
  for the May window: gamma 1, upper 0.1 dex below the median.

## 2026-11-23 — native renders (2560 px from 4096 JP2s), letter pages

- Native 4096 vs area-averaged 2560 at 1:1: native minima are mostly selected grain; 2560 keeps
  structure. Disk 2000 px = 6.67 in at 300 dpi (the original's size).
- `darkest-pass`: true blacks, clean brush-like texture at 1:1, but heavier than the original.
  `darkest-pass-light` (gamma 0.8): the original's air with true blacks. Proposed corrected
  version.
- `darkest-pass-may`: herringbone frond and filament threads, an ink-wash drawing at 1:1.
- `darkest-when-may`: marbled-globe look; north dark early (prussian), southern hole late
  (sepia). First render tinted near-white areas cool against the paper; chroma fade raised.
- `brightest-pass-211/335`: glowing active-region strings; 211 Å has the richer loops. Dark
  ground speckle (random dates of faint maxima) reduced with a stronger chroma fade.
- `when-335/211` (2560): saturated pixels now white and uncoloured (5.5% / 3.9%): glossy
  blotches in the belts; at 1:1 the date colour is confetti. `-smooth` (date field Gaussian
  6 px, colour only): the cycle's drift reads (ochre poleward edges, slate toward the
  equator). The blotches are partly resolution: 2560 averaging merges clipped pixels.

## 2026-11-23 — When: native, clipped bounds, window length

- Native 4096 When (`when-*-native`, date Gaussian 10 px): finer grain, but saturated regions
  still white islands with hard edges at 1:1; a stronger chroma fade did not change them, so
  the edge was lightness.
- **Renderer error found and fixed:** `brightest` forced clipped maxima to the top of the tone
  range. In intensity units the clipped bound (median 2.04 at 335 Å, mostly 2012 frames when
  the detector was most sensitive) sits below the brightest unclipped maxima (99.8% = 2.37),
  because later frames' ceilings correspond to brighter true values. Clipped pixels now print
  at their bound ("at least this bright"), the same rule as the floor in the minimum. The
  islands become flat uncoloured patches (`when-*-native-fade`, re-rendered).
- 335 Å degradation check: aiapy factor 0.71 (2012) -> 0.29 (2015); corrected quiet-Sun median
  +21% (193 Å +8%, 211 Å +14%). Not grossly off; noted as the largest correction in the set.
- `when-windows` (211 Å): 13 days (Brightest Pass), a quarter, a year (2012, 2014), four years.
  One year keeps the drift with 0.3% saturation (vs 1.3%) and legible loops; but within one
  year the poles' colour is Earth's orbit (B0: north visible in September = late, south in
  March = early), not the cycle. Four years averages that out.
- Still weakest of the set: four-year When (busy; the 8-bit ceiling bites hardest there).
  Full-dynamic-range AIA level-1 FITS would remove clipping entirely (a download decision).

## 2026-11-23 — rolling windows as film (`rolling-2015`, 512 px, one frame per day)

Feedback: Darkest When and Darkest Pass 171 Å are the best of the set. Question: a film where
each pixel is a rolling average of itself?
- `mean-13` / `mean-27`: grey fog. At fixed pixels the Sun turns ~13 deg a day underneath, so a
  mean blends a strip of longitudes: half a rotation gives a soft multiple exposure, a full
  rotation smooth latitude bands. Averaging erases the stamped copies; frames change ~2 grey
  levels a day: nearly static.
- `darkest-when-13` (sliding minimum, hue = how long ago): vivid every frame; copies appear
  sepia (today) and age to prussian before leaving the window, so the colour flows. ~4.5 grey
  levels a day, smooth, no flicker. Weak: flat black clipped polar hole in January; the
  near-white limb picks up a cool cast.
- `darkest-171-13`: the hatching crawls; 171 Å has no floor clipping at all, so a long film
  (even 2011-2026, where 193 Å clips at the minimum) would not hit the floor problem.

## 2026-11-23 — slowing Darkest Pass 171 (`rolling171-2015-01-01-90d`, 1024 px, 4 frames/day)

Feedback: darkest-171-13 best (contrast, detail) but changes too fast to appreciate and is hard
to recognise as a sun (not necessarily bad); mean-13 shows motion over time better.
- `statistics_strip`: on a shared tone the statistic acts as a darkness filter: mean and
  median show only places dark most of the window (pale bands); 10th percentile and minimum
  fill with hatching; 25th percentile in between (bands with texture).
- `min-xfade` (crossfade between days): the same image at a quarter of the speed; in a fixed
  window it changes gently day to day, so much of "too fast" was one day per film frame.
- `p25-xfade`: paler, closer to the mean, with texture; similar change rate once paced.
- `softmin-13` (copies lifted by up to 0.35 dex toward the window edges, window sliding
  continuously): only copies near the centre print fully, so a few distinct dark threads
  drift through and fade in and out; most legible; larger but continuous change per day.
- `softmin-27`: denser, between the two.

## 2026-11-23: housekeeping

Removed `rolling.py` and `rolling171.py` (the rolling-window films, superseded by the rotation
film, `art/rotation/`). Their renders remain in `outputs/art/extremes/` (`*-rolling-*`,
`*-rolling171-*`), each with a copy of its script.
