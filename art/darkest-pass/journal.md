# Journal: Darkest Pass (darkest-pass; was letter-study)

Runs live in `outputs/art/darkest-pass/<run-id>`. Process note: this is a full
piece at study scale. All eight stages were run; stage 5 was kept to five sketch
iterations because the first contact sheet already answered the feasibility question.

## 2026-11-21 17:56 UTC — Immerse (not counted as render iterations)

- **Run(s):** `20261121-175628-immerse`, `20261121-175707-immerse-model`,
  `20261121-175711-immerse-native`
- Looked at channel sheet, 16-date 193 sheet, labels over 193/171, model vs labels on 8
  test dates, 1:1 native crops. Observations are in the brief (18 of them).

## 2026-11-21 18:02 UTC — Iteration 1: every rotation, darkest value over 27.3 days

- **Run(s):** `20261121-180252-rotations-all` (`rotations.png`, 53 disks at 256 px)
- **Changed:** first render. Rule applied to Carrington rotations 2119–2171, shared
  limits (p0.5–p99.5 of all stacks: −0.88..0.19), provisional two-ink ramp (dark L 0.18).
- **Why:** does a minimum without derotation make legible structure, or mush?
- **Looked at:** the contact sheet.
- **Saw:** it works. Every rotation turns into latitude bands with repeated, stepped copies
  of the same dark shape (CR2140, CR2143, CR2147 show 4–6 distinct stamps in a row).
  Active regions vanish completely, as predicted: the minimum discards everything bright.
  Polar caps darken in 2013 (north) and late 2014–early 2015 (south). Frame counts per
  rotation range 11–23. Full rotations get heavy: every longitude crosses the disk once,
  so long-lived holes become solid bands.
- **Next:** sweep the window length on one rotation (CR2164, the one with most frames).

## 2026-11-21 18:03 UTC — Iteration 2: window length 1, 5, 9, 14, 27.3 days

- **Run(s):** `20261121-180349-windows-cr2164`
- **Changed:** window length only.
- **Saw:** 1 day is a single frame (pale under the 27-day limits). 5–9 days give
  distinct stamps: a triangular hole stamped westward 4–5 times, filament lanes turned into
  herringbone barbs. 14 days shows complete transits. 27.3 days fills in to bands.
- **Decision:** half a synodic rotation, 13.64 days, the time the Sun takes to carry a
  feature from the east limb to the west limb. Motivated by the rotation, not by looks
  (9 days looked airier, but 9 has no reason). The rule in the brief changes from "one
  rotation" to "half a rotation".
- **Next:** pick the window by a rule: the densest half-rotation in the archive.

## 2026-11-21 18:04 UTC — Iteration 3: the densest half-rotations (a four-way tie)

- **Run(s):** `20261121-180430-densest-half-rotations`
- **Changed:** which window. Four windows tie at 13 frames: 2012-07-13, 2013-10-21,
  2015-05-24, 2015-08-21.
- **Saw:** 2013-10-21: five separate stamps of one NE hole, the most "chronophotographic".
  2015-05-24: herringbone filament lanes (the period the training notes flag for
  coverage disagreement). 2015-08-21: a row of four dark teardrops leaning west in the
  north, the clearest read of one thing moving; heavy southern band. 2012-07-13: bands,
  least legible.
- **Diagnosed:** white flecks inside the dark stamps. Checked per-frame values at 8 flecks:
  they are pixels that were never as dark as their neighbours in any frame (e.g. a pixel
  covered by the hole only in the last three frames, at −0.39 against a −0.65
  neighbourhood). They are real: brighter places inside the passing hole, such as bright
  points. Not an artefact; keep.
- **Decision:** 2015-08-21, chosen by eye among the tied four for legible motion. Logged as
  a selection.

## 2026-11-21 18:05 UTC — Iteration 4: ink dark end × gamma

- **Run(s):** `20261121-180533-tone-sweep`
- **Changed:** ramp dark end (L 0.18 vs 0.11) and gamma (0.8, 1.0, 1.3), window limits
  p0.5–p99.5 (−0.79..0.17).
- **Saw:** L 0.11 gives the teardrops depth; L 0.18 looks washed. Gamma barely matters.
  The bigger problem is the upper limit: quiet Sun sits mid-grey and the disk is mostly
  ink.
- **Next:** set the upper limit by meaning, not percentile.

## 2026-11-21 18:06 UTC — Iteration 5: upper limit 0.17, 0.0, −0.15

- **Run(s):** `20261121-180604-upper-limit`
- **Changed:** upper limit only (lower fixed at −0.9; L 0.11 ink; gamma 1).
- **Saw:** 0.0 (a typical single-day disk pixel) gives air between strokes with 3.1% of the
  disk at the lightest tone (512 px). −0.15 clips 9% and loses the limb into the paper.
- **Decision:** limits (−0.9, 0.0). The lightest tone means "never darker than an ordinary
  day's ordinary pixel". Nothing reaches below −0.9.

## 2026-11-21 18:06 UTC — Iteration 6: full size, native frames, letter page

- **Run(s):** `20261121-180643-print` (2550 × 3300 px, disk 6.5 in, centre at 45% height)
- **Changed:** resolution and placement: 13 native 4096 px frames, each area-averaged to
  2496 px before the minimum.
- **Looked at:** thumb, full, crop_bright, crop_dark, crop_detail, crop_centre.
- **Saw:** thumb holds: a disk with a row of leaning teardrops at the top and a dark band
  below. At 1:1 the minimum produces fibrous, feathered strokes (dark gaps between loops,
  stamped from different days, overlapping) and pale flecks in the dark band. No banding;
  dither grain fine; limb is a clean pale rim (limb brightening clipped to the top tone)
  with a faint step to the paper. Measured on the disk: 0% at the dark limit, 4.6% at the
  light limit (more than at 512 px because less averaging). Each of the 13 days supplies
  6.6–9.1% of the disk's minima (argmin), so no single day dominates.
- **Wrong:** the disk sits high; the bottom margin (2.8 in) is 1.6× the top (1.7 in) and
  reads as space reserved for a caption the piece doesn't have (Craft). The southern band
  is one heavy mass in the thumbnail (Holds alone), but that mass is the data under the
  principled limits, so it stays.
- **Scores:** Motivated 3, True 3, Holds alone 2, Two distances 3, Surprise 3, Economy 3,
  Craft 2, Point of view 2.
- **Next:** centre the disk at 47% height (top ≈1.9 in, bottom ≈2.6 in). One change.

## 2026-11-21 18:09 UTC — Iteration 7: recentred, statement embedded, TIFF master

- **Run(s):** `20261121-180923-final`; side-by-side with iteration 6 in
  `review/side_by_side_prev.png`
- **Changed:** disk centre from 45% to 47% of page height (top margin ≈1.9 in, bottom
  ≈2.6 in). Pixels otherwise identical. Added TIFF and the colophon statement.
- **Looked at:** side-by-side, thumb, full, all four crops.
- **Saw:** the bottom margin no longer reads as a reserved caption space; it reads as a
  mat. Dark crop landed on the three teardrops at 1:1: deep ink with texture still
  visible in the darkest stamps (no flat blocks), pale flecks inside each stamp, fibrous
  strokes between. Bright crop (east limb): clean anti-aliased circle, the pale limb band,
  faint step from ramp-top to paper. Detail and centre crops: feathered overlapping
  strokes, dither grain reads as paper tooth. No banding, halos or moiré (no enhancement
  filters were used at all).
- **Checked facts for the statement:** on 26 August the northern dark structure that
  becomes the teardrops is not outlined as a coronal hole, and in 304 Å its edges are
  lined with filaments (scratch check). Measured over all 13 days: southern dark pixels
  are ≥85% inside CH labels on every labelled day the band is on the disk; northern dark
  pixels are labelled on 21 Aug, 1 Sep and 3 Sep (≥76%) and not at all on 23–27 Aug.
  The statement says only "outlined ... on some [days]".
- **Against precedents:** like a solargraph, it is one sheet holding a span of time and
  the rotation draws the marks; unlike one, it keeps the minimum, so it is a record of
  absence, and its marks are stamps at the archive's cadence rather than continuous
  arcs. Like Ross's burns the cadence is legible in the spacing; unlike Ross, the gaps are
  not individually readable in the image (only in the colophon).
- **Scores:** Motivated 3, True 3, Holds alone 2, Two distances 3, Surprise 3, Economy 3,
  Craft 3, Point of view 2.
- **Weakest:** *Holds alone* — horizontal banding on a disk can read as a gas giant rather
  than the Sun without a caption. *Point of view* — the image argues "darkness moves";
  the "it refuses to classify" half lives only in the statement.
- **Next:** finish. The finish line is met (no 1s, six 3s). The remaining weaknesses are
  properties of the concept: fixing *Point of view* in-image would mean adding label
  outlines (a second idea, against Economy); fixing *Holds alone* would mean a caption.

## 2026-11-21 18:10 UTC — Iteration 8: statement trimmed (no pixel change)

- **Run(s):** `20261121-181040-final` (the final)
- **Changed:** statement cut from ~165 to 151 words, re-rendered so the embedded colophon
  matches `statement.md`. Pixels verified identical to iteration 7 (`np.array_equal`).
- **Looked at:** final `review/full.png`; metadata read back with
  `export.read_png_text` and `read_tiff_description` (Title, Colophon, Description present;
  TIFF is 16-bit, 300 dpi, ICC embedded).
