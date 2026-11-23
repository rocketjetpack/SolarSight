# Darkest Pass

*Piece slug:* `darkest-pass` (was `letter-study` in art/_studies). *Started:* 2026-11-21. *Scale:* full piece at
study size (one US-letter still)

## 1. Observations (Immerse)

From `immerse.py` and `immerse2.py` (runs `outputs/art/darkest-pass/*-immerse*`):
seven channels on 2013-10-09, 193 Å on 16 dates across 2012–2015, labels over 193/171 on four
dates, model CH probability against labels on 8 test dates, and 480 px 1:1 crops at 4096 px
of 193, 171 and 304 on 2015-12-28.

1. A 193 Å coronal hole at 1:1 is not empty. The north polar hole on 2015-12-28 is studded
   with small bright points (commas, dots) and faint plume-like wisps. "Dark" is a texture.
2. The same polar hole in 171 Å is barely darker than quiet Sun. It reads as dark, combed
   fibrils rather than a hole (the reference table agrees: CH median −0.16 in 171 vs −0.48 in
   193).
3. 171 Å active-region loops at 1:1 fan out in bundles like combed hair, rooted in a mossy,
   reticulated bright texture at their feet.
4. 304 Å is a mottled cauliflower network with dark ropy filaments threaded through it. Near
   the east limb the network foreshortens into vertical striations.
5. 304 Å off-limb is nearly all floor (69% of off-disk pixels censored low on 2015-12-28),
   yet a prominence pokes out of the east limb on 2013-10-09.
6. 211 Å has the broadest, brightest off-limb halo of the seven. 94 Å shows a faint ring or
   vignetting artefact in the off-limb corners.
7. The off-limb floor is not one value in `relative_log`: under identical fixed limits the
   2015-12-30 background is visibly lighter grey than the other 15 dates, because byte 0 maps
   to a different relative value when the on-disk median changes.
8. The cycle shows in 16 frames: a large south polar hole in January 2012, weak poles through
   2014 (maximum), a big north polar hole by December 2015.
9. 2015-04-01 has a huge V-shaped dark structure; 2015-06-18 has dark lanes wrapped around an
   active region. The coronal-hole-or-filament-channel question is visible by eye.
10. CH label polygons are crude: 5–10 straight segments. On 2015-12-28 the large dark north
    polar region is unlabelled and only a sliver at the NE limb is outlined.
11. AR labelling is selective and uneven: on 2014-06-19 two of many bright regions are
    labelled; on 2013-05-19 nine are.
12. The model's CH probability is almost binary. On 2013-10-20, 122,016 disk pixels are below
    0.1 and 2,856 above 0.9, with only ~800 in between. Its doubt is a 1–2 px rim at 512 px.
13. On 2015-05-29 the model paints long narrow lanes along filaments in the NW quadrant that
    nobody labelled. On 2015-06-26 the labelled north polar hole is larger than the model's.
14. Labelled patches near the east limb (2014-07-21) get no model response at all.
15. Test split: 17 labelled CHs unmatched by the model, 79 model CHs unlabelled. The rejected
    labels are fainter (median z193 −1.12 vs −1.51 for matched).
16. Cadence is one frame a day at 00:00 UT, but 2014 has only 188 dates against 222–232 in
    the other years. Two-day gaps are common (175 of them).
17. At ~13°/day, a coronal hole moves ~90 px per day at disk centre on the 1024 grid, about
    its own width. Consecutive daily frames are not the same scene; crossfades ghost.
18. Native 4096 frames warped in float have ~6 million distinct values on the disk. The
    256-step staircase belongs to the bytes and only shows in flat regions after
    interpolation.

**Answers to the concept questions.**
- *A trace of:* 1–2 MK plasma (193 Å, Fe XII); a multilayer filter, CCD and Helioviewer's
  8-bit JPEG2000 byte scaling; the SCSS-Net annotators; a U-Net.
- *Surprised by:* the model's near-binary confidence (12); bright points inside the darkest
  places (1); the off-limb floor drifting with the median (7).
- *Absent:* the outer corona; the days between frames; the far side; most of the large
  polar holes in the labels.
- *Contested:* coronal hole or filament channel (9, 13); faint labelled patches (15).
- *Rhythm and scale:* the 27-day rotation moves everything ~90 px a day (17); the 11-year
  cycle; daily cadence with gaps; 435 km per native pixel.
- *Projection:* the disk as seen, but with time collapsed onto it.
- *What a viewer should feel:* that the Sun turns, and that its darkness is carried across
  its face rather than sitting in one place.

## 2. Concepts

"A piece that makes you see/feel **X** by doing **Y** to **Z**."

| # | Concept | Mode | Mot. | True | Surpr. | Alone | Feas. | Not taken | Total |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Darkest Pass.** Makes you feel the Sun turning its darkness across its face by keeping, for every pixel, the darkest 193 Å value it recorded over one solar rotation of daily frames, with no derotation. | WI | 3 | 3 | 3 | 3 | 3 | 2 | **17** |
| 2 | **Fifty-three turns.** The same darkest-value exposure for every rotation 2012–2015, as a grid that shows the polar holes ebb and return. | WI/RW | 3 | 3 | 2 | 2 | 3 | 2 | 15 |
| 3 | **Where it hesitates.** Makes you see how narrow the network's doubt is by drawing, for every date, only the pixels where its CH probability lies between 0.1 and 0.9, superimposed on one disk. | MP/RW | 3 | 2 | 3 | 2 | 3 | 3 | 16 |
| 4 | **Two hands.** Annotator polygon in pencil, model contour in ink, nothing else (the skill's own example). | IV/MP | 2 | 3 | 2 | 2 | 3 | 1 | 13 |
| 5 | **Refusals.** The 17 labelled CHs the model rejects, cut from 4096 px frames and shown as faint absences beside the 79 it adds. | IV | 3 | 3 | 2 | 1 | 3 | 2 | 14 |
| 6 | **The archetype.** The mean 193 Å patch of every model-called CH, centroid-aligned. | AG | 3 | 3 | 2 | 2 | 2 | 2 | 14 |
| 7 | **Staircase.** One coronal hole at 4096 px under a stretch so steep the 8-bit levels become contour lines. | IN | 2 | 3 | 2 | 2 | 3 | 2 | 14 |
| 8 | **Seven voices.** One CH through the seven channels in temperature order, as a score. | IN | 2 | 3 | 1 | 2 | 3 | 1 | 12 |
| 9 | **Where the poles went dark.** Latitude × time of labelled vs model CH area. | RD | 3 | 3 | 2 | 1 | 3 | 1 | 13 |
| 10 | **One hole's life.** Successive-day polygons of one CH as the annotator redraws it while it rotates. | HU | 2 | 3 | 2 | 2 | 2 | 3 | 14 |
| 11 | **435 km.** Full disk with a 1:1 inset of a CH's bright points. | SS | 2 | 3 | 1 | 2 | 3 | 1 | 12 |

Notes on scores. #3 loses on *True*: sigmoid width is not calibrated doubt, and at 512 px
the band may be mostly resolution, so the piece could quietly claim more than it shows.
#2 loses on *Holds alone*: 53 disks on a letter page are ~1.1 in each, which reads as small
multiples. #1 loses a point on *Not taken* because it inverts solargraphy, a known form.

**Chosen:** #1 Darkest Pass. **Runners-up:** #3 Where it hesitates, #2 Fifty-three turns.

**Spine mode:** Witness: set up the apparatus (one rule, one channel, one rotation) and step
back. **Counterweight mode:** Reducer: one channel, one operator, one two-ink ramp, no
overlays. It checks the Witness failure (a literal data dump with no point of view) by
reducing the image to a single argument: darkness travels.

**Precedents it answers:**
- *Solargraphy* (survey: science-and-solar). Months of sunlight on one sheet record the
  Sun's path across our sky. This inverts both terms: the darkest, not brightest, value; the
  paths of dark features across the Sun's face, not the Sun across the sky. The survey's own
  suggestion is a per-pixel *maximum*; a minimum is the version about coronal holes.
- *Charles Ross, Solar Burn* (1971–72). A fixed daily rule, with weather breaks kept. Here
  the daily cadence and the missing days become visible as the spacing of stamps.
- *Katie Paterson, History of Darkness*. One gesture, darkness as subject. The survey notes
  an archive of darkness from CH masks would be Paterson-like; this one is made from the
  instrument's record, not anyone's mask, so it does not have to decide what counts as a hole.

**The rule, in prose:**

> Take every 193 Å frame from half a solar rotation (13.6 days, the time the Sun takes to
> carry something from one edge of its face to the other), one a day as the archive has
> them, without turning any of them back. Lay them on one disk. At every point keep only
> the darkest value any frame recorded there.

*(Revised after sketch iteration 2: the first version said "one rotation". A full rotation
fills every latitude band solid; half a rotation is one complete transit. See journal.)*

## 3. Fidelity contract

- **Colophon mode:** documentary. Every disk pixel is one recorded 193 Å value (the darkest
  of the stack at that position), shown through one stated monotonic curve. Nothing is
  added. Off-disk pixels are not data in this piece and are left as paper.
- **Mapping:** direct (lightness = emission). Focus: between intrinsic and extrinsic: the
  values are the data's own, but the subject is time (rotation) collapsed onto space.

| Data | Visual variable | Mapping | Why (motivation) |
|---|---|---|---|
| 193 Å `relative_log`, per-pixel minimum over the window | lightness (OKLab L) | fixed limits, monotonic two-ink ramp | emission is light; dark stays dark. The darkest moment is the subject |
| Time (day of the window) | position, implicitly | none drawn; rotation carries each feature ~13°/day along its latitude | the Sun's own motion does the mapping; nothing is derotated |
| Off-disk (r > 1 R☉) | paper | constant | the outer corona is censored in this data (solarsight.md); not pretending otherwise |

**Must stay true:** disk geometry (no derotation, no reprojection, north up, east left);
monotonic lightness; every frame in the window used, none dropped for looks; gaps kept as
gaps (they show as wider spacing between stamps).
**May be transformed:** the tone curve; hue (mood only, stated as such); resolution
(each frame area-averaged to print resolution before the minimum).
**Planned repairs or additions:** none planned. Dither on export (`export.quantize`) is
recorded as a transform. If JPEG2000 blocks dominate the minimum in coronal holes, the
choice to keep them goes in the ledger as a note.

**Positions on the tensions:**
- **Fidelity vs expression:** the one declared distortion is temporal: many days shown at
  once. Space and value stay faithful.
- **Legibility vs mystery:** no key on the page. The image should read as "a Sun, but
  wrong" from across a room; the statement carries the rule.
- **Rule vs hand:** the rule decides every pixel. The hand is in choosing the window length,
  the rotation and the curve, all logged as selections.
- **Sublime vs intimate:** the whole disk for scale; the stamps' scalloped edges and the
  bright points that survive the minimum for close looking.
- **Spectacle vs critique:** the argument is that the darkness the annotators outline on
  single days is a moving thing, and that a darkness record cannot tell a coronal hole from
  a filament channel either. It refuses to classify.

**Colour.** Restraint (color.md): one hue family. A cool iron-black to a warm pale grey,
on a warmer paper. Hue is mood, not data. The dark end stays at OKLab L ≥ 0.08 so coronal
holes don't block up on matte paper (stills.md).

## 4. Format spec

- **Medium:** still print, US letter portrait, 8.5 × 11 in.
- **Size and resolution:** `export.PrintSpec(8.5, 11, "in", dpi=300)` → 2550 × 3300 px.
  Disk diameter about 6.5 in (radius ~975 px), placed above centre with paper around it.
  Viewing distance 30–50 cm in the hand (needs 175–290 ppi) and 2 m on a wall. Source: native
  4096 px frames (disk radius 1600 px) area-averaged to radius 975 px, so ~490 source px per
  printed inch, above the 300 ppi output.
- **Master:** 16-bit TIFF (`run.save_tiff16`) plus an 8-bit PNG for review.

## 5. Data selection

- **Samples:** all 13 available 193 Å frames from 2015-08-21 23:59 UT to 2015-09-03
  23:59 UT (one 13.64-day window; 30–31 August are missing). Selection rule: the densest
  half-rotation windows in the archive (13 frames) are a four-way tie (2012-07-13,
  2013-10-21, 2015-05-24, 2015-08-21); this one was chosen among them by eye for the most
  legible stamping. Logged as a `selection`. All are train-split dates; SCSS-Net
  annotators outlined coronal holes on 10 of the 13.
- **Channels, units, sizes:** 193 Å only (the coronal-hole channel; the labels were drawn
  on it). `relative_log`, which cancels day-to-day and instrument drift so the minimum
  compares like with like. Sketch at 256–512 px from the cache; final from native 4096 px JP2, area-averaged to 2496 px (disk radius 975 px) before the minimum.
- **Run or model:** none. The piece deliberately uses neither labels nor predictions.
