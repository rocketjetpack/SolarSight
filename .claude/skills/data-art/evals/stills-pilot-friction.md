# Friction log: data-art skill pilot (the stills pilot that became Darkest Pass, art/darkest-pass)

Each entry: where, what happened, what would have helped. Severity in brackets:
[high] cost real time or could cause a wrong result; [med] slowed me or confused;
[low] polish. [+] marks places where the skill helped or caught a mistake.

## Setup and Immerse

1. [med] `SKILL.md` "Stage → reference" table and stage 4 point to
   `references/animation.md` and `references/plotter.md`. Neither file exists
   (`references/` has color, concept, critique, mapping, modes, solarsight, stills, survey).
   Harmless for a still, but an agent asked for a loop or a plot would follow a dead link.
   *Fix:* add the files or mark them "not written yet; use stills.md + craft-notes.md".
2. [med] `studio.Run`: run directories are named `<UTC timestamp>-<slug>`, so the path of
   the render I just made is never predictable. I guessed the minute wrong twice and the
   Read tool failed; I now `ls` after every run. *Fix:* print `run.dir` on `__exit__`, or
   keep an `outputs/art/<piece>/latest` symlink.
3. [low] `modes.md` (Aggregator) cites "a mosaic of all 1,053 labelled outlines";
   `solarsight.md` says 1,495 CH polygons and 2,945 AR polygons. One of them is stale.
   *Fix:* one source of truth for counts (solarsight.md) and refer to it.
4. [+] `references/solarsight.md` is the best file in the skill. The units table, the
   censoring numbers and the rotation note (13°/day; crossfades ghost) shaped the concept
   directly. The "Whose labels these are" and "Unresolved" paragraphs stopped me from
   writing a statement that sides with the model.
5. [low] `solarsight.md` says "A 193 Å disk has about 250 distinct values". True of the
   bytes and cache frames, but a native 4096 frame warped in float has ~6 M distinct values
   on the disk (interpolation). The banding warning still holds in flat regions; the number
   misleads if checked. *Fix:* say "about 250 source levels; interpolation fills between
   them but flat regions still step".
6. [low] The off-limb floor in `relative_log` varies per frame (byte 0 maps to a different
   value as the median changes), so fixed limits do not give a constant background across a
   series. Not documented in solarsight.md's units section. *Fix:* one line, and suggest
   masking `censored_low` to a constant for series work.
7. [med] Stage 1 asks for model outputs "and their failures" but there is no recipe for
   reading the failure table: `objects.csv` columns (`kind`, `matched`, `verdict`) aren't
   explained in the skill; I had to read `notes/TrainingStatus.md` §4.3 to interpret them.
   *Fix:* three lines in solarsight.md: "kind=label, matched=False is a labelled patch the
   model rejects", etc.

## Find the idea, fidelity, format (stages 2–4)

8. [low] Concept scoring (`modes.md` "Choosing between concepts"): 11 concepts × 6
   criteria on a 1–3 scale clustered between 12 and 17, so the table barely discriminates;
   the decision came from the prose notes under it. Partly busywork. *Fix:* score only the
   top 4–5 after a quick cut, or use the two `concept.md` questions ("is the data
   load-bearing?", "would I make this if no tool made it easy?") as the first filter.
9. [+] The *True* criterion and the "Name the model's output" rule made me demote my
   second-best concept (the network's 0.1–0.9 "hesitation band"): sigmoid width isn't
   calibrated doubt, and at 512 px it's mostly resolution. I would otherwise have made a
   piece that claimed more than it showed.
10. [low] `templates/brief.md` "Positions on the tensions" (five bullets) mostly restated
    the mapping table. Useful once (fidelity vs expression made me name the single declared
    distortion: time). *Fix:* make it "pick the one or two tensions that matter for this
    piece".
11. [med] No recipe for rotation windows, though `solarsight.md` lists "Rotation as rhythm"
    as a hook and stills.md's accumulation section invites un-derotated stacks. I used
    `sunpy.coordinates.sun.carrington_rotation_time` directly, then hit
    `TypeError: Invalid comparison between dtype=datetime64[us, UTC] and Timestamp`
    because `archive.samples["time"]` is tz-aware. *Fix:* a two-line recipe in solarsight.md
    (CR boundaries, and "times are UTC-aware: use `pd.Timestamp(..., tz='UTC')`"), or
    `archive.sample_ids(start=, end=)`.
12. [low] `tone.gamma` is `x ** (1/g)` (g > 1 lifts shadows). The docstring says so, but
    stills.md's tone table just says "gamma to shape". Easy to sweep it backwards. *Fix:*
    say the direction in stills.md.

## Sketch, look, refine (stages 5–7)

13. [high] `export.place` returns only the canvas, not where the image landed. The skill's
    review pattern needs a mask the size of the render (`review_set(..., mask=)` raises on
    shape mismatch), so for any placed print I couldn't derive the disk mask from `place`.
    `place` also only centres; prints usually want the optical centre a little above. I
    wrote my own `compose()` in the sketch. The SKILL.md example only works because its
    render is frame-sized. *Fix:* `place(...)` → `(canvas, (x0, y0, scale))`, a
    `place_mask(mask, spec, ...)`, and a `centre_y=` option.
14. [med] `review.review_set` picks crops from luminance statistics each time, so between
    iterations 6 and 7 every crop moved (the bright crop jumped from the west limb to the
    east limb). Before/after comparison at 1:1, which critique.md asks for, isn't
    like-for-like. *Fix:* `review_set(..., crops=previous_review_json)` to reuse windows,
    and a `side_by_side` of matching crops.
15. [low] `review.review_set`: the "centre" crop is the canvas centre, not the mask's
    centre, and it isn't overlap-checked (`picks.setdefault` after the `take` calls). In
    iteration 6 it overlapped the detail crop by 370 rows. On an off-centre print it lands
    wherever the page centre is. *Fix:* centre on the mask's centroid; skip if overlapping.
16. [med] `Run.data_from(frame)` records `censored_low_fraction` over the whole 4096 frame
    (27% for these dates). That number goes into the colophon, where a reader will take it
    as "27% of the data is censored"; on the disk it is ~0. *Fix:* record on-disk and
    off-disk fractions separately in `Frame.provenance()`.
17. [low] The colophon embeds the full provenance dict of every input frame. With 13 frames
    `colophon.txt` is 11 KB, mostly repeated paths; a 200-frame accumulation piece would
    embed a very large Description. *Fix:* summarise inputs (first/last, count, shared
    fields once) in `Colophon.to_text()`, keep the full list in `run.json`.
18. [+] "Look before describing" plus the review crops caught something I would have
    misdescribed. Pale flecks inside the dark stamps looked like artefacts at contact-sheet
    size. Checking per-frame values at eight of them showed they are real (places that
    stayed brighter than their neighbours on every day the hole covered them), which
    became a sentence in the statement instead of a "repair".
19. [+] `review_set(mask=disk)` put the dark crop exactly on the teardrop stamps, the part
    of the image that carries the concept. The SKILL.md advice to pass a mask is right.
20. [+] critique.md's "measure clipping on the disk, not the canvas" mattered: canvas-wide
    numbers would have counted the paper as clipped. Measured on the disk, 4.6% sits at the
    lightest tone at full size against 3.1% at 512 px. That difference only showed because
    I measured at both sizes.
21. [low] Journal template asks for eight rubric scores on every iteration. For contact-sheet
    sweeps (iterations 1–5) scoring "Craft" or "Holds alone" is meaningless; I scored only
    from the first full-size render. *Fix:* "score from the first at-size render".
22. [low] PNG resolution reads back as 299.9994 dpi (PNG stores pixels per metre as an
    integer). Not a bug, but a print shop may flag it; the TIFF stores exactly 300. Worth one
    line in `export.save_png`'s docstring.

## Finish (stage 8)

23. [med] critique.md says the statement is 80–150 words *and* asks for the colophon to be
    embedded via `save_png`. Editing the statement after the final render means re-rendering
    to keep the embedded copy in sync (I did, and checked the pixels were identical). *Fix:*
    a `run.update_metadata(path, colophon)` or a `restamp` helper that rewrites the text
    chunks without re-rendering.
24. [low] The "Check quotes" rule pushed me to use no quotes at all in the statement. That
    is a fine outcome, but the survey's value for statements is then only names. Not a
    defect; noting the effect.

## Environment

25. [low] The `data-art` skill did not appear in the session's skill list until late, so I
    followed it by reading `.claude/skills/data-art/SKILL.md` directly. Same content; no
    effect on the work.
