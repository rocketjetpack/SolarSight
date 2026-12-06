# Looking hard, and finishing

Load at stages 6 and 8. An agent's characteristic failure is describing a render it hasn't
looked at closely, then praising it. This file is the guard against that.

## How to look

1. **Make a review set** for every candidate:
   `review.review_set(img, run.path("review"), mask=disk)`. Pass a mask, such as the disk
   resized to the render, so the dark crop lands in a coronal hole and not the off-limb
   floor.
2. **Read every file in it**:
   - `thumb.png`: the squint test. Does the composition hold at a glance?
   - `full.png`: the room view.
   - `crop_bright.png`, `crop_dark.png`, `crop_detail.png`, `crop_centre.png`: 1:1 pixels.

   The Read tool downsamples anything large. Only the crops show banding, halos, jaggies
   and grain.
3. **Compare**, don't judge in isolation:
   - `review.side_by_side(previous, current)` or a contact sheet of variants.
   - For 1:1 before/after, make the new review set with the old windows:
     `review.review_set(img, ..., crops="<previous run>/review/review.json")`, then put
     matching `crop_*.png` files side by side.
   - Against the brief's precedents: in words, what does this do that they do, and don't?
4. **Measure** what can be measured:
   - Clipping, over the region that carries data, e.g. on the disk:
     `(img[disk] <= 0).mean()`, `(img[disk] >= 1).mean()`. Over the whole canvas the
     off-limb floor counts as "clipped", which hides real losses.
   - Ramp quality: `color.lightness_report`.
   - Coverage: the share of the canvas carrying data versus background.
5. **Write the critique before changing anything**: what is wrong, which rubric line, and
   one hypothesis for the fix.

## The rubric

Score each criterion 1–3 in the journal, from the first render at target size. Sketch-size
iterations get a one-line note instead. 1 means it fails, 2 means acceptable, 3 means
strong.

| Criterion | The question | Fails when |
|---|---|---|
| Motivated | Could a viewer feel why the data takes this form? | the mapping is arbitrary, or the data could be swapped for noise unnoticed |
| True | Does it survive a solar physicist reading the ledger beside it? | invented structure, unlogged repairs, model output posing as truth, "true colour" |
| Holds alone | Does it work as an image with no caption (the thumbnail)? | it's an illustration that needs its explanation |
| Two distances | Does the whole read from far and reward close looking? | mush at 1:1, or nothing at thumbnail size |
| Surprise | Does it show something the standard AIA movie doesn't? | it's outreach imagery with a new colormap |
| Economy | Is every element needed? | removing a layer wouldn't hurt it |
| Craft | Is it clean where clean is intended? | unintended banding, clipping, halos, aliasing, moiré, ragged margins |
| Point of view | Does it argue something? | it's a neutral display |

**Finish line:** no criterion at 1, at least three at 3, and the last two iterations
traded one criterion for another instead of raising the total. **For a still, Holds alone
must be 3**: the image has to be compelling at first sight, not only once its captions
are read. Then stop. (*The Excluded* passed the old finish line with Holds alone at 2,
and the user judged it "pretty boring and not visually interesting". A strong concept
doesn't rescue a weak image.) Lieberman never
calls work finished; you close it by format and decision.

## Craft checks at 1:1

- **Banding.** Steps or contours in smooth gradients, worst in coronal holes. Fix with
  dithering, a gentler curve, or a smaller stretch; or keep it and log it as the
  instrument.
- **Clipping.** Flat white or black patches with no texture. Fix the limits or curve.
- **Halos.** Bright rims around dark features after `unsharp`, `mgn` or `clahe`. Reduce
  the amount or radius; at minimum, log them.
- **Aliasing.** Jagged lines. Draw anti-aliased, at final resolution.
- **Moiré.** Fine regular patterns interfering with the pixel grid after resampling. Use
  "area" downsampling.
- **Edges.** The limb, invalid corners (`frame.valid`), and the canvas edge and margins.
- **Unintended texture.** JPEG2000 blocks in dark regions; is that the concept or an
  accident?

## Failure modes, from the survey

- **Decoration.** The data is a pretext; the image would look the same with other data.
- **Chart with ambitions.** Axes removed, but it's still a chart.
- **Outreach.** Full disk, AIA colours, pretty: NASA already does this better.
- **Lava lamp.** Fluid motion or latent soup where the Sun is no longer legible.
- **Neutral pose.** Hiding the decisions instead of owning them.
- **Over-cleaning.** The instrument scrubbed away (Semiconductor's critique).
- **Everything at once.** Too many channels, layers or encodings.
- **Unwitting cliché.** Ridgelines, warming stripes or glowing particles used without
  knowing whose they are.

## Honest reporting

When you present work, report like a peer, not a salesperson:
- Give the paths to the final and its review set, and the one-sentence concept.
- Give the rubric scores, and the weakest criterion with what would fix it.
- Give the ledger summary: what was transformed, repaired, added, selected.
- Don't use adjectives about your own work ("stunning", "beautiful"). Describe what it
  does.

## Finishing

`art/<piece>/statement.md` holds:
- **Title.** Short, concrete, not a pun on "sun" unless it earns it.
- **Statement.** 80–150 words: what the viewer sees, what data, what it's about. Check
  every quote at its source.
- **Mode:** documentary, interpretive or generative.
- **Method and colophon.** Paste `run.colophon(...).to_text()`; it already carries
  sources, ledger, credits and the run id. If you edit the statement after the final
  render, call `run.restamp("final.png", run.colophon(..., statement=...))` (and the same
  for the TIFF) instead of re-rendering; pixels are untouched.
- **Edition and format.** Size, paper or screen, loop length, plotter pens and paper.

Final files are saved through `run.save_png` / `run.save_tiff16`, so the colophon travels
inside them. Confirm with `export.read_png_text(path)["Description"]`.
