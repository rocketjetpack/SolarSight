# The fidelity contract: mappings and the honesty ledger

Load at stage 3. Decide what must stay true, what may change, and how each data dimension
becomes a visual one. Write the result into the brief before sketching.

## Place the piece

Lau & Vande Moere (2007) give two axes. Pick a point on each:
- **Mapping: direct ↔ interpretive.** Direct mappings follow perceptual standards
  (position, lightness, size proportional to value). Interpretive mappings involve
  stylistic decisions (texture, hand-drawn wobble, metaphor).
- **Focus: intrinsic ↔ extrinsic.** Intrinsic pieces help the viewer see the data itself.
  Extrinsic pieces carry a meaning around it (labour, perception, time, absence).

Then declare the **mode** that goes in the colophon:

| Mode | Contract | Example |
|---|---|---|
| documentary | Pixels or marks correspond to data values by a stated, monotonic mapping. Repairs are cosmetic and logged. Nothing is added | A tone-mapped 193 Å print with its curve published |
| interpretive | The data's structure governs the image, through declared stylistic choices. Additions are allowed if logged and not mistakable for data | Coronal-hole outlines redrawn as Graves-style dot fields |
| generative | The data seeds or parameterises a system. The output is not a picture of the data, and the statement must say so | Sunspot numbers driving a particle system (Di Bartolo) |

A piece may not present itself as documentary while doing interpretive things.

## The mapping table

One row per data dimension the piece uses. Fewer rows are better.

| Data | Visual variable | Mapping | Why this mapping (motivation) |
|---|---|---|---|
| 193 Å relative_log | lightness | asinh, limits −0.7..1.2, fixed across dates | dark = coronal hole, a literal correspondence |
| CH label polygon | line, 0.3 mm ink | direct vertices | the annotator's own line |
| model P(CH) | line opacity | 0.5 contour only | one decision, matching the run's threshold |

**Visual variables, roughly from most to least precise:** position, length, angle or
orientation, area, lightness, saturation, hue, texture or density, motion, blur. Precise
variables suit values the viewer should compare. Expressive variables (texture, blur,
wobble) suit uncertainty, quality and feeling.

**Motivated mappings for this data:**
- **Intensity → lightness.** Emission is light, which is the most literal mapping there
  is.
- **Wavelength → temperature order → colour order.** Chromatic order, 211 red, 193 green,
  171 blue (Rector et al.).
- **Model probability → opacity, blur or line confidence.** Uncertainty as visual
  uncertainty (Chalabi's wobble, Lombardi's dashed lines).
- **Annotator vs model → line style or medium.** Pencil vs ink, outline vs fill.
- **Time → position or sequence.** A strip, a spiral (Ross), a stack (solargraph),
  frames.
- **Rotation phase → angle.** Radial layouts for cyclic time (Nightingale).
- **Persistence → accumulation.** Repeated presence builds density.

**Arbitrary mappings to avoid** unless the concept specifically argues for them:
- Hue rainbows for continuous values.
- Size for categorical data.
- Particles whose motion is not driven by data.
- Colour coding of channels chosen "because it looks nice", with no ordering logic.

## Honesty ledger

Every transformation between the archive and the final pixels goes in
`run.ledger`, saved into the run record and embedded in every output file. Kinds:
- **transform:** tone curves, colour mapping, resampling, projection, crop.
- **repair:** filled gaps, removed artefacts, smoothed banding, inpainting.
- **addition:** anything not in the data: grain, glow, texture, noise, hand wobble.
- **selection:** which dates, channels, crops or outputs were kept, and why.

Tests of honesty, from the survey:
- **Kovesi:** does the colour mapping have flat spots that hide structure or bands that
  invent it? Run `color.lightness_report`.
- **Enhancement halos:** do MGN, unsharp or CLAHE create rims that read as real loops?
  Check the 1:1 crops.
- **Gaps:** is interpolation across missing days visible or declared?
- **Ground truth:** are model masks labelled as predictions and SCSS-Net polygons as
  annotations?
- **Colour claims:** never call a composite "true colour"; EUV has no colour.
- **Release:** would you be comfortable showing a solar physicist the ledger next to the
  image? Benson's standard is "an honest portrayal".

## Selection is authorship

Choosing which dates, which regions, which of 200 renders: all of these shape the
argument. Record the selection rule, not just the result. A fixed rule (every day; every
labelled CH; the first date of each rotation) is a Witness-mode strength. Cherry-picking
the most dramatic dates is a choice the statement should own.
