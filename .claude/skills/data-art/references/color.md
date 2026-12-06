# Colour

Load at stage 3. Colour is a mapping decision first and a taste decision second.

## Start from restraint

The strongest science-data art in the survey is mostly monochrome or limited:
- Semiconductor's grainy black and white.
- Ikeda's binary contrast.
- Celmins's graphite.
- Eliasson's single mono-frequency yellow.
- DesLauriers's two or three inks.

Hubble-style saturation is the outreach default; Kessler traces it to the Romantic
landscape sublime. **Begin with one hue or none, and add colour only when it carries a
data dimension.**

## Building ramps for continuous data

Use `color.ramp(anchors)`, which interpolates in OKLab and maps into gamut by reducing
chroma.
- **Monotonic lightness is the rule** for a single continuous variable. Check it with
  `color.lightness_report(ramp)`: `monotonic` should be True, `uniformity` under about
  0.5, `flat_fraction` near 0. Kovesi showed flat spots can hide a feature a tenth of the
  data range wide. The checker measures over 32 segments, so 8-bit colour tables aren't
  penalised for rounding.
- **Anchor colours** go in as hex or OKLCH (L 0–1, C up to ~0.37, h in degrees). Lightness
  carries the data. Hue and chroma carry mood.
- **Dark ends** around L 0.05–0.15 keep depth on screen and avoid blocking up in print
  (`stills.md`).
- **Duotone** (`color.duotone`) is two anchors, the classic print look. It is strong when
  the dark is slightly cool and the light slightly warm, or the reverse.
- **Tritone** puts a third anchor in the middle to shift the hue path. Keep lightness
  monotonic through it.

```python
from solarsight.art import color
r = color.ramp(["#06040d", (0.42, 0.09, 30), (0.78, 0.10, 75), "#fbf3e2"], 1024)
assert color.lightness_report(r)["monotonic"]
rgb = color.apply_ramp(toned.image, r)
```

## Multiple channels

- **Chromatic order:** `color.chromatic_composite({211: r, 193: g, 171: b})`. Tone each
  channel first, ideally with matched limits. This is Rector et al.'s convention.
- **Tint and screen:** `color.screen(color.tint(a, c1), color.tint(b, c2))`. Each channel
  gets its own hue; screen blending keeps overlaps luminous without clipping. Choose hues
  in temperature order.
- More than three channels in one image rarely reads. Use small multiples, time
  (cycling, Rinsler & Walsh's *SUN*), or pick.

## Categorical colour (marks, outlines, regions)

- **Few categories.** Separate them by lightness and hue together.
- **Weighted palettes.** Hobbs's 70/20/10: a dominant colour, a second, a rare accent
  (`color.weighted_choice`). Shift the weights across the canvas for large-scale
  structure.
- **Jitter.** Small hue jitter at fixed lightness gives a hand-made surface without
  breaking the encoding (`color.jitter_hue`).
- **The squint test.** Blur your eyes, or look at `thumb.png` from the review set. If the
  structure disappears, the composition depends on hue alone and is fragile.

## The AIA colormaps

`color.aia_ramp(wl)` gives sunpy's `sdoaia*` maps. They come from Karel Schrijver's
`aia_lct.pro` (2010), built from IDL's "Red Temperature" table and power ramps. They are
conventions, not perceptual designs. Measured with `lightness_report` (21 Nov 2026), all
seven are monotonic in lightness but uneven:

| Map | Uniformity | Steepest segment vs mean |
|---|---|---|
| AIA maps (304 best, 211 worst) | 0.39–1.06 | 3.0–6.8× |
| The example ramp above | 0.25 | 1.3× |

The AIA maps exaggerate contrast in part of the range and compress it elsewhere. They are
instantly recognisable as "NASA Sun". Using them signals
scientific lineage or quotes outreach imagery. Using them by default makes the piece read
as outreach. Decide which.

## Inversion

`tone.invert` before colouring makes EUV read as relief: loops become ridges, coronal holes
pale clearings (Alan Friedman's chromosphere). It's a strong, honest transform. Log it.

## Checklist

- Every hue carries a stated data dimension, or the piece is monochrome.
- Continuous ramps pass `lightness_report`.
- Channel colours follow an ordering principle, not taste alone.
- The palette survives the squint test (thumbnail).
- The AIA maps are used deliberately or not at all.
- All of it is recorded in the ledger (`run.ledger.record("ramp", anchors=[...])`).
