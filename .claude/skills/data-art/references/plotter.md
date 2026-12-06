# Pen plotter

Load at stages 4, 5 and 7 for plotter work. Needs the `art` extra (shapely).

## The machine

The user's plotter is **home-built, letter-size (8.5 × 11 in), and driven by their own
SVG-to-G-code generator**. `solarsight.art.vector` writes the most conservative SVG
subset:
- size in mm with a matching viewBox
- only `<path>` with absolute M/L
- no transforms, no fills, no CSS
- one Inkscape layer per pen

**The generator's exact constraints are unknown.** Before the first real plot, ask the
user:
- Which units and elements does it accept?
- How are layers or pens handled: one file per pen, or layers?
- What are the pen widths, the margin, and the drawing speed?

Record the answers here.

## What plots well from this data

A plotter draws lines. Find the lines in the data:
- **Label polygons**: the annotator's actual outlines, resolution-independent, straight
  from `archive.labels(sid)`. Map them with `vector.disk_to_page(page)`, with no raster
  round-trip.
- **Model confidence isolines**: `fields.isolines(logits, levels)` on
  `sources.logit_maps(run, sid, size=2048)`. Off-disk output is already masked. Use
  several confidence levels as several line weights or pens.
- **Loop-following streamlines**: `fields.orientation_field(frame.data)` on 171 Å, then
  `fields.streamlines(angle, seeds, separation=...)`. Seed by brightness with
  `fields.seed_random(..., weights=)`, and stop in structureless regions via `mask` from
  coherence. This is Hobbs's flow field, driven by the Sun's own geometry.
- **Rings around features**: `fields.mask_rings(mask, spacing, count)`, isobars around
  coronal holes.
- **Hatching**: `vector.hatch(polygon, spacing, angle)` fills a region with parallel lines.
  Density or angle can encode a value; holes are respected.
- **Intensity as line density**: hatch bands of a tone-mapped image at spacings set by
  brightness. Classic, but check that it isn't decoration.

## Recipe: two ways of seeing, letter page

```python
import numpy as np
from solarsight.art import fields, vector
from solarsight.art.sources import SolarArchive, canonical_to_disk, logit_maps
from solarsight.analysis.diagnostics import load_run
from solarsight.art.studio import Studio

archive, run_m = SolarArchive(), load_run("runs/unet_7ch_scratch", device="cuda")
sid = archive.sample_ids(feature="coronal_hole")[0]
page = vector.LETTER
to_page = vector.disk_to_page(page)                       # disk-normalised -> mm
d = vector.Drawing(page)
d.layer("annotator", "#1a1a1a", 0.3)
d.layer("model", "#2a4bd7", 0.3)
for poly in archive.labels(sid).get("coronal_hole", []):
    d.add(vector.transform(to_page, poly), "annotator", closed=True)
size = 2048
z = logit_maps(run_m, sid, size=size)["coronal_hole"]
px_to_disk = canonical_to_disk(size)                      # model grid pixels -> disk units
for line in fields.isolines(z, [0.0])[0.0]:               # logit 0 = probability 0.5
    d.add(vector.transform(to_page, vector.transform(px_to_disk, line)), "model")
with Studio("two-ways").run("letter") as run:
    run.data(sid, run="unet_7ch_scratch", size=size)
    stats = vector.optimize(d, merge_tolerance=0.1)
    run.ledger.record("optimize", kind="transform", **{"travel_after": stats["after"]})
    svg = d.save(run.path("plot.svg"), metadata=run.colophon(mode="documentary").to_dict())
    print(stats["after"], vector.vpype_stat(svg))
```

## Craft

- **Line weight is the pen.** 0.3 mm fineliner versus 0.8 mm marker changes everything.
  Choose by the smallest gap the design needs: lines closer than about 1.5 × pen width
  merge into a fill.
- **Density limit.** Paper buckles and ink pools under dense hatching. Keep spacing at
  least 2 × pen width for large areas.
- **Few pens.** Two or three inks force stronger structure (DesLauriers). Each pen is a
  layer, plotted as a separate pass.
- **Order and travel.** `vector.optimize(drawing)` sorts paths greedily, reverses them as
  needed, restarts closed loops at the nearest vertex, and joins touching paths. Check
  `stats()` before and after: travel should drop sharply.
- **Plot time.** `drawing.stats(draw_speed=, travel_speed=, pen_time=)` estimates minutes
  per layer. Tens of thousands of short paths mean hours of pen lifts; merge or simplify.
- **Simplify.** `optimize(..., simplify_tolerance=0.02)` drops sub-0.02 mm detail no pen
  can draw. Contours from 2048 px fields have many tiny segments.
- **Stay on the page.** `drawing.clip_to_page()` clips to the margins.
- **Decide on the limb.** Outlines alone float on the page with no sense of the Sun's
  disk. Draw the limb, imply it (rings, a field that stops at it), or omit it on purpose,
  and say which in the brief.
- **Plotter artefacts are part of the medium** (Hoff): wobble, ink build-up at path
  starts, pen skips. Don't fight them with density.

## Proofing and checks

- `vector.to_raster_preview(drawing, dpi=150)` gives an anti-aliased preview to run
  through `review.review_set`. Read the crops: are lines merging?
- `vector.proof_pdf(svg)` gives an Inkscape PDF at physical size. Print it on paper at
  100% to check scale.
- `vector.vpype_stat(svg)` is an independent check with vpype's own statistics (layers,
  length, pen-up distance), run in isolation via `uvx`. **vpype reports in CSS pixels**
  (96 per inch): divide by 3.7795 for mm. A letter page shows as 816 × 1056.
- `vector.read_svg_metadata(svg)` confirms the colophon is embedded.
- **The real test is the plot.** Hand the SVG, stats and proof to the user.
