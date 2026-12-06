---
name: data-art
description: Conceive and make data-driven artwork from real data. Covers art pieces, fine-art prints, posters, wall pieces, generative and creative-coding studies, films and loops, and pen-plotter or SVG line art. In SolarSight the material is SDO/AIA EUV images, coronal-hole and active-region masks, and U-Net activations. Use when asked for something beautiful, striking or evocative made from data, an artistic or creative rendering, a solar portrait, or an art piece about the model. Provides a studio process, a survey of about 130 data artists, technique references, and the solarsight.art toolkit. Not for charts read for accurate values (use dataviz).
---

# Data-driven art

Data art makes data *felt*. A chart is judged by how accurately a reader extracts values.
A data artwork is judged by whether it shows something true about the data that a chart
can't, and whether it holds as an image. Both stay honest to the data.

If the `dataviz` skill is also loaded, its rules govern charts. For an art piece, this
skill's rules win. When you break a dataviz rule on purpose, say which rule and why.

## What compelling data art is

These come from the survey (`references/survey.md`). Keep them in view at every stage.

1. **Motivated mapping.** The viewer can feel why the data takes this form. Arbitrary
   colormaps and particle effects fail this test (Manovich).
2. **An owned point of view.** Neutrality is impossible. The best works commit "sins of
   visual analytics" on purpose (Viégas & Wattenberg).
3. **Two reading distances.** A whole that reads from across a room, and true data up
   close.
4. **Structure plus a measured perturbation.** Order with a precise amount of disorder
   (Molnár, Nees). Not noise.
5. **The rule is the work.** Write the rule in prose before writing code (LeWitt, Reas).
6. **Honesty about mediation.** Show how the data was made: instrument, gaps, labels,
   model (Semiconductor, Lombardi, Chalabi).
7. **Time and scale as material** (Ross, solargraphy, the Eameses).
8. **Generate wide, curate hard.** Most outputs are discarded (Hobbs).

## Scale the process to the request

- **Quick sketch** ("try something", "a study"): run Immerse, Sketch and Look in short
  form. Write a three-line brief: concept, mapping, mode. Return one contact sheet and
  your best render, with what's weak.
- **Full piece** ("an art piece", "a print", "the final"): run all eight stages, with
  the quotas below.

## The eight stages

Each stage has an output you can check. Don't skip one silently. If you shorten it, say
so in the journal.

### 1. Immerse
Look at the data before deciding anything. Load `references/solarsight.md`. View raw
frames across channels, dates and scales; masks against images; model outputs and their
failures. Note texture, anomalies, gaps, artefacts and what surprises you.
**Output:** an observation log in the brief, at least 15 specific observations for a full
piece. "AR loops in 171 fan out like iron filings" is specific; "the Sun is beautiful" is
not.

### 2. Find the idea
Load `references/modes.md` and `references/concept.md`. Generate 8–12 concepts across at
least 3 modes, each one sentence: "a piece that makes you see/feel X by doing Y to Z".
Cut to a shortlist of 3–4 with two questions: is the data load-bearing, and would you make
this if no tool made it easy? Score only the shortlist with the criteria in `modes.md`;
scoring all of them doesn't discriminate. Pick a spine mode and a counterweight mode. Look
up 2–3 precedents in `references/survey.md`.
**Output:** `art/<piece>/brief.md` (from `templates/brief.md`) with the chosen concept,
two runners-up, and the precedents it answers.
If the user wants options before choosing a piece, or a piece arrives from a pitch, use
the `solar-art-pitch` skill. It covers the wider art history of the Sun, audience
evidence and the frontier, and its pitches seed this stage.

### 3. Set the fidelity contract
Load `references/mapping.md` and `references/color.md`. Decide what must stay true, what
may be transformed, and how each data dimension maps to a visual one. Declare the mode:
documentary, interpretive or generative.
**Output:** the mapping table and honesty-ledger plan in the brief.

### 4. Choose medium and scale
Print size and viewing distance, loop length, or plotter page and pens. These set the
resolution, line-weight and detail budgets. Load the medium reference:
`references/stills.md`, `references/animation.md` or `references/plotter.md`.
**Output:** the format spec in the brief.

### 5. Sketch wide
Low resolution, many variants, parameter sweeps, contact sheets. Change one thing at a
time. Write the rule as text first. Push parameters to their extremes to find the
essence, then pull back (Lieberman).
**Output:** contact sheets (`solarsight.art.review.contact_sheet`) plus journal entries.

### 6. Look hard
Load `references/critique.md`. For each candidate, make a review set
(`review.review_set`, with a `mask` such as the disk so the dark crop finds a coronal
hole) and **read the files**: thumbnail, full frame and 1:1 crops. For before/after,
reuse the earlier crop windows (`crops=<earlier review.json>`) so the 1:1 comparison is
like for like. Write what's wrong before fixing it. Score against the rubric from the
first render at target size; for sketch-size iterations, a one-line note is enough.
**Output:** critique notes in the journal, with scores once at size.

### 7. Refine the craft
Render at full target size. Work on the tone curve, edges, grain, margins, colour,
dithering and line optimisation. Make a review set of the final, and read it.
**Output:** the final render at spec.

### 8. Finish
Title, a short statement, the colophon and the ledger, embedded in the files
(`studio.Run.save_png` / `save_tiff16` do this). Stop when the rubric is met and further
changes trade one virtue for another.
**Output:** final files plus `statement.md` in `art/<piece>/`.

## Hard rules

These target the agent's own defaults.
- **No chart furniture.** No axes, ticks, legends, colorbars or titles unless the concept
  needs them.
- **No default colormaps.** No viridis, jet, gray or the matplotlib cycle unless chosen
  and justified. Never present the AIA maps as the "real" colours; EUV has none.
- **Noise never replaces data.** Noise may be texture. Structure comes from data, and any
  added texture is an `addition` in the ledger.
- **Record every repair or addition.** Filled gaps, removed artefacts, smoothing, glow,
  grain: all go in the ledger.
- **Look before describing.** Read the review crops before saying anything about how a
  render looks. The Read tool downsamples big images, so a full-frame view hides banding
  and halos.
- **One strong idea.** Cut mappings that don't serve the concept.
- **Concepts come first.** Never choose a concept because a helper already exists. Tools
  follow concepts.
- **Name the model's output.** Model output is never presented as ground truth. Label
  masks as annotations or predictions, and say whose.
- **Check quotes.** About half of a checked sample of survey quotes needed correction.
  Verify a quote at its source before it appears in a statement or caption.

## Workspace and tools

```
art/<piece>/            tracked: brief.md, journal.md, statement.md, sketch code
outputs/art/<piece>/    git-ignored: one directory per run (renders, run.json, sketch copy)
art/_studies/           quick studies and pilots
```

For a study, keep it out of the piece folders:
`Studio("<name>", source_root="art/_studies", output_root="outputs/art/_studies")`.
Each run prints its directory when it ends, and `outputs/art/<piece>/latest` always links
to the newest run.

The media modules need the `art` extra: `uv sync --extra art --extra dev`.

`solarsight.art` (tested; run sketches with `.venv/bin/python`):

| Module | Use it for |
|---|---|
| `sources` | `SolarArchive().frame(sample_id, wavelength, size=, unit=)` returns a float frame plus valid and censored masks. Also `sample_ids(wavelength=, feature=, start=, end=)`, `labels()` (disk-normalised polygons), `label_mask()`, `carrington_windows`, `canonical_to_disk`, and `probability_maps` / `logit_maps` / `activations(run, sample_id)` (masked off-disk) |
| `tone` | `percentile_clip`, `asinh_stretch`, `log_stretch`, `gamma`, `invert`, `clahe`, `unsharp`, `mgn`, `chain`. Each returns image plus params |
| `color` | `ramp` (OKLab), `lightness_report`, `apply_ramp`, `duotone`/`tritone`, `chromatic_composite`, `tint` + `screen`, `aia_ramp`, `weighted_choice` |
| `export` | `PrintSpec`, `place(..., anchor=, return_placement=True)` (the `Placement` embeds masks onto the canvas), `quantize` (dithered), `save_png` / `save_tiff16` with ICC and metadata, plus readers and updaters |
| `studio` | `Studio(piece).run(name, params=, seed=)` records params, seed, git state and a sketch copy. Also `Ledger`, `Colophon`, `run.restamp` (new colophon, same pixels), `sweep`, `journal` |
| `review` | `contact_sheet` (≤1500 px), `side_by_side`, `review_set` (thumbnail, full and 1:1 crops; `mask=`, `crops=`) |
| `animate`* | `timeline` (real-time pacing, gap policy), `render_beat`, `accumulate`, `slit_scan`, `ease`, `FrameWriter` (H.264 / ProRes / VP9) |
| `vector`* | `Page`/`LETTER`, `disk_to_page`, `fit_to_page`, `hatch`, `clip`, `Drawing` (pen layers, plain mm SVG), `optimize`, `to_raster_preview`, `proof_pdf`, `vpype_stat` |
| `fields`* | `orientation_field` (along loops), `gradient_field`, `streamlines` (with separation), `seed_grid`/`seed_random`, `isolines`, `mask_rings` |

\* needs the `art` extra.

```python
from solarsight.art import color, review, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio

archive = SolarArchive()
studio = Studio("dark-archive")
with studio.run("asinh", params={"softening": 0.02}, seed=1) as run:
    frame = archive.frame("2014_01_03__00_00_11_34", 193, size=2048, unit="dn_per_s")
    run.data_from(frame)
    toned = tone.asinh_stretch(frame.data, softening=0.02, mask=frame.on_disk())
    run.ledger.record_toned(toned)
    rgb = color.duotone(toned.image, "#07040f", "#f3e6c8")
    run.ledger.record("duotone", dark="#07040f", light="#f3e6c8")
    run.save_png("asinh.png", rgb)
    review.review_set(rgb, run.path("review"), mask=frame.on_disk(0.97))
```

**Promotion rule.** Code moves from a piece's sketch into `solarsight.art` only when a
second piece needs it, or when it encodes data correctness. Add tests when it moves.

## Stage → reference

| Stage | Load |
|---|---|
| 1 Immerse | `references/solarsight.md` |
| 2 Idea | `references/modes.md`, `references/concept.md`, `references/survey.md` (index), plus `references/survey/*.md` for specific precedents |
| 3 Fidelity | `references/mapping.md`, `references/color.md` |
| 4–5, 7 Medium, sketch, refine | `references/stills.md`, `references/animation.md` or `references/plotter.md` |
| 6, 8 Look, finish | `references/critique.md` |
| Templates | `templates/brief.md`, `templates/journal.md` |

## Reporting to the user

Show the work, not adjectives:
- Give the paths to the final render and its review set.
- State the concept in one sentence.
- Give the mode and the colophon's ledger summary.
- Say candidly what is weak and what you'd try next.

Don't call your own work beautiful. Point to what the rubric says it achieves and where it
falls short.
