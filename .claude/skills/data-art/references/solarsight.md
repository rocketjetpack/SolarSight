# SolarSight as art material

Load at stage 1 (Immerse). The numbers here were measured on the archive on 21 November
2026 (`data/processed/scss_net_v2`). Re-measure if the cache is rebuilt.

## Inventory

| Material | What there is | How to get it |
|---|---|---|
| EUV frames | 868 observation dates, 2012-01-01 to 2015-12-30. 7 channels (94, 131, 171, 193, 211, 304, 335 Å), 6,021 frames | `SolarArchive().frame(sample_id, wl)` |
| Coronal-hole labels | 1,495 polygons on 522 dates, drawn on 193 Å | `archive.labels(sid)["coronal_hole"]` |
| Active-region labels | 2,945 polygons on 528 dates, drawn on 171 Å. 185 dates have both | `archive.labels(sid)["active_region"]` |
| Trained models | 10 U-Nets in `runs/`. 8 work at 512 px, 2 at 1024 px. Per-feature thresholds in `metrics.json` | `analysis.diagnostics.load_run("runs/<name>", device=)` |
| Model outputs | Logits, probabilities and every encoder/decoder activation | `sources.logit_maps`, `probability_maps`, `activations` |
| Disagreements | Per-object table for the test split (see below) | `outputs/diagnostics/test/<run>/objects.csv`, galleries alongside |
| Training curves | Loss and IoU per epoch for each run | `runs/<name>/history.csv` |
| The argument | What the model and labels disagree about, and why it's unresolved | `notes/TrainingStatus.md` |

**Reading `objects.csv`.** One row per connected component on the run's grid (512 px for
most runs; `x`, `y` and `bbox_*` are in those pixels). `kind="label"` is an annotated
object, and `kind="pred"` is a predicted one. `matched` says whether it overlaps any
object of the other kind:
- `label` + `matched=False`: a labelled patch the model rejects.
- `pred` + `matched=False`: a model detection nobody labelled.

For the reference run, CH has 17 rejected labels and 79 unlabelled detections; AR has 52
and 57. `prob_max` and `prob_mean` are the model's confidence. `z_<wl>` is the normalised
intensity per channel (0 is a typical disk). `gallery_id` matches the gallery images, and
`verdict` is empty, left for human review.

Splits: 519 train, 133 validation, 147 test, 66 buffer, 3 excluded. All of them load for
art. The reference model is `runs/unet_7ch_scratch` (7 channels, ResNet-34, 512 px).

## Time

- **Selecting by date.** `archive.sample_ids(start="2015-08-21", end="2015-09-04")` returns
  dates in [start, end). `samples["time"]` is UTC-aware, so comparing it with a naive
  `pd.Timestamp` raises a TypeError; pass `tz="UTC"` or let `sample_ids` do it. One
  rotation: `for n, s, e in carrington_windows(2167): archive.sample_ids(start=s, end=e)`.
  Rotation 2167 runs from 2015-08-11 to 2015-09-07.
- **Cadence.** Roughly one frame per day, at 00:00 or 23:59 UT (857 of 868). Gaps between
  consecutive dates: 545 are 1 day, 175 are 2 days, 109 are 3–4 days, 37 are 5–8 days,
  and 1 is 9 days. About 200–230 dates per year.
- **Rotation.** The Sun turns about 13° a day, a 27-day synodic rotation. Between
  consecutive dates every feature has moved. Crossfading daily frames ghosts. Animation
  needs derotation (reprojection with sunpy), a design that accepts the jump, or new
  downloads at higher cadence through `src/solarsight/data/helioviewer.py`. New downloads
  are a separate decision to make with the user.
- **The solar cycle.** 2012–2015 spans the maximum of solar cycle 24 (around April 2014).
  Active regions are plentiful; polar coronal holes shrink toward maximum and return
  after.

## The channels

| Å | Dominant emission | Temperature | What it shows |
|---|---|---|---|
| 171 | Fe IX | ~0.6 MK | Quiet corona and upper transition region; fine coronal loops, fan structures |
| 193 | Fe XII (+ Fe XXIV in flares) | ~1.5 MK (20 MK) | Corona; coronal holes are darkest here (the CH labels were drawn here) |
| 211 | Fe XIV | ~2 MK | Active-region corona; coronal holes also dark |
| 335 | Fe XVI | ~2.5 MK | Active-region corona; low counts, degrades fastest |
| 94 | Fe XVIII | ~6 MK | Flaring regions, hot AR cores; noisy and low-count |
| 131 | Fe VIII / Fe XXI | ~0.4 MK / 10 MK | Transition region, and flares |
| 304 | He II | ~0.05 MK | Chromosphere and transition region; filaments, prominences, network |

Source: Lemen et al. 2012, *Solar Physics* 275, 17 (the AIA instrument paper). Ordering
by temperature (304, 131, 171, 193, 211, 335, 94) is a motivated mapping. So is chromatic
order by wavelength (`color.chromatic_composite`: 211 red, 193 green, 171 blue).

## Units and where features sit

`relative_log` (the default) is log10(DN/s ÷ the frame's on-disk median). 0 is a typical
disk pixel, and the values are comparable across 2012–2015. Typical values, on the disk:

| Å | p1 | p50 | p99 | p99.9 | CH median | AR median |
|---|---|---|---|---|---|---|
| 171 | −0.55 | 0.00 | 0.88 | 1.11 | −0.16 | 0.54 |
| 193 | −0.61 | 0.00 | 0.87 | 1.13 | −0.48 | 0.60 |
| 211 | −0.65 | 0.00 | 1.02 | 1.29 | −0.56 | 0.71 |
| 304 | −0.41 | 0.00 | 0.78 | 1.10 | −0.19 | 0.39 |
| 94 | −0.41 | 0.00 | 1.25 | 1.69 | −0.30 | 0.87 |
| 131 | −0.46 | 0.00 | 1.05 | 1.38 | −0.27 | 0.66 |
| 335 | −0.31 | 0.00 | 1.24 | 1.58 | −0.30 | 0.86 |

Coronal holes stand out in 193 and 211 and barely at all in 171. Active regions are bright
everywhere. Fixed limits for a series, such as `percentile_clip(limits=(-0.7, 1.2))`,
keep brightness from pumping between dates. Use `dn_per_s` (linear) for asinh or MGN.

## Resolution and bit-depth budget

- **Cache, 1024 px.** Registered (disk centred, north up, radius 400 px), 8-bit. The
  registration was done in uint8. Fast, and good for sketching and series.
- **Native, 4096 px.** Helioviewer JPEG2000, 8-bit, lossy (about 1 MB per frame). Loads in
  under a second. Registered in float after unit conversion (disk radius 1600 px). About
  97% of the canonical grid is covered; the rest is corners (`frame.valid`).
- **Print.** 4096 px is 34.7 cm at 300 ppi and 69 cm at 150 ppi. Beyond about 70 cm, the
  piece must be designed for viewing distance, or treat its pixels as material.
- **The staircase.** Every unit is a 256-step function of the byte, so a 193 Å disk has
  about 250 source levels. Registration in float interpolates between them (millions of
  distinct values), but adds no information, and flat regions still step. Strong curves
  band, so dither on export (`export.quantize` does by default). Banding is worst in
  coronal holes, which are also where JPEG2000 artefacts show at 1:1.
- **Censoring.** Bytes 0 and 255 are censored (`frame.censored_low` / `censored_high`).
  On the disk almost nothing is censored (≤0.05% high, at flare and AR cores). Off the
  limb, 28–42% of pixels sit at the floor, rising to 40–60% beyond 1.15 R☉. **The faint
  outer corona is not in this data.** Off-limb pieces must work within about 1.15 R☉ or
  embrace the floor.
- **The floor moves.** In `relative_log`, byte 0 maps to a different value on each date,
  because the frame's median changes. Fixed tone limits therefore don't give a constant
  off-limb background across a series. Set `censored_low` pixels to one value yourself,
  and log it as a `transform`.
- **Model outputs.** Most runs predict at 512 px. `logit_maps(size=4096)` upsamples logits
  before the sigmoid, so smooth boundaries remain. For plotter work, contour the logits
  with sub-pixel accuracy (`skimage.measure.find_contours`) rather than upsampling a
  thresholded mask.

## Geometry

- **Canonical grid.** Disk centre at ((size − 1) / 2, (size − 1) / 2), radius 0.390625 ×
  size, solar north up, east on the left. The frame spans ±1.28 R☉.
- **One pixel.** At 4096 px, one canonical pixel is about R☉/1600 ≈ 435 km, roughly AIA's
  0.6″.
- **Label polygons** are disk-normalised: (x, y) in solar radii from the disk centre, y
  down. `Frame.to_pixels(polygon)` maps them into any frame, registered or not. For vector
  output, use them directly with no raster round-trip.
- **Projection is an argument** (Denes). The disk is the default view; Carrington strips,
  polar views and latitude × time are alternatives, and each says something different.

## Artefacts and their stories

Keep, document or repair each, and record the choice in the ledger.
- **JPEG2000 compression.** Blocky texture in dark regions at 1:1.
- **8-bit banding.** Contour-like steps under strong stretches.
- **Level-1.0 frames.** About 105 per channel, scattered between January 2012 and May 2013
  and interleaved with level-1.5 frames. The archive harmonises them onto level 1.5, but
  94, 131 and 335 on those dates are the least certain (`frame.meta["processing_level"]`).
- **Saturation.** Censored-high pixels at flare cores; the true peak is unknown.
- **QC exclusions.** 30 frames were removed (calibration images, loop-open, missing
  pixels). They are gaps, like Ross's cloudy days.
- **Missing channels.** Some dates lack a channel (94: 848 of 868 available). Check
  `available_<wl>` or `archive.sample_ids(wavelength=)`.

## Whose labels these are

SCSS-Net's custom labels (Mackovjak et al. 2021) are hand-curated polygons. They were
seeded from the automated SPoCA catalogue and revised by people; some faint, crude 4–6
vertex polygons look like later human additions. The outlines are smoothed, uncertain by
more than a pixel, and inconsistent in coverage. May–June 2015 has about 4 model-found
coronal holes per image against about 2.8 labelled. Treat the labels as authored
annotations, not ground truth (Ridler: labelling is authorship). SCSS-Net is GPL-3.0;
derived label data isn't redistributed.

## What the model does

- **Inputs.** The U-Net sees 7 EUV channels plus a geometry plane and 7 availability
  planes. It outputs one probability map per feature.
- **Scores.** Test IoU is 0.65–0.66 for CH and 0.67–0.69 for AR, about what independent
  methods achieve against each other.
- **Where it disagrees.** It finds dark, confident objects the labels lack (23% of CH
  error pixels) and rejects faint labelled patches. Some unlabelled detections are long
  dark lanes beside filaments in 304 Å: possibly filament channels, not coronal holes.
- **Unresolved.** "The model is better than the labels" is a hypothesis, not a result. A
  piece about the disagreement must not settle it by sleight of hand. Show both, and say
  whose is whose.

## Conceptual hooks

These are starting points for stage 2, not prescriptions.
- **The Sun's darkness.** Only coronal holes, across four years (Paterson's *History of
  Darkness*).
- **Two ways of seeing.** The annotator's outline and the network's probability, side by
  side or superposed (Akten; Lombardi's confidence coding).
- **What the model refuses to see.** Labelled patches it rejects, drawn as absences
  (Ọnụọha).
- **The daily rule.** One frame a day for four years, gaps left blank (Ross, Galileo).
- **Seven temperatures as seven voices.** Score-like small multiples (Ikeda; Whitney's
  harmonics).
- **The archetype.** The mean of every patch the model calls a coronal hole (Salavon).
- **Receptive fields.** What a single network unit responds to across the archive
  (Legrady's self-organizing map).
- **Rotation as rhythm.** The 27-day period as a structural beat.
- **The instrument.** JPEG2000 blocks and the 8-bit staircase as visible texture
  (Semiconductor).

## Recipes

```python
from solarsight.art.sources import SolarArchive, probability_maps, activations
from solarsight.analysis.diagnostics import load_run

archive = SolarArchive()
ids = archive.sample_ids(wavelength=193, feature="coronal_hole")       # time-ordered
frame = archive.frame(ids[0], 193, size=4096, unit="dn_per_s")          # native, float
ch = archive.labels(ids[0]).get("coronal_hole", [])                     # disk-normalised
outline_px = [frame.to_pixels(p) for p in ch]

run = load_run("runs/unet_7ch_scratch", device="cuda")
probs = probability_maps(run, ids[0], size=2048)                        # dict by feature
trace = activations(run, ids[0])                                        # every stage
mask = probs["coronal_hole"] >= run.thresholds["coronal_hole"]
```
