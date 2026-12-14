# SolarSight: project source document for the report

*Compiled 2026-12-02 (training times in §9.6 and the general model added 2026-12-03; loss and encoder variants 2026-12-04, §11.8) from `notes/GeneralNotes.md`, `notes/TrainingStatus.md`,
`notes/CandidateDatasets.md`, `README.md`, the configs, the code, every `runs/*/metrics.json`,
`outputs/cross_eval/*.json`, `outputs/analysis/*`, the cache metadata in `data/processed/*`,
and the art briefs and journals. Numbers were read from files on disk; where a number in the
notes disagrees with the files, §18 says so.*

*Updated 2026-12-06: **the filament work was removed from the repository** (why: §1, last
results bullet; §12.2 follow-up; §17 item 5). The MAGFiLO/GONG ingest, the filament cache and
model code, their scripts, configs, notebooks and tests, the general CH/AR/filament model, the
three CH analyses that used filament predictions (§12.1, §12.2, §12.2 follow-up), and the run
records of every filament and general run are in git history at commit 640dbc0. Their
checkpoints, caches and outputs were deleted; the raw downloads were kept
(`data/sources/magfilo/`, `data/raw/gong/`). The filament sections below (§5.2–5.4, 7.5, 11.3,
11.7, 11.8, 12.1–12.4) stay as the record; files they name that no longer exist are in that
commit. The generic pieces built for filaments stay in the code: annotator votes as soft
targets, the central-meridian label mask, boundary-tolerant metrics, per-output selection
metrics, output weighting, tolerant Dice and clDice.*

This is a source document, not the report. It collects what was done, why, and what came out,
with enough detail and file references to write from and to check claims. It is organised
in pipeline order: goals → data → acquisition → preprocessing → model → training → evaluation
→ results → analyses → inference → visualisation/art. Limitations, open work and errata
follow.

**Conventions.**
- "IoU" is the mean of per-image IoU unless it says "pooled".
- Scores are on the **test** split, at thresholds chosen on validation, over the whole disk,
  unless stated otherwise.
- CH = coronal hole, AR = active region, Fil = filament.
- ⚠ marks a caveat that a reader of the report should hear about.

---

## Contents

1. [Summary](#1-summary)
2. [Goals and research questions](#2-goals-and-research-questions)
3. [Timeline](#3-timeline)
4. [Scientific background](#4-scientific-background)
5. [Data: sources and labels](#5-data-sources-and-labels)
6. [Data acquisition](#6-data-acquisition)
7. [Preprocessing](#7-preprocessing)
8. [Model](#8-model)
9. [Training](#9-training)
10. [Evaluation methodology](#10-evaluation-methodology)
11. [Results](#11-results)
12. [Scientific analyses beyond the headline metric](#12-scientific-analyses-beyond-the-headline-metric)
13. [Inference at scale: the 2010–2026 daily sweep](#13-inference-at-scale-the-20102026-daily-sweep)
14. [Visualisation and art](#14-visualisation-and-art)
15. [Engineering and reproducibility](#15-engineering-and-reproducibility)
16. [Limitations and threats to validity](#16-limitations-and-threats-to-validity)
17. [Open items and future work](#17-open-items-and-future-work)
18. [Errata: notes and files that disagree](#18-errata-notes-and-files-that-disagree)
19. [Key numbers](#19-key-numbers)
20. [References](#20-references)
21. [Glossary](#21-glossary)
22. [Appendix: where things live](#22-appendix-where-things-live)

---

## 1. Summary

SolarSight trains a U-Net to segment solar coronal holes, active regions and filaments in
full-disk images from the Atmospheric Imaging Assembly (AIA) on NASA's Solar Dynamics
Observatory (SDO). It then turns the detections, and the model itself, into scientific
visualisations and artworks. The work ran from 2026-11-11 to 2026-12-06. The filament part
was removed at the end (last results bullet below).

- **Data.**
  - Inputs are seven AIA extreme-ultraviolet (EUV) channels (94, 131, 171, 193, 211, 304,
    335 Å), retrieved as 8-bit JPEG2000 files through the Helioviewer API. They are registered
    to a common grid and normalised per frame to log brightness relative to the disk median.
  - The labels come from three published human-annotation sets:
    - **SCSS-Net**: coronal holes and active regions, 2012–2015, 1,053 annotations.
    - **MAGFiLO**: filaments drawn on GONG H-alpha and mapped onto AIA; 958 frames, 1–3
      annotators each.
    - **NSSC**: coronal holes, 2010–2024, 3,581 usable days. This is the independent
      reference.
- **Model.**
  - U-Net with a ResNet-34 encoder (segmentation-models-pytorch), 24.5 M parameters.
  - Input: 15 channels (7 EUV, a μ geometry plane, 7 availability planes). One sigmoid
    output per feature, trained with a masked BCE + Dice loss.
  - Training: 512 px (1024 px for filaments), AdamW, plateau schedule, early stopping on
    smoothed validation score.
- **Headline results.**
  - **CH/AR against SCSS-Net labels:**
    - Test IoU is 0.65–0.67 for CH and 0.67–0.69 for AR across ten configurations: encoder,
      initialisation, resolution, 1/2/7 channels.
    - No CH difference between configurations is distinguishable from zero (paired
      week-block bootstrap). The 95% interval on one run's CH IoU is about ±0.05.
    - These scores are at or above the published agreement between independent CH methods,
      IoU 0.43–0.63.
  - **The residual error is mostly definitional.** It comes from where a boundary lies and
    whether a faint region counts at all, not from pixel precision.
    - About a quarter of the area the model calls coronal hole without a label lies on
      filament channels. These are magnetically balanced (median flux balance 0.14 vs 0.41
      for labelled holes), so the annotators were right there.
    - The rest is unresolved.
  - **Filaments** (EUV inputs, H-alpha labels):
    - Boundary-tolerant F1 is 0.640 ± 0.002 at 1024 px and 0.607 ± 0.010 at 512 px (three
      seeds each). Resolution matters for thin features.
    - Human annotators agree with each other at tolerant F1 ≈ 0.81, but that is on H-alpha
      itself.
  - **Independent check (NSSC):**
    - On 62 shared test days the two human label sets agree at IoU 0.52.
    - The SCSS-trained model agrees with NSSC (0.54) at least as well as SCSS's own labels
      do, and with its own labels at 0.66.
    - Each label set is a different, self-consistent convention.
  - **One model, two conventions** (five seeds per arm, §11.6):
    - A single network trained on SCSS-Net and NSSC together, with one CH output per
      convention, matches each single-source specialist on that specialist's own labels:
      SCSS 0.654 ± 0.004 vs 0.651 ± 0.014; NSSC 0.659 vs 0.660, equal within ±0.004.
    - It is far more consistent across seeds than the SCSS-only specialist.
    - Its SCSS-convention output scores +0.058 IoU higher than the SCSS specialist on NSSC
      labels: about +0.03 within 2012–2015, the rest in other years.
    - A shared single output costs about 0.016 (SCSS labels) and 0.009 (NSSC labels) against
      the two-output model.
  - **One general model for CH, AR and filaments** (five seeds, §11.7): matches the
    specialists on coronal holes (0.658 ± 0.007 SCSS, 0.660 ± 0.002 NSSC) and the CH+AR model
    on active regions (0.677 ± 0.004), but trails the filament specialists (tolerant F1
    0.550 ± 0.005 vs 0.607 ± 0.010). Filaments get 15% of the loss. Equal output weights
    recover about 30% of the gap: 0.566 ± 0.008, two seeds, §11.8.
  - **Loss and encoder variants for filaments** (three seeds each, §11.8):
    - A tolerant Dice loss raises tolerant F1 to 0.644 ± 0.007, level with the 1024 px model.
      It does so partly by drawing filaments 15% thinner (IoU 0.304 vs 0.329).
    - clDice is worse (0.588).
    - EfficientNetV2-S equals ResNet-34 (0.606); ConvNeXt-Tiny is worse (0.552). ResNet-34
      stays.
  - **SCSS-only models extrapolate unpredictably to solar minimum.** On 2019 NSSC labels the
    five SCSS-specialist seeds score 0.22–0.60, while within their 2012–2015 training years
    the seeds' SD is 0.007. Models trained across 2010–2024 are stable there.
  - **Filament work removed (2026-12-06).** Filaments were added so the CH model would stop
    calling filament channels coronal holes. Measured afterwards (§12.2 follow-up):
    - joint SCSS-Net + NSSC training had already cut those false detections by about 80%
      (1.4% → 0.25% of predicted CH area on SCSS test frames, five seeds each);
    - adding filaments cut nothing further (0.36%);
    - vetoing CH detections that touch a filament lowers CH IoU.

    With no CH benefit, the filament model, the general model and the analyses that used
    filament predictions were removed (code and run records at 640dbc0). The filament
    results above are the record of that work.
- **Input problems found and fixed along the way:**
  - SCSS-Net polygons sit about (−10, +5) px off their features at 4096 px; corrected
    globally.
  - MAGFiLO labels need a 1.0102 scale to move from GONG to AIA.
  - Helioviewer files from June 2010 to January 2011 use a different byte scaling. Decoding
    them as standard compressed 193 Å contrast to 56%. Fixed with per-file decoding.
  - A polygon fill bug punched holes where polygons overlap; fixed.
  - One problem is found but not fixed: an 8-bit floor that censors coronal holes at solar
    minimum.
- **Inference and visualisation.**
  - The models were run on one frame per day from June 2010 to November 2026 (5,948 days).
  - Without retraining, the predictions reproduce the solar cycle qualitatively: active-region
    counts, latitudes (Spörer's law) and the polar coronal-hole share. This rests on the
    SCSS-only single-seed model, which is unreliable at solar minimum (§12.5, §11.6).
  - Since 12-07 a container runs the combined model on new frames every hour, tracks the
    holes and serves a scrubbable page over Helioviewer's images (§13.3).
  - Those predictions and the raw data feed about twenty art pieces: prints, films and
    proofs. The art work found two of the input problems above.

---

## 2. Goals and research questions

The project's stated goals (`notes/GeneralNotes.md` §Overview, `README.md`):

1. **Science and technical:** build an ML system that identifies and segments solar
   structures in SDO/AIA images, starting with coronal holes (193 Å), then active regions
   (171 Å), and later filaments.
2. **Visualisation and art:** turn the detections into compelling images: solar portraits,
   feature maps, views of model uncertainty, an atlas of features. The art has three
   audiences:
   - the science public (outreach, talks);
   - a data-visualisation master's crit;
   - the author's studio.

The questions the work actually pursued, in the order they arose:

| # | Question | Where answered |
|---|---|---|
| Q1 | Can a U-Net reproduce SCSS-Net's CH and AR annotations from multi-channel AIA input? Does using 7 channels help over the annotated channel alone? | §11.1 |
| Q2 | Once scores plateau, is the limit the model or the labels? | §11.1–11.2, `TrainingStatus.md` |
| Q3 | Are the model's "false positive" coronal holes real holes the annotators missed, or something else (filament channels)? | §12.1–12.2 |
| Q4 | Can filaments be segmented from EUV alone using H-alpha annotations, and what limits it? | §11.3, §12.3 |
| Q5 | Does the model agree with an independent human reference, not just its own training labels? | §11.4 |
| Q6 | Can one model learn from two label sets that follow different conventions? | §11.5 |
| Q7 | Applied to 16 years of unlabelled data, does the model reproduce known solar-cycle behaviour? | §12.5, §13 |
| Q8 | What does the model respond to? | §12.3, §14.2 |

Not reached:
- the interactive atlas (`outputs/atlas/` is empty; §17). The inference app became the live
  site (§13.3, 12-07);
- a hand-made "gold set" of labels (§17).

---

## 3. Timeline

Reconstructed from the notes, run and cache timestamps, git history (8 commits) and the
session log. All dates are 2026.

| Date | What happened |
|---|---|
| 11-11 | Project skeleton (uv, Python 3.12). SCSS-Net cloned as a submodule. Exploration notebook overlays SCSS-Net polygons on Helioviewer images. Pydantic annotation contract. Ingest of both archives: 1,053 of 1,070 records valid. |
| 11-12 | Pydantic model of the Helioviewer API and a frame retriever. All 7 channels fetched for every annotation (7,371 requests, about 3 h). |
| 11-13 | Preprocessing pipeline designed from the literature: data levels, calibration, registration, QC. Candidate-dataset survey (`CandidateDatasets.md`). |
| 11-14 | First training cache `scss_net_v1` (asinh intensity in the CHRONNOS style, no label-offset correction, no QC exclusions). |
| 11-16 | Cache `scss_net_v2` (relative-log intensity, level harmonisation, QC exclusions, label offset). First seven runs in one evening: `unet_7ch_scratch`, single-channel, two-channel and single-feature runs. SPoCA discussed as a further source. |
| 11-17 | `unet_7ch_1024` (batch 8) and `unet_7ch_r50`. |
| 11-18 | `unet_7ch_1024_b16`. U-Net architecture diagram in Graphviz, U-shaped. |
| 11-19/20 | Diagnostics across the ten runs. `TrainingStatus.md` concludes the labels, not the model, are the limit. |
| 11-21 | Data-art skill built from a survey of data artists. First art: Darkest Pass, Seven Passes, When/Script, Tracks (Drift, Skein). U-Net explainer page. |
| 11-22 | After a conference: MAGFiLO ingested, GONG→AIA alignment measured, filament cache, 9 filament runs (loss and limb audit, learning-rate fix, 512 vs 1024 px, 3 seeds). Filament/CH overlap analysis. HMI magnetograms fetched. Resumable checkpoints. Daily 2010–2026 frame sweep fetched. |
| 11-23 | Magnetic test of disputed CH detections. Filament model probes. Darkness Catalogue (Cycles) exposes the 2010 scaling problem and the 8-bit floor. JSOC synoptic pilot for the rotation film. |
| 11-24 | `daily_v1` predictions. Rotation film (Cycle 25 triptych, 13.4 min) and reel. Code cleanup started, then paused (`CleanupCheckpoint.md`). |
| 11-25/26 | Solar-art pitch skill and two pitch slates. The Excluded, Calibration Image, Transit Mosaic, Transit Film. Five design-forward proofs. |
| 11-29 | Integrity audit of the pipeline and evaluation; no faults found. Independent check against NSSC labels. Cache `nssc_v1`. NSSC specialists `nssc_ch_s42/s43`. |
| 11-30 | NSSC→SCSS fine-tunes, a second SCSS seed, cross-evaluation v1/v2. Early-2010 byte-scaling fix (`daily_v2`, `nssc_v2`). Combined SCSS+NSSC training (heads and shared, 2 seeds each). Cross-evaluation v3. |
| 12-01 | Agreement film ("Two Lights", CR 2286–2298) from the combined model. Discussion of video-native segmentation and tracking, model size, and a prompted query interface. |
| 12-02 | This source document. Seed study: 14 new runs give five seeds per arm (SCSS specialist, NSSC specialist retrained on `nssc_v2`, two-output and shared combined models). Cross-evaluation v4 and `scripts/compare_seeds.py` (§11.6). |
| 12-03 | Training times of all runs (§9.6). Two-output model demo notebook. Temporal-context check: averaging neighbouring days doesn't help (§12.7). Data-loading profile: CPU-bound, not storage-bound (§9.4). Discussion of a general CH/AR/filament model (§17). MAGFiLO cache rescaled (`magfilo_v2`). Per-output selection score; five seeds of the general model (`general_s42..46`, §11.7): coronal holes equal the specialists, filaments trail by 0.057 tolerant F1. NumPy huge-page stalls found and switched off (§9.4). |
| 12-04 | Loss options in the trainer (output weighting, tolerant Dice, clDice; §9.1). Encoder benchmark (§8.1). 14-run sweep (§11.8): tolerant Dice +0.037 tolerant F1 on filaments but 15% thinner; clDice worse; EfficientNetV2-S equals ResNet-34, ConvNeXt-Tiny worse; equal output weights recover ~30% of the general model's filament gap. |
| 12-06 | Filament work removed (§1). Agreement film refined in 30 s 4K tests: afterglow, push-in, textured Sun, and a framed layout with a live overlap readout (§14.3). |
| 12-07 | Public API: `import solarsight; solarsight.detect(time)` (§13.1). It fetches the 7 channels, preprocesses exactly as in training (bit-identical inputs) and runs the combined model; about 1 s per time on CPU once downloaded. Lean core dependencies, with a `research` extra. Full 4K agreement film rendered (10.7 h, §14.3). Coronal-hole tracking measured, planned and built (§13.2): one ID per hole per disk passage, a 2010–2026 catalogue (3,342 hole tracks), `solarsight.track`. Finding: holes that "appear" on the disk are mostly the model's view, not formation. The live site built (§13.3): the tracker made cadence-independent (the archive catalogue unchanged, table for table), a SQLite catalogue that grows frame by frame, an hourly ingest, an API and a scrubbable page over Helioviewer's images, a container, and the seed catalogue from the archive. Release `model-v1` published and the repository made public; the site built and running on the author's workstation, first pass tracked (§13.3). An assessment of the work and what publication needs (§17.1); the notes corrected against the files (§18). |

---

## 4. Scientific background

*(For the report's introduction; the project's own literature notes are in `TrainingStatus.md`
§3.3 and `GeneralNotes.md` 2026-11-22/23.)*

- **Coronal holes (CH):**
  - Regions of open, predominantly **unipolar** magnetic field.
  - Dark in EUV, especially 193 and 211 Å, because the plasma there is less dense and
    cooler.
  - Sources of the fast solar wind, so they matter for space-weather forecasting.
  - They persist for days to months and recur every ~27-day rotation.
- **Active regions (AR):**
  - Strong, bipolar magnetic concentrations around sunspots.
  - Bright in EUV; SCSS-Net drew them on 171 Å.
- **Filaments:**
  - Cool dense plasma suspended along **polarity inversion lines**.
  - Dark, thin and elongated on the disk. Classically observed in H-alpha; also dark in EUV,
    where they look broader and softer.
  - **Filament channels** are the broader dark lanes around filaments in 193 Å. They can look
    like coronal holes in EUV, but are magnetically balanced rather than unipolar.
- **Why segmentation is hard:**
  - There is no single definition of a boundary. Nine published CH methods applied to the
    same hole gave areas varying 4.5× (Reiss et al. 2021).
  - Pairs of independent methods agree at IoU 0.43–0.63 (`TrainingStatus.md` §3.3).
  - EUV intensity alone cannot separate a coronal hole from a filament channel. Magnetic
    data can.
- **Prior ML work:**
  - **SCSS-Net** (Mackovjak et al. 2021): a U-Net on single AIA channels, with labels
    derived from the SPoCA algorithm and revised on Zooniverse.
  - **CHRONNOS** (Jarolim et al. 2021): a CNN on 7 AIA channels plus HMI; IoU 0.63 against
    manual CATCH maps.
  - Illarionov & Tlatov 2018: U-Net CH segmentation.
  - CHASM-SWPC (Beck et al. 2025): SWPC forecaster maps.
- **Instruments:**
  - **SDO/AIA**: full disk at 4096², 0.6″/px, 12 s cadence; seven EUV channels sensitive to
    temperatures from ~0.05 MK (304, chromosphere/transition region) to ~10 MK (94, 131
    flaring).
  - **SDO/HMI**: line-of-sight magnetograms.
  - **GONG**: ground-based H-alpha network.

---

## 5. Data: sources and labels

### 5.1 Image sources

| Source | What | Used for | Access |
|---|---|---|---|
| **Helioviewer API** JP2 | AIA, 7 EUV channels, 4096² 8-bit JPEG2000 quicklook (QUALITY bit 30), level 1.0 or 1.5 | All training, validation, test and daily inputs | `api.helioviewer.org/v2/{getClosestImage, getJP2Header, getJP2Image}` |
| Helioviewer static archive | Same JP2s at ~36 s cadence | Art only (4K films, lunar transit) | `helioviewer.org/jp2/AIA/...` |
| **JSOC AIA synoptic** | Level 1.5 FITS, 1024², 2-min cadence, full dynamic range (no 8-bit floor or ceiling) | Art only (rotation and agreement films) | `jsoc1.stanford.edu/data/aia/synoptic` |
| **HMI `hmi.m_45s`** | Line-of-sight magnetograms in Gauss, 4096² | Magnetic test of CH detections (§12.2); art (Potential) | JSOC via VSO/sunpy Fido |
| **GONG H-alpha** | JPEGs plus headers, the images MAGFiLO was drawn on | Filament label alignment | NSO, URLs listed in MAGFiLO |

⚠ The training inputs are Helioviewer 8-bit quicklook JP2s, not science-grade FITS:
- the bytes are a log (sqrt for 171) scaling of DN/s, clipped at a floor and a ceiling;
- §7.4 inverts that scaling, but clipped pixels stay censored;
- AIA 1600 from Helioviewer has a wrong R_SUN (1.2% too large) and is not used.

### 5.2 Label sources

| | **SCSS-Net** | **MAGFiLO v1.0** | **NSSC CH submodule (V3)** |
|---|---|---|---|
| Feature | CH (on 193 Å), AR (on 171 Å) | Filaments (on GONG H-alpha) | CH (on AIA 193) |
| Reference | Mackovjak et al. 2021, MNRAS 508, 3111 | Ahmadzadeh et al. 2024, Sci. Data 11, 1031 | Li et al. 2026, Sci. Data 13, 1645 |
| Distribution | GitHub `space-lab-sk/scss-net`, `ar_custom.zip` / `ch_custom.zip` (git submodule) | Harvard Dataverse doi:10.7910/DVN/J6JNVK (COCO JSON; images by URL) | Science Data Bank doi:10.57760/sciencedb.space.03541 (one 4.72 GB archive; NumPy masks) |
| Licence | GPL-3.0 (repository) | **CC BY-NC 4.0** | CC BY 4.0 |
| Who drew them | SPoCA algorithm output, revised by humans on Zooniverse | 41 trained annotators in double-blind triplicate batches, two-stage review, expert final pass | SEPC forecasters (China) in LabelMe, cross-checked against SWPC maps; later partly relabelled by their model "SV1" with human review (not marked per mask) |
| Format | Polygons in 4096 px coordinates, text files | COCO polygons, spines, bboxes, chirality | 512² binary masks, frame edge at 1.1 R☉ |
| Coverage | 2012–2015; 1,070 files → 1,053 valid (528 AR, 525 CH) | 2011–2022, filament-rich intervals; 958 frames, 10,244 filaments, 1,593 annotation instances | Masks 2010–2024 (first usable 2010-08-01, last 2024-05-31); 3,824 masks → 3,581 usable days |
| Known conventions and omissions | Crude polygons (often 4–10 vertices); coverage varies (§11.2) | Skips filaments beyond about ±70° from the central meridian and "too small or too faint" ones | Omits some polar CHs (checked: not systematic in 2012–15) and non-NOAA ARs; draws holes larger than SCSS (area ratio 1.12–1.27) |
| Independence | — | Independent (different instrument and feature) | **Independent of SPoCA**, so a fair external CH reference for SCSS-Net models; only partly independent of SWPC/CHASM |

Inter-annotator agreement measured here (not reported by the MAGFiLO paper):
- pairwise IoU median 0.48 at 1024 (0.51 at 512);
- tolerant F1 0.81 at 1 px at 512;
- a median of 90% of one annotator's filaments are also drawn by the other.

Annotators agree on which filaments exist and disagree on the outlines of thin structures
(`GeneralNotes.md` 2026-11-22).

### 5.3 Datasets considered

From `notes/CandidateDatasets.md`, surveyed 11-13 and verified 11-22:

- **Taken up:** MAGFiLO (11-22) and NSSC (11-29).
- **Considered and not used:**

| Dataset | Why not used |
|---|---|
| ARPIL / SuryaBench AR | Automated HMI thresholds: a magnetic AR definition, not EUV. |
| DETACH | Automated Mask R-CNN; training labels undocumented. |
| CATCH | Parameters only, no boundaries. |
| CHRONNOS | Labels not released; trained on SPoCA-CH, so not independent of SCSS-Net. |
| HEK SPoCA | Not independent of SCSS-Net. |
| KASI DeepSDO | Bounding boxes and captions only. |
| CHASM-SWPC | Considered as a third CH reference. Loading its models was blocked in the session; dropped once NSSC was in hand. |
| SPARDA, Solar Jet Hunter, Reiss et al. 2024 benchmark (29 images) | Off-limb only, box-level, or too small, respectively. |

No public human-drawn mask set was found for sunspots, bright points, loops, plage, filament
channels or EUV waves.

### 5.4 Inventory of what was built

| Cache (`data/processed/`) | Built | Content | Train / val / test / buffer / excluded |
|---|---|---|---|
| `scss_net_v1` | 11-14 | 868 samples, asinh intensity (superseded) | 520 / 133 / 149 / 66 / 0 |
| **`scss_net_v2`** | 11-16 | 868 samples, 6,021 frames, CH+AR labels | **519 / 133 / 147 / 66 / 3** |
| `magfilo_v1` | 11-22 | 939 GONG observations paired with AIA, 6,509 frames, filament votes | 507 / 147 / 177 / 78 / 30 |
| **`magfilo_v2`** | 12-03 | `magfilo_v1` with the 42 January-2011 frames (6 training samples) re-decoded; images, labels, votes and splits unchanged; validation and test inputs identical | **507 / 147 / 177 / 78 / 30** |
| `daily_v1` | 11-22 | 5,948 days, 41,591 frames, no labels | all "daily" |
| `daily_v2` | 11-30 | `daily_v1` with early-2010 files re-decoded (image bytes hard-linked) | all "daily" |
| `nssc_v1` | 11-29 | NSSC masks on `daily_v1` frames | 2,216 / 604 / 485 / 276 / 2,367 (no mask) |
| **`nssc_v2`** | 11-30 | NSSC masks on `daily_v2` frames (same ids and splits) | **2,216 / 604 / 485 / 276 / 2,367** |

`magfilo_v1` and `magfilo_v2` were deleted on 2026-12-06 with the filament work. They can be
rebuilt from the raw MAGFiLO archive and GONG images with the code at 640dbc0.

Labels per split in `scss_net_v2`:

| Split | Samples | CH-labelled | AR-labelled | Both |
|---|---|---|---|---|
| Train | 519 | 324 | 301 | 106 |
| Validation | 133 | 66 | 91 | 24 |
| Test | 147 | **90** | **98** | 41 |

⚠ So the SCSS-Net CH test set is **90 images in 8 months (34 ISO weeks)**, and the AR test
set is 98 images (36 weeks). That is the source of the wide confidence intervals in §11.

---

## 6. Data acquisition

### 6.1 Helioviewer API pipeline

Code: `src/solarsight/models/helioviewer.py`, `data/helioviewer.py`, `data/frame_store.py`,
`data/fetching.py`, `data/scss_net_images.py`.

Each (time, channel) takes three calls:
1. `getClosestImage(date, sourceId)` returns an image id.
2. `getJP2Header(id)` returns the FITS header as XML. The time tolerance is checked here,
   before the ~1 MB download.
3. `getJP2Image(date, sourceId)` returns the JP2 bytes.

Every file is validated:
- JP2 signature;
- wavelength matches the requested source id;
- **the header embedded in the JP2 equals the header that was time-checked** (because
  `getJP2Image` selects by date, not id).

The client sends User-Agent `SolarSight/0.1.0`. It retries 5 times with backoff 2 on
429/502/503/504 and honours Retry-After. HTTP 500 is not retried, because Helioviewer uses it
for "no data".

**Frame store** (`data/raw/helioviewer/aia/<wl>/<YYYY>/<MM>/<stem>.jp2` plus a `.json`
sidecar):
- The sidecar holds sha256, size, image id, the full header, retrieval time and the query.
- Each file is fully decoded before it is written. Writes are atomic: temp file, fsync,
  rename, with the JP2 written before its sidecar.
- Stored bytes are never silently replaced: a mismatch raises a conflict error.
- `verify()` re-hashes and re-decodes the whole store; it runs in parallel, about 25 min.
- The store is shared by the SCSS, daily and MAGFiLO fetches, so frames are reused.

**Manifests** (`data/manifests/*.jsonl`):
- Append-only JSON Lines; the latest record per key wins.
- A lock file allows one run at a time.
- Runs resume where they stopped.
- A run aborts after 10 consecutive network or server failures.

### 6.2 Time-matching rules

| Use | Target | Tolerance |
|---|---|---|
| SCSS-Net annotation frames | annotation `DATE` | ±60 s. The annotated channel must be the *exact* annotated frame (<5 ms) with RADIUS/R_SUN within 0.99–1.01 |
| CH + AR annotations merged into one sample | — | ≤60 s apart |
| Daily sweep | 00:00 UT each day | ±6 h, nearest frame |
| MAGFiLO → AIA | GONG observation time | ±10 min |
| HMI for the magnetic test | SCSS frame time | ±3 min, nearest |
| NSSC mask → daily frame | mask time | ≤12 h, one-to-one |

### 6.3 What was fetched

| Fetch | Requests | Stored | Failed | Notes |
|---|---|---|---|---|
| SCSS-Net frames (11-12) | 7,371 (1,053 × 7) | 7,310 (6,389 distinct frames) | 61, all "no frame within 60 s" | Annotated channel: 1,053/1,053 exact; RADIUS/R_SUN median 0.9988. Other channels' median offset 8–12 s |
| Daily sweep (11-21/22, ~6 h) | 42,259 (6,037 days × 7, 2010-05-13 → 2026-11-21) | 41,591 | 668, all "no frame within 6 h" | 5,930 days with all 7 channels; 89 with none (64 in 2010, mostly before Helioviewer's first AIA frame on 2010-06-02). Offset from 00:00 UT: median 9.4 s, p99 223 s |
| MAGFiLO GONG images | 958 | 958 | 0 | 588 MB |
| MAGFiLO → AIA | 6,706 (958 × 7) | 6,509 | 197 | 917 of 958 observations have all 7 channels; offset median 8.6 s |
| HMI magnetograms | 156 (66 val + 90 test CH samples) | 156 | 0 | Offset median 10.6 s |
| NSSC archive | manual browser download (11-28); since 12-13 `scripts/fetch_nssc.py` | CH subset unpacked to Ceph | — | Downloaded by the user at first. The script reads only the CH masks from the 4.72 GB zip with HTTP range requests (about 22 MB, 37 s); its 3,824 files are byte-identical to the manual download |

Art-only fetches:
- JSOC synoptic: rotation pilot 2015 (5,714 files) and Cycle 25 (304 GB).
- Helioviewer 4K: 72,310 files (77.6 GB) for the rotation film, plus 3,207 files for the
  2019 lunar transit.

**Storage:**
- The repository and caches are on local NVMe on the workstation.
- Bulk raw data and archives are on Ceph: `/mnt/ceph/users/kmclennan/solarsight/{raw,processed,runs,art_archive}`.
- The local frame store is also packed into 1,386 verified zip shards on Ceph
  (`data/shards.py`, `scripts/archive_data.py`).

---

## 7. Preprocessing

### 7.1 Annotation ingest and validation

Code: `src/solarsight/data/scss_net_ingest.py`, `models/annotations.py`,
`scripts/convert_scss_net.py`.

- TXT files are read **directly from the ZIP archives**; originals are never modified.
- They are parsed into a strict Pydantic `SolarAnnotation`:
  - unknown fields rejected;
  - NaN and infinity rejected;
  - timestamps must carry a time zone.
- Checks:
  - archive and member path;
  - wavelength in the filename matches the archive;
  - exactly one `DATE` and one positive `RADIUS`;
  - polygon markers match the archive;
  - polygon ids are unique;
  - every coordinate is finite;
  - ≥3 vertices per polygon;
  - ≥1 polygon per file.
- **Rejection policy: if any part of an observation fails, the whole observation is
  dropped.** A visible but unlabelled feature would teach the model to call it background. A
  file with zero polygons is ambiguous ("none present" or "not labelled").
  - Result: 17 rejected: AR 5 (polygons with <3 vertices); CH 12 (4 with <3 vertices, 8 with
    no polygons).
  - Reports are in `data/annotations/reports/`.
- Coordinate convention: an upper-left origin was validated by overlay on 1,053/1,053 labels.
  Whether indexing is 0- or 1-based is recorded as unknown.

MAGFiLO conversion (`scripts/convert_magfilo.py`, `models/filaments.py`):
- COCO polygons and spines become `FilamentObservation` records in disk-normalised
  coordinates.
- Repeat annotations are kept as separate annotator instances: 548 frames annotated once,
  185 twice, 225 three times.
- 154 empty instances are flagged.

### 7.2 Sample construction (SCSS-Net)

`preprocessing/samples.py`:
- A CH and an AR annotation within 60 s become one sample with both labels.
- 868 samples result: 683 single-label, 185 CH+AR, merged pairs 3.5–31.5 s apart.
- Each label uses its exact annotated frame; the other channels use the nearest fetched
  frames.
- 6,021 frames in total (868 × 7 minus 55 missing).

### 7.3 Geometric registration

`preprocessing/frame.py`, `preprocessing/geometry.py`:

- Each JP2 is decoded at JPEG2000 reduction level 2 (4096 → 1024).
- It is warped with a 2×3 affine built **from its own header**: CRPIX centre, R_SUN scale,
  CROTA2 rotation.
- The result is a canonical grid: 1024², disk centred at 511.5, **R☉ = 400 px** (field of
  view ±1.28 R☉), solar north up. Warping is bilinear.
- Some 2012 frames are level 1.0 (not re-centred or rotated by the pipeline); the header
  affine handles both levels. 730 of 6,021 SCSS frames are level 1.0.
- Check: the fitted EUV limb has centre (511.5, 511.1) and radius 405.4 px. That is 1.3%
  above the photospheric R_SUN, as expected for the EUV limb.
- 50 daily frames from March–April 2018 are rolled 154–180°; the header affine un-rotates
  them.
- Training reads the 1024 cache and area-downsamples it to 512 at load time.

### 7.4 Intensity normalisation

`preprocessing/intensity.py`; applied at load time as a 256-entry lookup table per frame, so
the normalisation can change without rebuilding the cache. Steps:

1. **Level harmonisation** (level-1.0 frames only):
   - A per-channel quantile map from level-1.0 bytes onto level-1.5 bytes.
   - Fitted on April–August 2012, when both levels are interleaved.
   - Applied only to channels whose levels differ by more than 3 bytes: 94, 131, 193, 211,
     335.
2. **Bytes → DN/s**, inverting Helioviewer's documented scaling `HV_SCALING`: log10 between
   per-channel limits; sqrt for 171.
   - Checked frame by frame: the inverted mean is divided by the header's DATAMEAN/EXPTIME
     (the "inversion ratio").
   - Byte 0 and byte 255 are censored.
3. **Relative log**: y = log10(DN/s ÷ the frame's on-disk median DN/s), with the median taken
   within 0.95 R☉. This removes exposure, detector degradation and solar-cycle brightness
   trends to first order.
4. **Clip** to consistent per-channel limits:
   - floor = 99th percentile of frames' byte-0 values;
   - ceiling = 1st percentile of byte-255 values;
   - relaxed so at most 1% of on-disk pixels are clipped.
5. **Z-score** with mean and standard deviation from **training-split, non-excluded frames
   only**. Constants are in `data/processed/scss_net_v2/preprocess_config.json`. For example
   193 Å: clip [−0.72, 1.11], μ 0.029, σ 0.306.
6. **Per-file scaling for early Helioviewer files** (added 11-30):
   - Applies to files made before 2011-01-31 23:59 by `hvs_default_aia.pro` / jp2gen 0.8.
   - These were scaled per image in DN, not DN/s, from 1 DN to min(dataMax, DATAMAX), with no
     fixed min or max. `intensity.frame_scaling` reads the setup from each file's header.
   - Unknown setups (7 frames on 2010-07-01) are flagged and excluded.

The aiapy degradation factors (V10 table, pinned in `data/calibration/`) are stored per frame
as **metadata only**. The relative normalisation makes them unnecessary for training.

Earlier design (`scss_net_v1`, 11-14): a CHRONNOS-style asinh stretch with per-channel
maxima. It was replaced by the relative-log scheme for v2. The notes don't record a
comparison run.

### 7.5 Label processing

- **Storage and rasterisation.**
  - All polygons are stored in **disk-normalised coordinates** (`labels.json`) and
    rasterised at load time at the training resolution, after the same geometric
    augmentation as the image.
  - Each polygon is filled separately: an earlier multi-polygon `fillPoly` call left holes
    where polygons overlapped (parity fill). That was fixed on 11-22 and affected no SCSS
    sample.
  - ⚠ `fillPoly` grows every polygon by about 0.5 px. It treats all label sets alike, but it
    matters when comparing against outside rasters: NSSC polygons cover 4% more area than the
    raw masks.
- **SCSS-Net offset correction.**
  - FFT contrast surfaces of all 1,053 labels show the polygons sit about **10 px west and
    5 px north** of their features at 4096 px: dx −10.1 [−10.9, −9.2], dy +5.1 [+4.3, +5.8],
    the same for CH and AR.
  - A global offset of (−10, +5) is applied (`configs/preprocess.yaml` `labels.global_offset_px`).
  - The residual is (−0.08, +0.10) px overall.
  - ⚠ Per-feature-year residuals of 3–7 px remain uncorrected (CH 2014–15 dy about +6).
- **Label QC.**
  - CH contrast median 0.43 on 193 (darker than the disk); AR 2.02 on 171 (brighter).
  - 0 labels have low contrast; 1 CH polygon self-intersects.
  - QC flags labels but does not exclude them (`exclude_flagged_labels: false`).
- **Overlap rule.** Pixels labelled as both CH and AR in one sample are left out of the loss
  and metrics.
- **MAGFiLO GONG → AIA alignment.**
  - GONG headers give zeros for the limb fit, so disk centre and radius are fitted from each
    JPEG's limb (residual rms median 0.78 px).
  - GONG JPEGs were confirmed solar-north-up against AIA 304 at P from −26° to +26°.
  - A "darkness scan" found that labels on AIA want a global scale of **1.0102** (95% CI
    1.0099–1.0117; 848 observations, 9,871 filaments, corrected for the scan's own 1.0008
    bias). Rotation is +0.2° (recorded, not applied).
  - This matches the documented geometry: the fitted 904 px radius vs NSO's 900 px remap,
    times the H-alpha limb height.
  - A whole-disk image registration gave 1.03, which is not physical. It is kept as a
    diagnostic only.
- **MAGFiLO soft targets.**
  - The target is the fraction of annotators marking a pixel (`annotator_votes: mean`).
  - Metrics count a pixel as filament where ≥50% of annotators marked it.
  - Empty instances are not votes when others drew filaments. Frames where *every* instance
    is empty (70, clustered at solar minimum) are kept as negatives.
- **MAGFiLO limb exclusion.** Annotators were told to skip filaments beyond about ±70° from
  the central meridian, so the loss and metrics leave that region out (about 6% of the disk;
  B0 from each sample's time).
- **NSSC.**
  - Each mask is traced into polygons: 4× upsample, contours, holes dropped, simplified at
    0.5 px. Median IoU against the raw mask is 0.957.
  - Polygons are moved to the frame time with Howard et al. (1990) synodic differential
    rotation. Masks are mostly drawn 03–05 UT, frames are ~00 UT; the gap has median |Δt|
    4 h, maximum 12 h.
  - Each frame takes at most one mask: 195 masks drawn around 13 UT lose to the next day's
    03 UT mask (`frame_taken`).

### 7.6 Quality control

`preprocessing/qc.py`; thresholds in `configs/preprocess.yaml`. Every frame gets flags; only
listed flags exclude it.

- **Header checks:** size ≠ 4096; centre >50 px from nominal; R_SUN outside 1550–1650;
  CDELT outside 0.598–0.602 (all exclude).
- **QUALITY bits** (JSOC keyword document AIA02840 Rev. K, Appendix 3, in `docs/`):
  - Excluded: 0, 8–18, 20, 21, 31. These cover flatfield missing, missing pixels, not in
    science mode, eclipse, dark, ISS loop open, calibration image, focus, image quality, and
    image not available.
  - Expected and ignored: 2 and 30 (quicklook).
- **Other excluding flags:** `missing_pixels` (MISSVALS > 0), `sha256_mismatch`,
  `unknown_byte_scaling`.
- **Recorded, not excluding:**
  - `inversion_outlier`: ratio more than 10% from its channel/level median;
  - `brightness_outlier`: robust |z| > 4 against a 27-day rolling median;
  - `saturation`: more than 0.5% of the disk at byte 255.
- **Manual review** of flagged frames in a Streamlit app (`app/frame_review.py`): 73
  decisions, 8 rejects (94 ×5, 211, 335 ×2).
- **Result in `scss_net_v2`:**
  - 30 frames excluded: QUALITY 18 ×14, 17 ×7, 21 ×7, manual 8, missing pixels 1.
  - A label whose annotated frame is excluded is unusable, so 3 samples became `excluded`.
  - Missing channels are not fatal: the model has availability planes (§8.2).
- **Daily sweep:**
  - 180 frames excluded in `daily_v1`, 187 in `daily_v2`.
  - QC caught the 2012 Venus transit and the 2019 and 2020 lunar transits.
  - It did *not* catch the 2010 mis-scaling: the inversion-outlier flag fired but does not
    exclude.

### 7.7 Splits and leakage control

`preprocessing/splits.py`.

- **Month-block splits, not random images.** Consecutive days show the same features, so a
  random split would leak.
- Each year holds out a two-month validation block and a two-month test block, rotated
  across seasons:

| Year | Validation | Test |
|---|---|---|
| 2012 | May–Jun | Nov–Dec |
| 2013 | Mar–Apr | Sep–Oct |
| 2014 | Jan–Feb | Jul–Aug |
| 2015 | Nov–Dec | May–Jun |

- Training samples within **7 days** of a held-out block become `buffer` and are not used.
- The same rotation extends to 2010–2024 for MAGFiLO and NSSC. 2012–2015 match exactly, so no
  test month of one cache is a training month of another.
- **Leakage check** (`scripts/cross_evaluate.py`, recomputed by hand): every validation and
  test day of either CH cache is ≥7 days from every training day of both caches. There are 0
  test samples on, or within 2 days of, a training day for any run.
- **With MAGFiLO as well** (general model, checked 12-03): every test sample of each of the
  three caches is ≥7.0 days from every training sample of all three. Two MAGFiLO validation
  samples (2011-12-26 and 12-29) are 5.3 and 2.7 days from an SCSS-Net training sample of early
  January 2012. Buffers are applied within each cache, and the year boundary falls between
  them. The training sample carries CH/AR labels only, and only checkpoint choice is affected,
  not test.
- ⚠ A 7-day buffer cannot stop a long-lived structure from appearing in both train and test.
  Coronal holes recur every ~27 days for months, and filaments last days to several
  rotations. The same hole can be trained on in one rotation and tested in another, at a
  different position and appearance. No sensitivity check with a longer buffer was run.

### 7.8 Input problems found and how they were handled

| Problem | How found | Effect | Status |
|---|---|---|---|
| SCSS-Net polygons offset (−10, +5) px at 4096 | FFT contrast surfaces over all labels | Systematic edge error of ~2.5 px at 1024 | **Fixed** (global offset); per-year residuals remain |
| MAGFiLO GONG → AIA scale | Darkness scan plus geometry | Filaments 2–4.5 px too far inward at 1024 | **Fixed** (scale 1.0102) |
| `fillPoly` parity holes where polygons overlap | MAGFiLO overlapping polygons | Holes in targets | **Fixed** (fill each polygon separately) |
| Soft Dice with soft targets drives predictions to 0/1 | Literature audit (Wang et al. 2023) | Mis-calibrated filament training | **Fixed** (Dice semimetric loss, identical for 0/1 labels) |
| Filament labels absent beyond 70° | MAGFiLO instructions | Model penalised for real limb filaments | **Fixed** (loss and metric mask) |
| Early Helioviewer byte scaling (June 2010 – Jan 2011) | Darkness Catalogue art (pale 2010 row) | 193 Å contrast compressed to 56%; a pixel 40 bytes below the median entered as z −1.17 instead of −2.00 | **Fixed** for `daily_v2`, `nssc_v2` and `magfilo_v2` (12-03; the filament specialists were trained on `magfilo_v1`). Not fixed: `daily_v1` 2010 predictions, art pieces that span 2010 |
| **8-bit floor at solar minimum** | Darkness Catalogue | 193 Å floors at 20 DN/s. With detector ageing (degradation 0.95 → 0.56) and a dim minimum corona, the floor in relative-log units rose from −0.88 (2011–14) to −0.44 (2019): coronal holes clipped far above anything seen in training. Raw-byte check (12-10; `daily_v2` bytes inside the `scss_nssc_heads_s42` outlines, ≥2 px inside, r ≤ 0.9 R☉): the share of hole pixels at byte 0 at 193 / 211 Å is 1–2% / 3–7% in 2011–14, 20–26% / 38–48% in 2017–20 and 16–19% / 34–39% in 2025–26, and 30% / 54% for the 20 Jan 2026 hole on the deck's slide 2. The Catalogue's grey rows show how close the floor sits to the median, not how much of the hole is clipped: in 2025–26 the brighter quiet Sun puts the floor deeper, so clipped holes print dark. Only 193 and 211 clip; at minimum the whole 335 Å disc sinks to 12–16 bytes and its hole contrast all but vanishes | **Not fixed**; a domain shift for minimum-year predictions. Effect measured 12-02: SCSS-only models score 0.22–0.60 on 2019 NSSC labels depending on seed; models trained across 2010–2024 are stable (§11.6) |
| Helioviewer AIA 1600 R_SUN 1.2% too large | Alignment side check | — | 1600 not used |
| Level-1.0 harmonisation fitted on 2012, applied to 2016–2018 level-1.0 daily frames (~2,600) | Data audit | Untested extrapolation; NSSC trains on those years | Open |
| `inversion_outlier` weak for 94/304/335 (standard-file ratios 0.57/1.12/1.13) | Data audit | Check uninformative for those channels | Open (flag never excludes) |

---

## 8. Model

### 8.1 Architecture

`src/solarsight/models/unet.py`; `configs/model_unet.yaml`.

- **U-Net** (Ronneberger et al. 2015) from `segmentation-models-pytorch` 0.6.0.
- **ResNet-34 encoder** (He et al. 2016):
  - 5 stages, so a 512² input is summarised at 16² in the bottleneck;
  - decoder with smp defaults (channels 256, 128, 64, 32, 16; skip connections at every
    scale).
- **Size:** 24,474,146 parameters (encoder 21.32 M, decoder and head 3.15 M). The ResNet-50
  variant has 32.56 M.
- **Input:** 15 channels. With ImageNet weights, smp adapts the first convolution by cycling
  the RGB filters across 15 inputs and rescaling, so pretraining helps less than for RGB.
- **Output:** one logit map per feature, no activation (the loss takes logits). Features are
  **independent sigmoids**, not a softmax, so the CH and AR masks can each be on or off.
- **Initialisation:** some runs use ImageNet, others train from scratch (`encoder_weights:
  none`); see the run table in §9.5. It made no measurable difference (§11.1).

The question "is ResNet-34 the right choice?" was raised on 11-24. The evidence is that
encoder size and initialisation don't move the metric (§11.1), so a bigger encoder is not
where gains are.

It was raised again on 12-04: ResNet-34 dates from 2015. That evidence covers CH and AR, and
only a bigger encoder of the same family (ResNet-50). No newer architecture had been tried,
and no encoder change on filaments, the task with headroom.
- Filaments sit at tolerant F1 0.607 against the annotators' 0.81.
- They gained from resolution (0.640 at 1024 px).

Candidates were benchmarked at 512 px, batch 16, bf16, channels-last, 15 inputs, on the
A6000; times are for a training step without compilation:

| Encoder | Year | Encoder params | Step | Peak memory | Finest skip |
|---|---|---|---|---|---|
| ResNet-34 | 2015 | 21.3 M | 98 ms | 5.8 GB | ½ (256 px) |
| ResNet-50 | 2015 | 23.5 M | 148 ms | 6.6 GB | ½ |
| EfficientNetV2-S | 2021 | 19.8 M | 152 ms | 8.6 GB | ½ |
| ConvNeXt-Tiny | 2022 | 27.8 M | 153 ms | 7.5 GB | ¼ (128 px) |
| ConvNeXt V2-Tiny | 2023 | 27.9 M | 296 ms | 11.1 GB | ¼ |
| MiT-B2 (SegFormer) | 2021 | 24.2 M | 219 ms | 10.7 GB | ¼ |

- **Stems.** ConvNeXt and the transformer encoders downsample by 4 at their first layer, so
  their finest feature map is at ¼ resolution, where a 3–4 px filament is under a pixel wide.
  ResNet and EfficientNet keep a ½-scale skip connection.
- **Test** (12-04, three seeds each, filament specialist): ConvNeXt-Tiny (the modern CNN) and
  EfficientNetV2-S (a modern CNN that keeps the ½ skip), with the baseline's recipe and loss.
- **Caveat:** the recipe was tuned on ResNet-34, which favours the incumbent. It is AdamW
  5e-4, weight decay 1e-4, clip 1.0, with no stochastic depth. ConvNeXt is usually trained
  with weight decay 0.05 and drop-path.
- **Result** (§11.8): EfficientNetV2-S 0.606 ± 0.015, the same as ResNet-34 (0.607 ± 0.010);
  ConvNeXt-Tiny 0.552 ± 0.004. ResNet-34 stays: it is as good, and the fastest.

### 8.2 Input representation and why

`src/solarsight/data/dataset.py`; `configs/data.yaml`.

| Channels | Content | Rationale |
|---|---|---|
| 0–6 | 7 EUV channels in fixed order 94, 131, 171, 193, 211, 304, 335, normalised as §7.4 | Multi-temperature view: CHs are dark across coronal channels; filaments are darkest in 304; ARs are bright in 171. Lets the model use cues the annotators didn't see |
| 7 | μ = cos(angle from disk centre), 0 off-disk | Limb darkening and foreshortening change appearance with position; gives the network an explicit geometry cue |
| 8–14 | 7 availability planes (1 = channel present) | Frames fail QC or are missing; the model is told which channels are absent rather than seeing fill values as data |

- Inputs are kept out to **1.1 R☉**, so the model can see off-limb context, as in CHRONNOS.
  Loss and metrics are on the disk only (≤1.0 R☉).
- **Channel dropout 0.3** per channel during training, keeping at least one. Combined with
  the availability planes, the model runs on any channel subset. This allows test-time
  channel ablation without retraining.
- **Single- and two-channel runs** (`scssnet_ch_193`, `pair_ch_193_211`, ...) use the same
  15-channel architecture with the other channels marked unavailable (`use_wavelengths`).

### 8.3 Outputs and multi-label-set designs

- **CH/AR models:** 2 outputs (`coronal_hole`, `active_region`), or 1 for single-feature runs.
  - A sample with only a CH label contributes no AR loss (per-feature loss mask). That lets
    one model learn from samples labelled for different features.
- **Filament models:** 1 output, soft target.
- **Combined SCSS + NSSC** (`DataConfig.extra_caches`, `CombinedDataset`):
  - **"heads":** two CH outputs, `coronal_hole` (SCSS convention) and `coronal_hole_nssc`
    (NSSC convention). Each sample trains only its own source's output; encoder and decoder
    are shared.
  - **"shared":** one CH output trained by both sources. 228 days carry CH labels from both
    caches, so a shared output gets two different targets for the same Sun.
  - Before mixing, every cache is checked to normalise inputs identically.
- **General model** (12-03, `configs/data_general.yaml`): four outputs, `coronal_hole`
  (SCSS-Net), `coronal_hole_nssc` (NSSC), `active_region` (SCSS-Net), `filament` (MAGFiLO,
  soft target, 70° region), from `scss_net_v2` + `nssc_v2` + `magfilo_v2`: 3,242 training
  samples (519 / 2,216 / 507), 884 validation, 809 test. Each cache trains only the outputs
  it labels; 99.99% of the parameters are shared (the head adds 145 per output).

---

## 9. Training

### 9.1 Loss

`src/solarsight/training/losses.py`: **masked BCE + Dice**.

- BCE is averaged over pixels where the loss mask is 1.
- The Dice term is averaged over (sample, feature) pairs that have any masked pixel.
- The loss mask covers: on-disk pixels; features labelled in the sample; not CH∩AR; within
  70° of the central meridian for filaments.
- The Dice term is the **Dice semimetric loss DML1** (Wang et al. 2023), with smoothing 1.
  - For 0/1 targets it equals soft Dice exactly (their Theorem 2.2, checked in a test).
  - Unlike soft Dice, it is minimised at p = t for soft targets (annotator fractions).
  - It replaced soft Dice on 11-22. CH/AR runs before that are unaffected because their
    targets are 0/1.
- Every run up to 12-03 used this loss. Since 12-04 `segmentation_loss` also offers, as
  options whose defaults reproduce it exactly:
  - **Output weighting** (`loss_weighting: outputs`). Each output's BCE and Dice are averaged
    on their own, then across the outputs labelled in the batch. By default an output weighs
    as much as its share of the labels.
  - **Tolerant Dice** (`region_loss: {filament: tolerant_dice}`). This is a soft version of
    the tolerant F1 that filament models are scored on.
    - Precision is the share of predicted mass within 1 px of the label; recall is the share
      of label mass within 1 px of the prediction. The neighbourhood is the same (2k+1)² square
      as the metric's.
    - A filament drawn one pixel to the side costs about 0, where Dice charges about 1.
  - **clDice** (`cldice`; Shit et al. 2021). The loss is (Dice + clDice)/2.
    - clDice is an F1 between each mask's soft skeleton and the other mask. It rewards
      centrelines and continuity, not exact width.
    - It uses 5 soft-erosion iterations. Filament half-widths at 512 px have a median of 2 px,
      a 99th percentile of 4.1 and a maximum of 6.
  - Tests check these properties (`tests/test_training_losses.py`).
  - Results (§11.8): tolerant Dice +0.037 tolerant F1, but filaments 15% thinner (IoU −0.025);
    clDice −0.019; equal output weights +0.016 for the general model's filaments.

### 9.2 Optimisation, schedule and model selection

`src/solarsight/training/trainer.py`; `configs/train*.yaml`.

| Setting | CH/AR and NSSC | Filament |
|---|---|---|
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 | AdamW, **lr 5e-4, gradient clip 1.0** (lr 1e-3 diverged at 1024 px from epoch 35) |
| Batch | 16 (one run at 8) | 16 |
| Warm-up | linear, 3 epochs (96 steps at 519 samples / 32 steps per epoch) | same |
| Schedule | ReduceLROnPlateau: halve after 12 epochs without improvement of the **5-epoch rolling mean** of the validation score; min lr 1e-6 | same |
| Early stopping | stop when the best smoothed score of the last 30 epochs is not ≥0.002 above the best before them; ceiling 400 epochs | same |
| Selection score (validation, t = 0.5) | mean IoU over features; with two caches, the mean over (cache, feature) pairs, so the 324-day SCSS set counts as much as the 2,216-day NSSC set | per-image **tolerant F1** (1 px at 512 / 2 px at 1024 ≈ 4.8″ ≈ 3.5 Mm) |
| Checkpoint | `best.pt` = epoch with the highest **raw** (unsmoothed) score | same |
| Threshold | after training, swept 0.1–0.9 on validation and argmax chosen per feature (filament grid adds 0.05) | same |
| Precision | bf16 autocast; `torch.compile`; channels-last memory layout | same |

**General model** (12-03, `configs/train_general.yaml`): the filament recipe for every output
(lr 5e-4, clip 1.0, from scratch, thresholds from 0.05). Selection score: the mean over the
four (cache, output) pairs, each output by its own metric (IoU for CH/AR, tolerant F1 at 1 px
for filaments). This is `selection_metric` given as a mapping `{output: metric}`; history
column `val_mean_score`. Thresholds are chosen per output on its own metric. CH/AR have never
been trained with this recipe, so a CH/AR difference from the earlier models mixes the recipe
with the sharing.

Typical run lengths (all runs in §9.6):
- CH/AR at 512 px, trained from ImageNet weights or from scratch: best epoch 29–99, stopped
  at 59–126 epochs. That takes 17–26 min alone and 19–35 min alongside other runs.
- Fine-tunes from an NSSC model: 18–24 min, five running at once.
- CH/AR at 1024 px: 1.2 h alone.
- Filament at 512 px: 0.4–1.0 h. At 1024 px: 1.7 h alone, 2.2–2.3 h with three running.
- NSSC only: 1.0 h with two running, 1.3–1.9 h with four.
- Combined runs: 1.3–1.9 h with four running on 11-30, 1.6–3.1 h on 12-02.
- General CH/AR/filament runs: 2.4–2.9 h with two running, 1.9 h mostly alone; 111–152
  epochs.

### 9.3 Augmentation

Training only; `configs/data.yaml` `augmentation`.

- Horizontal and vertical flips, each with p = 0.5.
- Rotation ±10° about disk centre. No 90° rotations, which keeps the latitude structure
  (polar holes, the active-region belts).
- Radius-scale jitter ±2%.
- Per-channel additive offset ±0.1 z-units, for residual calibration error between frames.
- Channel dropout 0.3 (§8.2).
- Polygons are warped by the same affine in disk coordinates **before** rasterisation, so
  labels and images stay exactly registered.

### 9.4 Engineering and compute

- **Hardware:** one workstation (`scclin034`): NVIDIA RTX A6000 48 GB, 32 CPU cores, 125 GB
  RAM, no swap.
- **Measured per run:**
  - 512 px: ~5 GB GPU, ~10 GB RAM, ~11.5 s per epoch, GPU ~40% busy alone.
  - 1024 px: 18.3 GB GPU, ~31 GB RAM, ~34 s per epoch.
  - Two concurrent jobs raise GPU use to ~73%.
  - Three concurrent 1024 runs with default prefetch exhausted RAM: the kernel evicted the
    memory-mapped cache. Concurrent runs now use `--prefetch 1` and fewer workers.
- **Throughput work:** persistent validation workers; a cached near-limb mask; `cv2.LUT`
  normalisation; channels-last (−12% step time at 1024, −30% at 512); validation at t = 0.5
  only during training.
- **Resumable checkpoints** (11-22):
  - `last.pt` holds weights, optimiser, scheduler, stopping-rule state, step counter and all
    RNG states.
  - Writes are atomic.
  - Tested: an interrupted-and-resumed CPU run reproduces an uninterrupted one exactly.
- **Software:** Python 3.12, PyTorch 2.15 (CUDA 13.2 build), segmentation-models-pytorch
  0.6.0, sunpy 8.0.1, aiapy, OpenCV.
- **Total:** 46 run directories.
  - 32 were made by 12-01: 25.6 h of epoch time.
  - 14 were made in the 12-02 seed study: 23.2 h of epoch time in 6.1 h of wall-clock, 4 at
    a time.
  - Over all 46: 48.8 h of epochs plus 1.1 h of final evaluation, on 20.6 h of workstation
    time with at least one run going.
- **Data loading, not the GPU, limits concurrent runs.** A combined-model epoch takes about
  51 s alone and 85–121 s with 4 running. Full per-run times are in §9.6.
- **Where the time goes** (measured 2026-12-03, idle machine,
  `scripts/profile_data_loading.py`, combined-model data at 512 px):
  - **Storage is not the limit.**
    - The caches are on the workstation's local NVMe (`/home`, xfs). Training never reads
      Ceph.
    - The combined model's training and validation samples (25.5 GB) were 100% in the page
      cache.
    - A cached sample reads in 1.9 ms; an uncached one in 7.2 ms (about 1 GB/s).
    - `nssc_v2/images.npy` and `daily_v2/images.npy` are the same file (hard links), so they
      share the cache.
  - **The CPU is.** Preparing one sample takes 46 ms on one thread:

    | Step | ms |
    |---|---|
    | Byte → z lookup table | 9 |
    | 1024 → 512 resize | 16 |
    | Augmentation warp | 7.5 |
    | Everything else (μ, availability planes, rasterising labels, masks) | 12 |

    Sending the sample (20 MB) to the training process takes another 8 ms. Of those 20 MB,
    15.7 MB is the 15-plane input, and 8 of its planes are constant (μ and the availability
    planes).
  - **The two ceilings are equal.**
    - The GPU trains about 170–180 samples/s (batch 16 or 32).
    - The loaders of the whole machine produce 73 samples/s with 6 workers, 125 with 12,
      171–174 with 24, and 148 with 30 (oversubscribed).
    - So the 16 physical cores (32 threads) of the two Xeon Gold 6234s can just keep the GPU
      busy, and only if nearly all of them load data.
    - Four concurrent runs with 6 workers each reached about 100–130 training samples/s in
      total.
  - **Staging data to `/dev/shm` would not help.** It would only save the cold-read cost, and
    nothing is cold. It would also pin 25 GB of RAM that the kernel can't reclaim (no swap).
  - `ceph-fuse`, a root daemon, held 36 GB of the 125 GB RAM after 23 days up, with nothing
    reading Ceph. That memory is unavailable to runs and the page cache.
- **Huge-page stalls** (found 12-03 during the general-model runs):
  - Epochs 2–3 of the first two general runs took 230–390 s instead of 72 s, and validation
    260 s instead of 16 s.
  - CPU time was 65–69% kernel and 1–2% user. The kernel logged ~370 memory-compaction stalls
    per second, 98% of them failing, while free memory was ~0.5 GB per NUMA node (the page
    cache held the rest).
  - The cause: NumPy asks for transparent huge pages (`madvise`) for every array over 4 MB.
    Each data worker held 0.7–0.8 GB of huge pages, and each request could stall while the
    kernel tried to defragment.
  - Measured on one thread at that time: 353 ms per sample (302 ms in the kernel) with the
    request, 62 ms without. When memory was not tight, it made no difference either way
    (62–77 ms).
  - Fix: `solarsight.data.dataset` turns NumPy's huge-page requests off (as
    `NUMPY_MADVISE_HUGEPAGE=0` would), for every process that loads samples and the workers
    forked from it. The episode passed by itself after about 10 minutes, once free memory
    recovered.

### 9.5 Run inventory

All in `runs/<name>/`: `config.yaml`, `history.csv`, TensorBoard events, `best.pt`, `last.pt`,
`metrics.json`. "Init": IN = ImageNet encoder, scr = from scratch.

**CH/AR on SCSS-Net (`scss_net_v2`)**

| Run | Date | Features | Channels | px | Init | Batch | Best / ran | Thr | Test CH IoU | Test AR IoU |
|---|---|---|---|---|---|---|---|---|---|---|
| `unet_7ch_scratch` *(reference)* | 11-16 | CH+AR | 7 | 512 | scr | 16 | 99 / 124 | .4/.4 | .663 | .678 |
| `scssnet_ch_193` | 11-16 | CH | 193 only | 512 | IN | 16 | 79 / 108 | .3 | .646 | — |
| `scssnet_ar_171` | 11-16 | AR | 171 only | 512 | IN | 16 | 61 / 92 | .6 | — | .692 |
| `pair_ch_193_211` | 11-16 | CH | 193, 211 | 512 | IN | 16 | 70 / 89 | .5 | .663 | — |
| `pair_ar_171_193` | 11-16 | AR | 171, 193 | 512 | IN | 16 | 82 / 93 | .4 | — | .692 |
| `all7_ch` | 11-16 | CH | 7 | 512 | IN | 16 | 96 / 124 | .4 | .657 | — |
| `all7_ar` | 11-16 | AR | 7 | 512 | IN | 16 | 72 / 104 | .5 | — | .690 |
| `unet_7ch_1024` | 11-17 | CH+AR | 7 | 1024 | scr | 8 | 111 / 126 | .6/.2 | .648 | .669 |
| `unet_7ch_r50` | 11-17 | CH+AR | 7 | 512 | IN (ResNet-50) | 16 | 80 / 110 | .3/.4 | .651 | .681 |
| `unet_7ch_1024_b16` | 11-18 | CH+AR | 7 | 1024 | scr | 16 | 106 / 137 | .5/.5 | .656 | .689 |
| `all7_ch_s43` | 11-30 | CH | 7 | 512 | IN | 16 | 96 / 126 | .4 | .667 | — |

**Filaments (`magfilo_v1`; all from scratch, batch 16)**

| Run | lr / clip | Loss / region | px | Seed | Best / ran | Thr | Test tolerant F1 | Test IoU |
|---|---|---|---|---|---|---|---|---|
| `filament_unet_scratch` | 1e-3 / — | soft Dice, whole disk | 512 | 42 | 166 / 167 | .1 | .567 (.569 within 70°) | .299 |
| `filament_unet_scratch_v2` | 1e-3 / — | DML, 70° | 512 | 42 | 101 / 105 | .3 | .568 | .300 |
| `filament_unet_scratch_1024_unstable` | 1e-3 / — | DML, 70° | 1024 | 42 | diverged at epoch ~35, stopped at 50 | — | — | — |
| `filament_512_lr5e4_s42/43/44` | 5e-4 / 1.0 | DML, 70° | 512 | 42/43/44 | 174/135/102 | .4/.5/.4 | .618 / .601 / .603 | .338/.326/.323 |
| `filament_unet_scratch_1024`, `filament_1024_lr5e4_s43/44` | 5e-4 / 1.0 | DML, 70° | 1024 | 42/43/44 | 131/142/153 | .5/.5/.3 | .639 / .647 / .640 | .341/.347/.343 |

**NSSC and combined (all ImageNet init, 512 px, 7 channels)**

| Run | Data | Init | Seed | Best / ran | Thr | Test IoU (own labels) |
|---|---|---|---|---|---|---|
| `nssc_ch_s42`, `nssc_ch_s43` | `nssc_v1` | IN | 42/43 | 46/87, 56/78 | .6, .3 | .653, .658 (NSSC) |
| `scss_ch_ft42_lr1e4`, `_ft42_lr3e4` | SCSS | `nssc_ch_s42` | 42 | 29/56, 9/39 | .4, .5 | .666, .660 (SCSS) |
| `scss_ch_ft43_lr1e4`, `_ft43_lr3e4` | SCSS | `nssc_ch_s43` | 43 | 40/61, 14/45 | .3, .4 | .661, .662 (SCSS) |
| `scss_nssc_heads_s42` *(validation pick)* | SCSS + `nssc_v2` | IN | 42 | 51 / 82 | .5/.5 | SCSS .650, NSSC .657 |
| `scss_nssc_heads_s43` | SCSS + `nssc_v2` | IN | 43 | 62 / 75 | .4/.6 | SCSS .661, NSSC .663 |
| `scss_nssc_shared_s42` | SCSS + `nssc_v2` | IN | 42 | 41 / 73 | .7 | SCSS .634, NSSC .639 |
| `scss_nssc_shared_s43` | SCSS + `nssc_v2` | IN | 43 | 22 / 53 | .6 | SCSS .644, NSSC .645 |

**Seed study (12-02; `logs/seed_sweep.sh`; same settings as the runs they replicate, 6 data
workers and prefetch 1; 4 concurrent, 15:29–21:37)**

| Runs | Data | Seeds | Best epochs | Test IoU |
|---|---|---|---|---|
| `all7_ch_s44/s45/s46` | SCSS | 44/45/46 | 74/45/29 | SCSS .656/.630/.643 |
| `nssc_ch_v2_s42`…`s46` | `nssc_v2` | 42–46 | 69/32/65/43/51 | NSSC .663/.656/.660/.660/.659 |
| `scss_nssc_heads_s44/s45/s46` | SCSS + `nssc_v2` | 44–46 | 63/40/51 | SCSS output .655/.653/.653; NSSC output .659/.657/.661 |
| `scss_nssc_shared_s44/s45/s46` | SCSS + `nssc_v2` | 44–46 | 70/49/45 | SCSS .635/.636/.645; NSSC .657/.658/.655 |

Short profiling runs `nssc_ch_profile`/`profile2` (4–6 epochs) were used to size concurrent
jobs.

⚠ Before the scaling fix:
- `nssc_ch_s4x` and the four fine-tunes were trained on `nssc_v1`, which has mis-scaled
  2010 inputs.
- The combined runs were first launched on `nssc_v1`, then stopped, deleted and relaunched on
  `nssc_v2`. Their `config.yaml` confirms `nssc_v2`.

### 9.6 Training times

All 65 run directories, measured 2026-12-03 from files on disk (the five general-model runs
added that evening, from `logs/general_sweep.status`, history and file times; the 14 runs of
12-04 from `logs/loss_sweep.status`, measured 12-06).

**How the times were measured.**
- **Start:** the time in the name of the run's first TensorBoard event file. The trainer
  creates it when training starts; the number in the name is a Unix time.
- **Training:** from the start to the last write of `last.pt`, which is saved after every
  epoch.
- **Final eval:** from then until `metrics.json` is written. This covers the validation
  threshold sweep, test scoring and the test channel ablation.
- **s / epoch:** the median of `seconds` in `history.csv`. One epoch covers a training pass
  and a validation pass at t = 0.5.
- **First epoch** is usually slower: it includes `torch.compile` and a cold page cache. Where
  it is faster, fewer runs were sharing the machine when the run started.
- **Runs at once:** training runs going on the workstation at the same time, this one
  included. It is the median over the run's life, with the maximum in brackets where they
  differ. Other work on the machine (cross-evaluation, daily inference, renders) wasn't
  logged and isn't counted.
- **Clock:** workstation local time (EST). Durations are h:mm.
- Summing the per-epoch seconds gives within 1.2 min of the training wall-clock for every
  run, so checkpoint writes and start-up add almost nothing.

**Per session**

| Session | Runs | Wall-clock | Summed run time | Runs at once |
|---|---|---|---|---|
| 11-16 | 7 SCSS-Net CH/AR runs: the reference, channel subsets, single features | 16:30–20:58 (4.5 h, incl. a 2 h gap) | 2.4 h | 1 |
| 11-17, 11-18 | 3: two at 1024 px, one ResNet-50 | 11-17 10:29–12:07; 11-18 12:19–13:33 | 2.9 h | 1 |
| 11-22 | 9 filament runs | 13:01–18:48 (5.8 h) | 10.3 h | 1–3 |
| 11-29 | 2 NSSC runs on `nssc_v1` + 2 profiling runs | 19:58–21:28 (1.5 h) | 2.1 h | 1–2 |
| 11-30 morning | 4 fine-tunes + `all7_ch_s43` | 06:56–07:32 (0.6 h) | 2.0 h | 5 |
| 11-30 afternoon | 4 combined runs | 15:14–17:09 (1.9 h) | 6.8 h | 4 |
| 12-02 | 14 seed-study runs | 15:29–21:36 (6.1 h) | 23.8 h | 4 |
| 12-03 | 5 general CH/AR/filament runs | 14:07–20:53 (6.8 h) | 12.3 h | 2 |
| 12-04 | 14 loss and encoder runs (§11.8) | 13:31–18:54 (5.4 h) | 20.2 h | 4 |
| **All** | **65** | **32.8 h with at least one run going** | **82.8 h** (80.1 h of epochs, 1.8 h of final evaluation) | |

**Per run** (in start order)

| Run | Start | Runs at once | Epochs | s / epoch | First epoch (s) | Training | Final eval | Total |
|---|---|---|---|---|---|---|---|---|
| `unet_7ch_scratch` | 11-16 16:30 | 1 | 124 | 11.8 | 16 | 0:25 | 0.5 min | 0:26 |
| `scssnet_ch_193` | 11-16 16:55 | 1 | 108 | 11.3 | 14 | 0:21 | 0.3 min | 0:21 |
| `scssnet_ar_171` | 11-16 17:17 | 1 | 92 | 11.3 | 15 | 0:18 | 0.3 min | 0:18 |
| `pair_ch_193_211` | 11-16 19:37 | 1 | 89 | 11.2 | 14 | 0:17 | 0.3 min | 0:17 |
| `pair_ar_171_193` | 11-16 19:55 | 1 | 93 | 11.3 | 15 | 0:18 | 0.3 min | 0:18 |
| `all7_ch` | 11-16 20:13 | 1 | 124 | 11.2 | 15 | 0:24 | 0.4 min | 0:24 |
| `all7_ar` | 11-16 20:38 | 1 | 104 | 11.2 | 15 | 0:20 | 0.4 min | 0:20 |
| `unet_7ch_1024` (batch 8) | 11-17 10:29 | 1 | 126 | 33.0 | 40 | 1:11 | 1.2 min | 1:12 |
| `unet_7ch_r50` | 11-17 11:42 | 1 | 110 | 13.4 | 18 | 0:25 | 0.4 min | 0:26 |
| `unet_7ch_1024_b16` | 11-18 12:19 | 1 | 137 | 31.2 | 48 | 1:13 | 1.4 min | 1:14 |
| `filament_unet_scratch` | 11-22 13:01 | 1 | 167 | 11.4 | 47 | 0:34 | 0.6 min | 0:34 |
| `filament_unet_scratch_v2` | 11-22 13:37 | 1 | 105 | 12.6 | 22 | 0:23 | 0.6 min | 0:24 |
| `filament_unet_scratch_1024_unstable` (stopped) | 11-22 14:12 | 1 | 50 | 33.1 | 145 | 0:30 | — | 0:30 |
| `filament_unet_scratch_1024` | 11-22 14:43 | 1 (2) | 161 | 35.1 | 50 | 1:42 | 2.1 min | 1:44 |
| `filament_512_lr5e4_s42` | 11-22 15:50 | 2 (3) | 215 | 15.4 | 23 | 0:59 | 0.8 min | 1:00 |
| `filament_1024_lr5e4_s43` | 11-22 16:28 | 3 | 176 | 48.7 | 66 | 2:18 | 1.7 min | 2:20 |
| `filament_1024_lr5e4_s44` | 11-22 16:28 | 3 | 157 | 49.2 | 68 | 2:09 | 2.0 min | 2:11 |
| `filament_512_lr5e4_s43` | 11-22 16:50 | 3 | 194 | 17.6 | 25 | 0:57 | 0.8 min | 0:58 |
| `filament_512_lr5e4_s44` | 11-22 17:48 | 3 | 133 | 16.9 | 28 | 0:39 | 0.8 min | 0:39 |
| `nssc_ch_profile` (profiling) | 11-29 19:58 | 1 | 4 | 41.5 | 91 | 0:04 | — | 0:04 |
| `nssc_ch_profile2` (profiling) | 11-29 20:06 | 1 | 6 | 36.8 | 43 | 0:04 | — | 0:04 |
| `nssc_ch_s42` | 11-29 20:27 | 2 | 87 | 39.0 | 52 | 0:56 | 4.9 min | 1:01 |
| `nssc_ch_s43` | 11-29 20:27 | 2 | 78 | 38.2 | 50 | 0:50 | 10.3 min | 1:01 |
| `scss_ch_ft42_lr1e4` | 11-30 06:56 | 5 | 56 | 24.6 | 16 | 0:22 | 0.5 min | 0:22 |
| `scss_ch_ft43_lr1e4` | 11-30 06:57 | 5 | 61 | 24.0 | 22 | 0:23 | 0.4 min | 0:24 |
| `scss_ch_ft42_lr3e4` | 11-30 06:57 | 5 | 39 | 25.4 | 25 | 0:17 | 1.2 min | 0:18 |
| `scss_ch_ft43_lr3e4` | 11-30 06:57 | 5 | 45 | 25.8 | 33 | 0:20 | 0.6 min | 0:20 |
| `all7_ch_s43` | 11-30 06:57 | 4 (5) | 126 | 10.6 | 37 | 0:34 | 0.4 min | 0:35 |
| `scss_nssc_shared_s43` | 11-30 15:14 | 4 | 53 | 85.0 | 105 | 1:18 | 2.4 min | 1:20 |
| `scss_nssc_shared_s42` | 11-30 15:14 | 4 | 73 | 84.9 | 104 | 1:43 | 1.8 min | 1:45 |
| `scss_nssc_heads_s43` | 11-30 15:14 | 4 | 75 | 87.1 | 107 | 1:45 | 1.5 min | 1:46 |
| `scss_nssc_heads_s42` | 11-30 15:14 | 4 | 82 | 88.8 | 111 | 1:54 | 1.2 min | 1:55 |
| `scss_nssc_heads_s44` | 12-02 15:29 | 4 | 93 | 120.1 | 136 | 3:06 | 2.3 min | 3:09 |
| `scss_nssc_heads_s45` | 12-02 15:29 | 4 | 84 | 120.5 | 139 | 2:49 | 2.9 min | 2:52 |
| `scss_nssc_shared_s44` | 12-02 15:29 | 4 | 98 | 111.0 | 135 | 3:04 | 2.5 min | 3:06 |
| `scss_nssc_heads_s46` | 12-02 15:29 | 4 | 80 | 112.2 | 136 | 2:32 | 2.8 min | 2:35 |
| `scss_nssc_shared_s45` | 12-02 18:05 | 4 | 59 | 91.3 | 116 | 1:33 | 2.2 min | 1:35 |
| `scss_nssc_shared_s46` | 12-02 18:22 | 4 | 65 | 100.6 | 116 | 1:49 | 2.2 min | 1:51 |
| `nssc_ch_v2_s42` | 12-02 18:36 | 4 | 84 | 81.6 | 80 | 1:51 | 1.8 min | 1:53 |
| `nssc_ch_v2_s43` | 12-02 18:38 | 4 | 69 | 74.8 | 92 | 1:27 | 1.8 min | 1:29 |
| `nssc_ch_v2_s44` | 12-02 19:40 | 4 | 67 | 66.5 | 85 | 1:17 | 1.7 min | 1:19 |
| `nssc_ch_v2_s45` | 12-02 20:07 | 4 | 77 | 65.2 | 74 | 1:20 | 1.0 min | 1:21 |
| `nssc_ch_v2_s46` | 12-02 20:13 | 4 | 83 | 64.3 | 75 | 1:22 | 0.9 min | 1:23 |
| `all7_ch_s44` | 12-02 20:29 | 4 | 104 | 18.0 | 26 | 0:32 | 0.6 min | 0:32 |
| `all7_ch_s45` | 12-02 20:59 | 4 | 71 | 17.7 | 26 | 0:21 | 0.6 min | 0:22 |
| `all7_ch_s46` | 12-02 21:01 | 4 | 59 | 17.7 | 26 | 0:18 | 0.6 min | 0:19 |
| `general_s42` | 12-03 14:07 | 2 | 111 | 70 | 101 | 2:20 | 4.7 min | 2:24 |
| `general_s43` | 12-03 14:07 | 2 | 121 | 69 | 97 | 2:30 | 5.2 min | 2:35 |
| `general_s44` | 12-03 16:32 | 2 | 127 | 67 | 80 | 2:23 | 4.2 min | 2:27 |
| `general_s45` | 12-03 16:43 | 2 | 152 | 67 | 82 | 2:52 | 4.2 min | 2:56 |
| `general_s46` | 12-03 18:59 | 1 (2) | 126 | 47 | 81 | 1:51 | 2.6 min | 1:54 |
| `general_eq_s42` | 12-04 13:31 | 4 | 127 | 108 | 122 | 3:50 | 5.5 min | 3:56 |
| `general_eq_s43` | 12-04 13:31 | 4 | 109 | 106 | 122 | 3:13 | 5.5 min | 3:18 |
| `filament_512_tdice_s42` | 12-04 13:31 | 4 | 218 | 22 | 20 | 1:20 | 1.1 min | 1:21 |
| `filament_512_tdice_s43` | 12-04 14:28 | 4 | 198 | 22 | 34 | 1:14 | 1.1 min | 1:15 |
| `filament_512_tdice_s44` | 12-04 15:44 | 4 | 217 | 21 | 33 | 1:17 | 1.0 min | 1:18 |
| `filament_512_cldice_s42` | 12-04 13:31 | 4 | 137 | 24 | 21 | 0:56 | 1.2 min | 0:57 |
| `filament_512_cldice_s43` | 12-04 14:52 | 4 | 233 | 22 | 34 | 1:26 | 1.0 min | 1:27 |
| `filament_512_cldice_s44` | 12-04 16:19 | 4 | 184 | 21 | 33 | 1:07 | 0.8 min | 1:08 |
| `filament_512_convnext_s42` | 12-04 16:50 | 4 | 151 | 20 | 37 | 0:53 | 0.8 min | 0:54 |
| `filament_512_convnext_s43` | 12-04 17:27 | 4 | 164 | 20 | 27 | 0:56 | 0.9 min | 0:57 |
| `filament_512_convnext_s44` | 12-04 17:44 | 4 → 2 | 147 | 19 | 31 | 0:47 | 0.6 min | 0:48 |
| `filament_512_effv2s_s42` | 12-04 17:02 | 4 | 193 | 21 | 40 | 1:10 | 0.9 min | 1:11 |
| `filament_512_effv2s_s43` | 12-04 17:27 | 4 | 170 | 21 | 38 | 1:00 | 0.7 min | 1:01 |
| `filament_512_effv2s_s44` | 12-04 18:14 | 4 → 1 | 156 | 13 | 38 | 0:40 | 0.6 min | 0:40 |

**Seconds per epoch: alone and alongside other runs**

| Model and data | Training samples per epoch | Alone | Alongside other runs |
|---|---|---|---|
| SCSS-Net CH/AR, 512 px | 519 | 11.2–11.8 s (ResNet-50: 13.4 s) | 17.7–18.0 s with 4 (12-02); fine-tunes 24–26 s with 5 (11-30) |
| SCSS-Net CH/AR, 1024 px | 519 | 31–33 s | — |
| Filament, 512 px | 507 | 11.4–12.6 s | 15.4–17.6 s with 2–3 |
| Filament, 1024 px | 507 | 33–35 s | 49 s with 3 |
| NSSC CH, 512 px | 2,216 | ~41 s¹ | 38–39 s with 2 (8 workers, prefetch 2); 64–82 s with 4 |
| Combined SCSS + NSSC, 512 px | 2,735 (519 + 2,216) | ~51 s² | 85–89 s with 4 (11-30); 100–121 s with 4 (12-02) |
| General (SCSS + NSSC + MAGFiLO), 512 px | 3,242 (519 + 2,216 + 507) | 45–48 s³ | 65–72 s with 2 (11 workers each) |

¹ The last epochs of `nssc_ch_v2_s46`, after the rest of the sweep had finished (6 workers,
prefetch 1). ² The last 8 epochs of `scss_nssc_heads_s42` on 11-30, after the other three
had stopped. ³ `general_s46` after 19:38, alone (11 workers, prefetch 1).

**What the times show.**
- **Epoch time roughly follows the number of samples.** Alone, a combined-model epoch takes
  4.6 times as long as an SCSS-only one (51 s against 11.2 s), with 5.3 times as many
  samples. The combined runs also stop after a similar number of epochs (53–98, against
  59–126). So each combined run took 1.3–3.1 h, against 17–35 min for an SCSS-only run.
- **Running several at once buys throughput, not speed.** Each epoch takes longer with others
  running, but the seed study did 23.2 h of epochs in 6.1 h of wall-clock: 3.8 times faster
  than running them one after another.
- **Data loading sets the pace when runs share the machine.**
  - In the 12-02 combined runs, waiting for data took 47–62% of the training-pass time.
  - On 11-30, with the same loader settings (6 workers, prefetch 1, 4 runs), it took 22–26%.
  - As a result, the first four 12-02 combined runs took 111–121 s per epoch, against 85–89 s
    on 11-30.
  - The cause wasn't established.
    - Loading is CPU-bound (§9.4), so anything else using the CPU that day would have slowed
      it. That wasn't logged.
    - Page-cache eviction is less likely: the working set fits in RAM, and a cold read adds
      only about 5 ms to a sample's roughly 54 ms of CPU.
    - Huge-page compaction stalls (§9.4, found 12-03) fit the symptom, a CPU-bound loader slowed
      while memory was tight. They are a possible cause, but were not measured on 12-02.
- **Two general runs at once beat one alone:** 3,242 training samples per 67–72 s each, about
  116 samples/s together, against about 90 samples/s for one run alone (46 s per epoch). The
  GPU, not loading, set the pace (data wait 2–6 s per epoch), with the desktop using part of
  it. Epochs 2–3 of `s42`/`s43` took 230–390 s in the huge-page stall (§9.4).
- **Final evaluation adds 0.3–3 min per run** (2.6–5.2 min for the general runs: four
  outputs and the threshold sweep on 884 + 809 samples). The exceptions are the two 11-29 NSSC runs, at 5
  and 10 min, which overlapped each other.
- ⚠ **Not counted:**
  - the first launch of the four combined runs on `nssc_v1`, stopped at about epoch 22 and
    deleted (roughly 30 min each at about 85 s per epoch);
  - any other run that was deleted;
  - time spent on cross-evaluation, diagnostics and daily inference, which isn't training.

---

## 10. Evaluation methodology

### 10.1 Which pixels are scored

The loss mask and the metric mask are the same:
- on the disk (≤1.0 R☉);
- only features labelled in that sample;
- pixels labelled as two features at once removed;
- filaments within 70° of the central meridian only.

Two regions are reported:
- `disk`;
- `central`: μ > 0.4, about r < 0.92 R☉, which removes the limb where projection is worst.

### 10.2 Metrics

`src/solarsight/training/metrics.py`, `analysis/evaluate.py`:

| Metric | Definition | Note |
|---|---|---|
| **IoU** (headline) | TP/(TP+FP+FN) per image, **mean over images** | Small features weigh as much as large ones; the stricter aggregation |
| IoU pooled | pixels summed over images first | Dominated by large features |
| Dice | 2TP/(2TP+FP+FN), mean per image | = 2·IoU/(1+IoU) per image |
| Precision, recall | pooled over pixels | |
| Area ratio | median over images of (TP+FP)/(TP+FN) | 1 = no systematic over- or under-painting |
| **Tolerant (relaxed) precision / recall / F1** | a pixel counts if the other mask lies within τ (square neighbourhood, Mnih & Hinton 2010) | Filaments: τ = 1 px at 512, 2 px at 1024 (4.8″) |

How to read IoU (`TrainingStatus.md` §2):
- It is harsh: a correct outline 20% too large in radius scores about 0.69.
- For a circle of radius R, a uniform outline error δ gives IoU ≈ 1 − 2δ/R. A 50″-radius
  CH with a 5″ error loses 0.17.

### 10.3 Threshold and checkpoint selection

- The checkpoint is chosen on validation (raw score at t = 0.5). The threshold is then chosen
  on the same validation split.
- Test is touched once, at the end.
- ⚠ `best.pt` is the maximum of a noisy series:
  - the plateau standard deviation of validation IoU is 0.002–0.027 per run, typically
    0.005–0.01;
  - so the reported validation score is optimistic by 0.003–0.012 (`selection_optimism`).
  - **Report test, not validation.**
- The validation threshold sweeps are flat (within ~0.003 from 0.3 to 0.6) for every CH/AR
  run, so the threshold choice hardly matters.

### 10.4 Uncertainty

- **Week-cluster bootstrap** (`analysis/diagnostics.py`, 1,000 resamples):
  - resamples whole ISO weeks, because consecutive days are not independent;
  - gives about ±0.05 on CH test IoU and ±0.02 on AR.
  - Intervals that treat images as independent are narrower and wrong (e.g. CH [.625, .697]
    vs [.607, .709]).
- **Paired bootstrap:** runs are compared on the same images; resampling the paired
  differences removes most image-to-image variance.
- **Month-cluster paired bootstrap** in cross-evaluation (2,000 resamples).
- ⚠ **These intervals cover test-sample uncertainty only, not training-seed variance.** Pure
  seed pairs give intervals that exclude zero at |Δ| ≲ 0.011:
  - `all7_ch − all7_ch_s43` on NSSC labels: −0.008 [−0.013, −0.003];
  - heads s42 vs s43 CH output: ±0.010–0.011, both excluding zero.
  - **A paired interval that excludes zero at |Δ| ≲ 0.01 is not evidence of a real method
    difference.**
- Seed noise measured directly (SD of test IoU over seeds):
  - filaments: ±0.010 at 512, ±0.003 at 1024 (3 seeds each);
  - CH, five seeds per arm (§11.6):
    - SCSS specialist: 0.014 on its own labels, 0.032 on NSSC labels;
    - NSSC specialist: 0.003;
    - two-output combined model: 0.003–0.004;
    - shared: 0.005–0.008.
- `scripts/compare_seeds.py` gives intervals that include seed variance:
  - a Welch t over per-seed means, with test images fixed;
  - a two-level bootstrap over months and seeds.

### 10.5 Diagnostics beyond IoU

`analysis/diagnostics.py`, `scripts/diagnose_runs.py`. Tolerances τ are in 512-grid pixels
(4.8″ each).

- **Band IoU@τ:** IoU with pixels within τ of the label edge removed. Asks how much of the
  error is boundary placement.
- **Surface Dice@τ** (Nikolov et al.): fraction of both outlines within τ of the other.
- **Boundary IoU@τ** (Cheng et al. 2021): IoU of the τ-wide inner rims only.
- **HD95:** 95th-percentile outline distance.
- **Object matching:** 8-connected components matched on any overlap; object recall and
  precision above SPoCA's minimum sizes (CH 3,000 arcsec², AR 1,500 arcsec²).
- **Error decomposition:** every FP/FN pixel split into whole unmatched objects / within τ of
  a label edge / other.
- **Per-object table** (`objects.csv`): area, μ, probability, normalised intensity per
  channel. It has an empty `verdict` column for manual review, never filled in. Galleries of
  the 40 largest unmatched objects per run.

### 10.6 Cross-evaluation between label sets

`scripts/cross_evaluate.py` → `outputs/cross_eval/cross_eval_v{1,2,3_combined}.json`.

- Every run, and every CH output of a multi-output run, is scored on **both** the SCSS-Net
  and NSSC test sets. Two thresholds are reported: its own, and one re-chosen on the target
  set's validation split.
- **Shared frames:** 62 test days have both an SCSS CH label and an NSSC mask within 1 h.
  - On these, label-vs-label agreement is computed (NSSC scored against SCSS on pixels both
    masks cover).
  - Models are scored against both label sets on identical frames.
- **Leakage audit per run:** counts test samples on, or within 2 days of, any training day of
  every cache the run (or its fine-tuning parent) trained on.
- **Controls:** the NSSC labels scored against SCSS after an N–S flip give IoU 0.05; a mask
  from 10 days earlier gives 0.04. They come from the ad-hoc 11-29 check and the
  `nssc_cache.py` docstring; they are not stored in the JSONs.

### 10.7 Channel ablation

At test time, channels outside a subset are set to the fill value and marked unavailable,
exactly as dropout does in training. Subsets: all; 193 only; 171 only; 211 only;
171+193+211; without 94 and 335.

⚠ Single-channel inputs occur in only ~0.4% of training samples (dropout 0.3, at least one
kept), so "X only" is near out-of-distribution. "Drop one" is in-distribution.

---

## 11. Results

### 11.1 Coronal holes and active regions against SCSS-Net labels

The ten runs of 11-16 to 11-18, test split, with 95% week-cluster intervals
(`outputs/diagnostics/test/<run>/diagnostics.json`; `TrainingStatus.md` §3.1):

| Run | CH IoU [CI] | AR IoU [CI] | CH band IoU ±9.6″ | AR band IoU ±9.6″ |
|---|---|---|---|---|
| `unet_7ch_scratch` (ResNet-34, scratch, 7 ch) | 0.663 [0.61, 0.71] | 0.678 [0.66, 0.70] | 0.733 | 0.756 |
| `unet_7ch_r50` (ResNet-50, ImageNet) | 0.651 [0.59, 0.70] | 0.681 [0.66, 0.70] | 0.723 | 0.756 |
| `unet_7ch_1024_b16` (1024 px) | 0.656 [0.59, 0.71] | 0.689 [0.67, 0.70] | 0.728 | 0.767 |
| `unet_7ch_1024` (1024 px, batch 8) | 0.648 [0.58, 0.70] | 0.669 [0.65, 0.69] | 0.716 | 0.744 |
| `all7_ch` / `all7_ar` (single feature) | 0.657 [0.60, 0.70] | 0.690 [0.67, 0.71] | 0.722 | 0.770 |
| `pair_ch_193_211` / `pair_ar_171_193` | 0.663 [0.60, 0.71] | 0.692 [0.68, 0.71] | 0.739 | 0.769 |
| `scssnet_ch_193` / `scssnet_ar_171` (1 ch) | 0.646 [0.59, 0.70] | 0.692 [0.67, 0.71] | 0.713 | 0.768 |

Reference run, other metrics (CH / AR):
- Dice 0.78 / 0.80;
- precision 0.79 / 0.80; recall 0.82 / 0.81;
- area ratio 1.04 / 0.98;
- central-region IoU 0.673 / 0.667.

Validation → test drop: 0.01–0.03.

**Paired comparisons** (same images, week-cluster bootstrap):
- **CH:** all 21 pairwise differences include 0. The largest is `unet_7ch_scratch` vs
  `scssnet_ch_193`: +0.018 [−0.005, +0.041]. Extra channels *may* help CH by 0.01–0.02; this
  test set cannot confirm it.
- **AR:** `unet_7ch_1024` (batch 8) is reliably ~0.02 below the others. A few other pairs
  barely exclude 0 at |Δ| ≈ 0.01, within seed noise (§10.4).
- **The single-channel 171 Å AR model is as good as the 7-channel models.** Expected: the AR
  labels were drawn on 171, so the model reproduces what the annotators saw.
- Not in the notes: surface Dice@2 px and boundary IoU are systematically lower for the
  1024 px runs (by 0.03–0.07). This is probably an artefact of 1-px edges on a finer grid
  rather than worse outlines; untested.

**Conclusion (`TrainingStatus.md` §1):** encoder, initialisation, resolution and channel count
do not move the metric beyond noise. The models have reached the ceiling of what these labels
can measure, not the ceiling of the model.

**Channel ablation**, `unet_7ch_scratch`, test IoU:

| Inputs | CH | AR |
|---|---|---|
| all 7 | .663 | .678 |
| 193 only | .628 | .555 |
| 211 only | .574 | .511 |
| 171 only | .072 | .633 |
| 171 + 193 + 211 | .658 | .667 |
| without 94, 335 | .658 | .676 |

This matches the physics: 193 Å carries CH, 171 Å carries AR, and 94/335 add almost nothing.

**Against the literature** (`TrainingStatus.md` §3.3):

| Comparison | IoU | Source |
|---|---|---|
| SPoCA vs Region Growth (two algorithms) | 0.43 | Mackovjak+ 2021 |
| SPoCA-CH vs manual CATCH | 0.61 | Jarolim+ 2021 |
| CHRONNOS (7 AIA + HMI) vs manual CATCH | 0.63 | Jarolim+ 2021 |
| SCSS-Net held-out 2017 vs SPoCA | 0.57 | Mackovjak+ 2021 |
| SCSS-Net validation on custom labels (rotated copies of the same days in train and validation) | 0.74 | Mackovjak+ 2021 |
| CHRONNOS trained on SWPC vs SPoCA labels, scored on SWPC | 0.57 vs 0.48 | Beck+ 2025 |
| **This project, CH, time-separated test, SCSS custom labels** | **0.65–0.67** | |
| SCSS-Net held-out 2016, AR vs SPoCA | 0.51 | Mackovjak+ 2021 |
| **This project, AR, time-separated test** | **0.67–0.69** | |

Label sources, resolutions and splits all differ, so the comparison is rough. Two reasonable
references for the same CH typically agree at IoU 0.4–0.6. Against any single reference, an
IoU in the mid-0.6s is about what a good model achieves; pushing toward 0.8 would mostly mean
fitting one annotator's habits.

⚠ SCSS-Net's own 0.74 used rotated copies of the same days in train and validation. That is
leakage this project's month-block splits avoid, so the numbers are not comparable.

⚠ SCSS-Net's own model was never run on this test set. Its repository releases code
(`src/model_scss_net.py`), not trained weights, and `scssnet_ch_193` is this project's
ResNet-34 U-Net given 193 Å alone, not SCSS-Net. There is no head-to-head result.

### 11.2 Anatomy of the error (reference run)

**Tolerance curve:** band-ignored IoU rises with tolerance, then saturates.

| Feature | τ = 0 | 4.8″ | 9.6″ | 24″ |
|---|---|---|---|---|
| CH | 0.66 | 0.71 | 0.73 | 0.75 |
| AR | 0.68 | 0.73 | 0.76 | 0.81 |

Ignoring a ±24″ band round every label edge raises CH IoU only to 0.75.
- Surface Dice: ~0.50 of outlines are within 9.6″, ~0.77 within 24″.
- HD95: median ~150″ for CH and ~80″ for AR. On most images the outlines are 15–30 px apart
  somewhere: a difference of extent, not tracing.

**Error budget** (share of all FP + FN pixels, τ = 9.6″):

| | CH | AR |
|---|---|---|
| FP, whole unlabelled objects | **23%** | 8% |
| FP, near a label edge | 15% | 17% |
| FP, other (attached extensions) | 18% | 25% |
| FN, whole missed objects | 7% | 8% |
| FN, near a label edge | 24% | 25% |
| FN, other | 14% | 17% |

**Objects** (CH ≥3,000 arcsec²; medians; z = normalised intensity, 0 = typical disk):

| CH objects | n | Area (arcsec²) | z193 | z211 | z304 | Model P(CH)* |
|---|---|---|---|---|---|---|
| labelled and found | 225 | 37,000 | −1.51 | −1.49 | −0.87 | 0.86 |
| found, not labelled | 55 | 12,700 | −1.38 | −1.22 | −0.93 | 0.83 |
| labelled, not found | 16 | 13,100 | −1.12 | −1.08 | −0.77 | 0.01 |

\* Median of per-object mean probability.

- **Unlabelled detections** are nearly as dark as labelled holes, confident, and isolated
  (median 91 px from any label).
  - **28 of 55 are from one test block, May–June 2015**, where the model finds ~4 CHs per
    image and the labels ~2.8. That suggests inconsistent annotation coverage in that period.
  - Some are near-limb polar extensions. Others are long narrow lanes flanked by filaments in
    304 Å, i.e. filament channels (§12.1).
- **Missed labels** are fainter, often crude 4–6-vertex polygons over low-contrast patches.
  These are probably human additions from the Zooniverse review. The model rejects them with
  near-zero probability.
- **AR is balanced:** 43 unlabelled vs 47 missed, both small and of typical brightness.
- **The model is near-binary.** On a test day, 122,016 disk pixels have P < 0.1 and only
  ~800 lie between 0.1 and 0.9. Its disagreement with the labels is not a matter of threshold:
  across thresholds 0.3–0.7 the median area changes by only 10% (the-cut proof).

**Reading:** the model applies one consistent rule; the annotations do not. That does not show
the model is right. Whether the faint patches are holes the model misses or annotator
over-calls, and whether the unlabelled dark lanes are holes or filament channels, needs
independent evidence (§11.4, §12).

### 11.3 Filaments (MAGFiLO labels, EUV inputs)

*Removed 2026-12-06 with the rest of the filament work (code, configs and run records in git history at 640dbc0); kept here as the record.*

| Stage | Change | Test tolerant F1 |
|---|---|---|
| First model (512) | soft Dice, whole disk, lr 1e-3 | 0.567 |
| Audit fixes | Dice semimetric loss, 70° label region | 0.568 (no accuracy change; fixes what is optimised and scored) |
| **lr 5e-4 + gradient clipping** (512, 3 seeds) | | **0.607 ± 0.010** |
| **1024 px** (3 seeds) | | **0.640 ± 0.002** |

Resolution comparison on a common grid (`scripts/compare_resolutions.py`,
`outputs/resolution_comparison/test.json`):

| Scored on | Trained at 512 | Trained at 1024 |
|---|---|---|
| 512 grid, tolerant F1 | 0.607 ± 0.010 (0.618, 0.601, 0.603) | **0.640 ± 0.002** (0.637, 0.642, 0.640) |
| 1024 grid, tolerant F1 | 0.606 ± 0.011 | **0.642 ± 0.004** |
| 512 grid, IoU | 0.329 | 0.357 |

- **Resolution helps filaments:** +0.033 to +0.036. Every 1024 seed beats every 512 seed
  (Welch t ≈ 5.6, p ≈ 0.03), with gains in both precision and recall.
  - Unlike CH/AR (+~0.01, within noise), and consistent with filament width: median 2.4 px at
    512, 4.8 px at 1024.
- **Object level** (first model): labelled filaments above 3,000 arcsec² are found 86–97% of
  the time with 86–93% precision. Below 1,500 arcsec², recall is 44% and precision 33%, and
  these fragments are 1,258 of 2,034 predicted objects.
  - Small and faint filaments are unlabelled by design, so part of the "precision" loss is
    real filaments.
- **Solar minimum is harder:** 0.62–0.64 in 2012–2016 against 0.40–0.51 in 2017–2019. 2020–21
  rest on 4 test images.
- **Ceiling:**
  - Human annotators agree at tolerant F1 0.81 (IoU 0.51; test split 0.82 / 0.53), H-alpha
    annotators on H-alpha.
  - The model sees only EUV, where filaments are broader and not always co-spatial with
    H-alpha. It should be expected to fall short of that ceiling for physical reasons, not
    only modelling ones.
  - No external baseline exists for EUV-input filament segmentation against MAGFiLO.
- **Calibration:** the DML loss moved the mean probabilities on 1/3, 2/3 and 3/3-annotator
  pixels from 0.18/0.34/0.59 to 0.22/0.39/0.61. Models remain near-binary.

⚠ Aggregations differ:
- `metrics.json` tolerant F1 is the mean per image (0.64);
- pooled ("micro") F1 of a single 1024 run is ~0.70;
- the three-seed ensemble's micro F1 is 0.707.

So ensembling adds about +0.01; the rest of the gap between 0.64 and 0.707 is aggregation.

### 11.4 Independent reference: NSSC coronal-hole labels

**Motivation (11-29):**
- An integrity audit of the repository looked for data, label or evaluation faults that would
  inflate or distort results. It found none.
- It asked for a check against human labels from a source independent of SCSS-Net's SPoCA
  lineage.
- The author is not a solar physicist, so a hand-labelled gold set was not an option. NSSC
  was chosen.

**Label agreement, 62 shared test days** (`cross_eval_v3_combined.json`, notebook
`ch_model_comparison.ipynb`):

| Comparison | IoU (mean per image) |
|---|---|
| SCSS-Net labels vs NSSC labels | **0.522** (pooled 0.537; NSSC area 1.12× SCSS) |
| `all7_ch` (SCSS-trained) vs SCSS labels | 0.658 |
| `all7_ch` vs NSSC labels | 0.542 |
| `nssc_ch_s42` vs NSSC labels | 0.614 |
| `nssc_ch_s42` vs SCSS labels | 0.623 |
| model vs model | 0.684 |
| controls: NSSC flipped N–S / 10 days earlier | 0.05 / 0.04 |

**Reading:**
- The SCSS-trained model agrees with the independent NSSC labels **at least as well as SCSS's
  own labels do** (0.542 vs 0.522; not significant).
- A model with corrupted data or misaligned labels would fall well below 0.52.
- The two label sets agree with each other at only 0.52, within the 0.43–0.63 published range
  for independent methods.
- **Each model agrees with the other label set better than the label sets agree with each
  other.**
- Disagreements are over whether a faint region counts as a hole at all; contours nearly
  coincide where all three mark a hole.
- No systematic omission of polar holes by NSSC in 2012–2015: it finds 87% of SCSS's polar
  CH area.
- ⚠ The first ad-hoc 11-29 check gave NSSC vs model 0.536 (vs 0.542 here) and was not saved
  to the repository. Cite the cross-evaluation numbers.

**Full test sets** (`cross_eval_v1` → `v3`; test IoU, own threshold):

| Model | SCSS labels (90) | NSSC labels (485) |
|---|---|---|
| `all7_ch`, `all7_ch_s43` (SCSS) | **0.657, 0.667** | 0.587, 0.595 |
| `nssc_ch_s42`, `nssc_ch_s43` (NSSC, v1) | 0.604, 0.601 | **0.652, 0.658** |
| `scss_ch_ft43_lr3e4` (NSSC → SCSS fine-tune; validation pick) | 0.662 | 0.624 |

- **Each specialist wins on its own labels:**
  - SCSS models +0.053 to +0.066 on SCSS test;
  - NSSC models +0.057 to +0.071 on NSSC test (v3);
  - month-bootstrap intervals exclude 0.
  - They are different conventions. NSSC draws larger holes: area ratio of NSSC-convention
    models on SCSS labels 1.18–1.20.
- **By year:** `all7_ch`'s gap on NSSC labels is similar inside and outside its training years
  2012–2015. So the difference is convention, not era, except in 2010 and 2019.
  - In 2010 the gap was mostly the mis-scaled inputs: `all7_ch` on 2010 NSSC frames went
    0.357 → 0.505 after the fix.
- **Fine-tuning NSSC → SCSS** (4 runs: 2 seeds × lr 1e-4 / 3e-4):
  - equal to scratch SCSS models on SCSS test (all intervals include 0);
  - +0.03–0.04 on NSSC labels (intervals exclude 0; largest gains in 2010 and 2019);
  - the same SCSS hole-size convention;
  - learning rate and initialising seed don't matter.

### 11.5 One model, two conventions (combined training)

*Two seeds per arm. The five-seed study in §11.6 supersedes the comparisons below: it confirms
the conclusion, and changes the size of the cross-convention gain and of the shared output's
cost.*

The author's choice (11-30): one model trained on both label sets at once, not pretraining on
one and fine-tuning on the other.
- Train 2,735 samples (SCSS 519, NSSC 2,216); validation 737; test 632.
- No leakage: nearest training day 7–8 days from every test day.

| Run (output) | SCSS labels (90) | NSSC labels (485) |
|---|---|---|
| `heads_s42`: SCSS output / NSSC output | 0.650 / 0.598 | 0.623 / 0.657 |
| `heads_s43`: SCSS output / NSSC output | 0.661 / 0.597 | 0.613 / 0.663 |
| `shared_s42`, `shared_s43` | 0.634, 0.644 | 0.639, 0.645 |
| `all7_ch`, `all7_ch_s43` (SCSS specialists) | 0.657, 0.667 | 0.587, 0.595 |
| `nssc_ch_s42`, `nssc_ch_s43` (NSSC specialists, v1) | 0.604, 0.601 | 0.652, 0.658 |
| `scss_ch_ft43_lr3e4` (fine-tune) | 0.662 | 0.624 |

Month-bootstrap paired intervals:
- **Each output of the two-head model equals the specialist of its own convention on that
  convention's labels:**
  - SCSS: −0.017 to +0.004, three of four intervals include 0;
  - NSSC: −0.002 to +0.011, three of four include 0.
  - The one exception each way is within seed noise (§10.4).
- **Its SCSS output gains +0.018 to +0.036 on NSSC labels** over the SCSS specialists
  (intervals exclude 0), the same gain the fine-tune gave.
- **The shared output costs 0.01–0.03 on both label sets** against the specialists (most
  intervals exclude 0): blending the conventions loses each.
- Validation picks `heads_s42` (balanced 0.6653 vs 0.6633). Its threshold sweep is flat from
  0.4 to 0.6, and both outputs chose 0.5.

**Conclusion:** one network with an output per labelling convention gives both conventions at
specialist level, plus the fine-tune's cross-convention gain.

On the 2024–2025 daily sweep (730 days), its two outputs agree far more than two separately
trained models do:
- median daily IoU 0.90, against 0.79;
- 0.6% of the disk disputed, against 1.5%;
- 95% of disputed pixels on a rim of an agreed hole, against 67%.

About half the disagreement between separate models came from their being separate networks.
What the conventions themselves dispute is mostly where a hole's edge lies; the NSSC output
draws slightly wider (6.0% vs 5.8% of the disk).

**On the 575 test frames** (`notebooks/two_output_model_demo.ipynb`, 2026-12-03, `heads_s42`):
- **The two outputs agree with each other** at median per-frame IoU 0.85 (NSSC test frames)
  and 0.81 (SCSS test frames). The two label sets agree at 0.54 on the 62 frames they share.
- **The NSSC output marks 1.16 times the area** in total, and the SCSS-convention mask lies
  almost entirely inside it. Of the pixels either output marks, 2% are SCSS-output only and
  15% NSSC-output only.
- **The NSSC-only pixels concentrate at the polar limbs.**
  - 46% of them lie in the polar caps (|y| > 0.8 R☉), which are 10% of the disk.
  - 48% lie beyond 0.9 R☉, which is 19% of the disk.
  - In the example frame (2014-07-31), the NSSC output carries the south polar hole out to the
    limb, and so does the NSSC label.
- Why this differs from the 2024–2025 daily-sweep reading above isn't established. One
  possibility: the test frames span 2010–2023, including years with large polar holes, while
  2024–2025 is near maximum, when there are few polar holes.

### 11.6 Five seeds per arm (2026-12-02)

**Why.** §11.4–11.5 rested on two seeds per arm, and seed noise (~0.01) was the size of the
effects claimed.

**Runs.** 14 new runs (§9.5) give five seeds for each arm:
- SCSS specialist: `all7_ch`, `all7_ch_s43`–`s46`;
- NSSC specialist **retrained on `nssc_v2`**: `nssc_ch_v2_s42`–`s46`. The older `nssc_ch_s4x`
  used `nssc_v1`;
- the two outputs of the two-output model, and the shared model:
  `scss_nssc_{heads,shared}_s42`–`s46`.

**Analysis.**
- Scoring: `outputs/cross_eval/cross_eval_v4_seeds.json` plus `.per_image.csv`.
- Comparison: `scripts/compare_seeds.py` → `.seeds.json`.

**Test IoU, mean ± SD over 5 seeds** (whole disk, own thresholds):

| Arm | SCSS labels (90) | NSSC labels (485) |
|---|---|---|
| SCSS specialist | 0.651 ± 0.014 | 0.560 ± 0.032 |
| NSSC specialist (`nssc_v2`) | 0.605 ± 0.008 | **0.660 ± 0.003** |
| two-output, SCSS output | **0.654 ± 0.004** | 0.618 ± 0.004 |
| two-output, NSSC output | 0.604 ± 0.008 | **0.659 ± 0.003** |
| shared output | 0.639 ± 0.005 | 0.651 ± 0.008 |

**Differences** (95%: seed-only Welch t | months + seeds bootstrap):

| Comparison | Labels | Δ IoU | Seed t | Bootstrap |
|---|---|---|---|---|
| two-output SCSS output − SCSS specialist | SCSS | +0.004 | [−0.014, +0.021] | [−0.016, +0.026] |
| two-output NSSC output − NSSC specialist | NSSC | −0.000 | [−0.004, +0.004] | [−0.005, +0.004] |
| two-output SCSS output − SCSS specialist | NSSC | **+0.058** | [+0.019, +0.097] | [+0.025, +0.111] |
| two-output NSSC output − NSSC specialist | SCSS | −0.001 | [−0.013, +0.011] | [−0.013, +0.010] |
| shared − two-output SCSS output | SCSS | **−0.016** | [−0.023, −0.008] | [−0.026, −0.004] |
| shared − two-output NSSC output | NSSC | −0.009 | [−0.019, +0.001] | [−0.019, −0.000] |
| shared − SCSS specialist | SCSS | −0.012 | [−0.029, +0.006] | [−0.032, +0.011] |
| SCSS specialist − NSSC specialist | SCSS | +0.046 | [+0.028, +0.064] | [+0.020, +0.073] |

**Findings.**
1. **The two-output model's claim holds and tightens.** Each output equals the specialist of
   its convention on that convention's labels. On NSSC labels the two are equal within ±0.004.
2. **Combined training makes the model far more consistent across seeds.**
   - The SCSS specialist's SD is 3× the two-output model's on SCSS labels and 8× on NSSC
     labels.
   - The two SCSS seeds used until 12-01 (0.657, 0.667) were the best two of five on both
     label sets, so the two-seed comparisons understated the combined model.
3. **The cross-convention gain is +0.058, not +0.02–0.04.** It splits by era (NSSC labels):

   | | 2012–15 | Other years | 2019 |
   |---|---|---|---|
   | SCSS specialist | 0.544 ± 0.007 | 0.568 ± 0.044 | 0.430 ± 0.180 |
   | two-output, SCSS output | 0.577 ± 0.008 | 0.638 ± 0.002 | 0.658 ± 0.005 |
   | NSSC specialist | 0.631 ± 0.005 | 0.673 ± 0.002 | 0.705 ± 0.006 |

   - About +0.03 is a genuine shift toward the NSSC convention: within the SCSS training
     years, on the same frames.
   - The rest is coverage. The combined model has seen images from every year.
   - The gain only runs one way: the NSSC output gains nothing on SCSS labels (−0.001),
     because NSSC already covers the years.
4. **SCSS-only models extrapolate unpredictably to solar minimum.**
   - On 2019 NSSC labels (May–June, 59 days) the five SCSS-specialist seeds score 0.583,
     0.599, 0.488, 0.216 and 0.263. Within 2012–2015 their SD is 0.007.
   - This is the 8-bit-floor domain shift of §7.8, now measured: which seed you happen to
     train decides whether minimum-year coronal holes are found.
   - Models trained across 2010–2024 are stable in 2019.
5. **The shared output's cost is smaller than the two-seed estimate:**
   - against the two-output model, 0.016 on SCSS labels (both intervals exclude 0) and 0.009
     on NSSC labels (borderline);
   - against the noisy SCSS specialist it is not resolved.
   - Its NSSC-label score varies more by seed than the two-output model's (0.639–0.658).
6. **Fixing the 2010 inputs did not change the NSSC specialist overall:** `nssc_v2`
   0.660 ± 0.003 vs `nssc_v1` 0.653 and 0.658.
7. **No sign that code changes since 11-30 shifted results.**
   - New and old two-output seeds agree.
   - New shared seeds score higher than the old ones; new SCSS seeds score lower only
     outside 2012–2015, where the seed variance is large.
   - Not conclusive with two old runs per arm.

**Caveats.**
- Resampling 5 seeds understates seed variance by about (n − 1)/n. The Welch interval has
  about 4–8 degrees of freedom.
- Every seed starts its encoder from the same ImageNet weights. The spread covers decoder
  initialisation, data order, augmentation and GPU nondeterminism, not encoder
  initialisation.
- The SCSS-specialist arm mixes `all7_ch` (11-16 code) with later runs.

**What it means for the report and the products.**
- Report each arm as mean ± SD over five seeds.
- Prefer the two-output model:
  - it matches each specialist;
  - it carries both conventions;
  - it is more consistent across seeds;
  - it is the only SCSS-convention model that is reliable outside 2012–2015.
- The daily-sweep CH predictions from `unet_7ch_scratch` (SCSS-only, one seed) are
  unreliable in minimum years, and three art strands use them (§13, §17):
  - Cycles;
  - Tracks/Wings (including the solar-cycle reproduction of §12.5);
  - Rotation.

### 11.7 One general model: CH, AR and filaments (2026-12-03)

*Removed 2026-12-06 with the rest of the filament work (code, configs and run records in git history at 640dbc0); kept here as the record.*

Setup in §8.3 and §9.2. Five seeds, `general_s42..46`, at 512 px. Test scores, mean ± SD over
seeds, each output on its own label set (`metrics.json` `by_source`):

| Output | General model (5 seeds) | Single-purpose models |
|---|---|---|
| CH, SCSS-Net labels (IoU) | **0.658 ± 0.007** | two-output 0.654 ± 0.004; SCSS specialist 0.651 ± 0.014 (5 seeds each) |
| CH, NSSC labels (IoU) | **0.660 ± 0.002** | two-output 0.659 ± 0.003; NSSC specialist 0.660 ± 0.002 |
| AR (IoU) | **0.677 ± 0.004** | `unet_7ch_scratch` (CH+AR) 0.678; `all7_ar` (AR only) 0.690; one seed each |
| Filament (tolerant F1, 1 px) | **0.550 ± 0.005** | 512 px specialist 0.607 ± 0.010 (3 seeds); 1024 px specialist 0.640 ± 0.002 on the 512 grid (§11.3) |
| Filament (IoU) | 0.287 ± 0.005 | 512 px specialist 0.329 ± 0.008 |

Per seed: CH 0.648–0.668, CH-NSSC 0.658–0.663, AR 0.673–0.682, filament F1 0.546–0.558. Best
epochs 85–123 of 111–152. Thresholds chosen on validation: CH 0.2–0.4, CH-NSSC 0.4–0.5,
AR 0.4–0.7, filament 0.3–0.5.

**Reading.**
- **Coronal holes: no cost.** Both CH outputs equal the two-output model and the specialists
  on their own labels. Adding AR and filament outputs, and switching to the filament recipe,
  changed nothing measurable.
- **Active regions: about the same as the CH+AR model** (0.677 vs 0.678). They are 0.013 below
  the AR-only `all7_ar`, but every AR comparator is a single seed, so no claim either way.
- **Filaments: a clear deficit.** Tolerant F1 is 0.057 below the 512 px specialists (IoU
  −0.042), about five times the specialists' SD. Every general seed scores below every
  specialist.
- **Why filaments lose, on the evidence so far** (no intervention tested yet):
  - **Loss share.** The loss averages over labelled (sample, output) pairs, so each output's
    weight is its share of labelled training samples: NSSC CH 66%, filament 15%, SCSS CH 10%,
    AR 9%. The shared network is trained mostly for NSSC coronal holes.
  - **Slower learning.** The validation filament curve trailed the specialists' by 0.07
    tolerant F1 at epoch 27 and by 0.03 at epoch 54, although each epoch holds the same 507
    filament samples.
  - **Not early stopping.** The seed that trained longest (`s45`, best epoch 123 of 152)
    scored 0.551, the same as the shortest (`s42`, best epoch 85).
- **Use, for now:** the general model can stand in for the two-output model for CH (and
  carries AR). For filaments, the specialists remain better.
- **Next** (§17): weight the outputs equally in the loss, or oversample MAGFiLO, and retest;
  consider 1024 px only after that. Done 12-04: equal weighting recovers about 30% of the gap
  (§11.8).

### 11.8 Loss and encoder variants (2026-12-04)

*The runs here (filament specialists and the general model) and the sweep script were removed
2026-12-06 with the filament work (run records at 640dbc0; the local sweep logs were deleted).
The loss options stay in the code (`segmentation_loss`: output weighting, tolerant Dice,
clDice), as do the encoder benchmark's conclusions.*

One sweep of 14 runs (`logs/loss_sweep.sh`, 12-04 13:30–18:54, four at a time). It asked
three questions:
1. Does weighting the general model's outputs equally close its filament gap?
2. Does a loss shaped like the filament metric help?
3. Is ResNet-34 (2015) still the right encoder?

- **Filament runs:** each repeats the 512 px specialist `filament_512_lr5e4_s42..44` with one
  change. Same cache (`magfilo_v1`, `configs/data_filament_v1.yaml`), lr 5e-4, clip 1.0, from
  scratch, seeds 42–44.
- **Loss definitions:** §9.1. **Encoder benchmark:** §8.1.

**Filament specialist, test, three seeds** (`metrics.json`, threshold chosen on validation):

| Variant | Tolerant F1 (1 px) | Tol. precision | Tol. recall | IoU | Strict recall | Area / label area | Per-seed F1 |
|---|---|---|---|---|---|---|---|
| Baseline: Dice, ResNet-34 | 0.607 ± 0.010 | 0.691 | 0.639 | 0.329 ± 0.008 | 0.533 | 1.01 | .618 / .601 / .603 |
| **Tolerant Dice** | **0.644 ± 0.007** | 0.719 | 0.693 | 0.304 ± 0.002 | 0.471 | **0.85** | .652 / .638 / .643 |
| clDice ((Dice + clDice)/2) | 0.588 ± 0.002 | 0.679 | 0.617 | 0.316 ± 0.002 | 0.526 | 1.04 | .585 / .589 / .589 |
| ConvNeXt-Tiny encoder | 0.552 ± 0.004 | 0.651 | 0.598 | 0.288 ± 0.002 | 0.497 | 1.02 | .549 / .556 / .550 |
| EfficientNetV2-S encoder | 0.606 ± 0.015 | 0.700 | 0.628 | 0.331 ± 0.012 | 0.527 | 1.01 | .596 / .597 / .623 |

For reference, the 1024 px specialist scores 0.640 ± 0.002 on the 512 grid (§11.3), and
annotators agree with each other at 0.81.

**General model, equal output weights** (`general_eq_s42/43`, `--loss-weighting outputs`),
test, each output on its own labels:

| Output | Weighted by label share (5 seeds, §11.7) | Equal weights (2 seeds) | Per seed |
|---|---|---|---|
| Filament (tolerant F1) | 0.550 ± 0.005 | **0.566 ± 0.008** | .572 / .560 |
| Filament (IoU) | 0.287 ± 0.005 | 0.298 | .302 / .294 |
| CH, SCSS labels (IoU) | 0.658 ± 0.007 | 0.668 | .668 / .668 |
| CH, NSSC labels (IoU) | 0.660 ± 0.002 | 0.653 ± 0.003 | .651 / .656 |
| AR (IoU) | 0.677 ± 0.004 | 0.676 ± 0.008 | .681 / .670 |

Best epochs 110/127 and 104/109. The filament area ratio is 1.18, against 1.03–1.13 before.

**Reading.**
- **Tolerant Dice raises tolerant F1 by 0.037, partly by drawing filaments thinner.**
  - Every seed beats every baseline seed; the gap is about four times the baseline SD.
  - At 512 px it is level with the 1024 px specialist (0.644 vs 0.640).
  - Tolerant precision (+0.03) and recall (+0.05) both rise, so the model finds more labelled
    filament length and adds fewer false ones.
  - It also predicts 15% less area than labelled, against 1.01 for the baseline. Strict
    recall falls by 0.06 and IoU by 0.025.
  - **Why:** within a 1 px tolerance, a mask one pixel narrower still "covers" a 3–4 px
    filament, and the loss learns that the metric does not charge for width.
  - **Use:** better for where filaments are and how long they are; worse for filament area.
    The gain is measured with the same tolerance the loss uses, so the IoU is the necessary
    counter-check.
  - **Untested:** a (Dice + tolerant Dice)/2 mix to keep the width.
- **clDice hurts on both measures** (−0.019 tolerant F1, −0.013 IoU).
  - It rewards centrelines and continuity at any width. The metric scores outlines within
    1 px, and MAGFiLO filaments are short, mostly unbranched segments.
  - The topology clDice protects is not what the model gets wrong.
- **Encoder: ResNet-34 stays.**
  - EfficientNetV2-S (2021, which keeps a ½-scale skip) equals it on both measures, and
    trains about 35% slower per sample.
  - ConvNeXt-Tiny (2022) is clearly worse: −0.055 tolerant F1 and −0.041 IoU, every seed
    below every baseline seed.
  - This fits ConvNeXt's 4× downsampling at the first layer, which leaves a 3–4 px filament
    under a pixel wide at its finest feature map. It also ran on a recipe tuned for ResNet-34
    (weight decay 1e-4, no drop-path), so the stem explanation is likely, not proven.
  - The architecture's age is not the limit. The limits are input resolution and what the
    labels can measure (§11.1).
- **Equal output weights help filaments a little and cost NSSC CH a little.**
  - Filament tolerant F1 +0.016: both seeds are above all five label-share seeds. IoU +0.011.
  - NSSC CH −0.007: both seeds are below all five, a small but consistent cost; its share of
    the loss fell from 66% to 25%.
  - SCSS CH +0.010 is within its seed spread; AR is unchanged.
  - The filament gap to the specialist shrinks from 0.057 to 0.041. Loss share explains about
    30% of it.
  - The rest is unexplained. Candidates: competition for capacity in the shared network;
    BatchNorm statistics dominated by NSSC frames; selection on the four-output mean.
- **Next** (§17):
  - the general model with equal weights and tolerant Dice for filaments;
  - if filament area matters, the Dice + tolerant Dice mix on the specialist.

---

## 12. Scientific analyses beyond the headline metric

### 12.1 Many "false positive" coronal holes are filament channels

`scripts/check_filament_ch_overlap.py` → `outputs/analysis/filament_ch_overlap/` (both
removed 2026-12-06: the script is at 640dbc0).

The CH model's detections on SCSS validation and test frames (threshold 0.4, components
≥20 px at 512, within 70°) are split into "matched" (overlapping a labelled CH, 413) and
"disputed" (108). They are then compared with the 512 px filament ensemble's predictions.

| | Detections | Touch a filament (by count) | Area share of those touching | Within 6 px (by count) |
|---|---|---|---|---|
| matched | 413 | 3% | 4% | 5% |
| disputed | 108 | **21%** | **25%** | 25% |

- Filament predictions cover only 0.5% of labelled CH area: the filament model does not fire
  inside real coronal holes.
- The touch rate rises with size: 4% under 100 px, 19%, 29%, and 40% above 1,600 px.
- Gallery mechanism: the disputed detection is the broad dark lane around a filament in 193 Å
  (a filament channel), with the filament itself a sharp dark ribbon in 304 Å inside it.

### 12.2 Magnetic test of disputed detections

`scripts/fetch_hmi_magnetograms.py`, `scripts/check_disputed_ch_magnetic.py` →
`outputs/analysis/disputed_ch_magnetic/`. The check script and its outputs were removed
2026-12-06 (it used the filament model's masks; script at 640dbc0); the fetch script and the
magnetograms (`data/raw/hmi_m45s/`) stay.

**Method.**
- Coronal holes sit on one dominant polarity; filament channels sit on polarity inversion
  lines.
- Measure the flux balance R = |Σ B_r A| / Σ |B_r| A over each region, following Hofmeister et
  al. 2017 (49 ± 16% for CHs) and CATCH (Heinemann et al. 2019: non-CH screen R < 10%).
- No paper validates a threshold, so the decision rests on comparisons:
  - SCSS labelled holes as the reference;
  - each disputed shape moved to 3 random quiet-Sun places as a paired null.
- Data: HMI 45 s line-of-sight magnetograms in Gauss, B_r = B_los/μ, true area 1/μ,
  box-averaged to 1024. Alignment checked: correlation with AIA 304 peaks at zero shift.
- Only regions with mean μ ≥ 0.5: near the limb, 1/μ amplifies noise.

**Results.**

| Group (mean μ ≥ 0.5) | n | Median R | CH-like (R ≥ 0.41) | Balanced (R < 0.14) |
|---|---|---|---|---|
| labelled CHs | 326 | 0.41 | 50% | 10% |
| model detections matching a label | 316 | 0.42 | | |
| **disputed, touching a filament** | 23 | **0.14** | **0%** | **48%** |
| disputed, not touching | 52 | 0.30 | 40% | 33% |
| same shapes moved to quiet Sun | 295 | 0.29 | 33% | 28% |

- Labelled CHs behave as the literature says; 6% fail CATCH's screen.
- **Disputed detections touching filaments are magnetically balanced:** none CH-like; 78% more
  balanced than their own shape elsewhere (paired Wilcoxon p = 1e-4). Together with §12.1,
  they are filament channels, and the annotators were right to leave them out.
- **The other central disputed detections look like the quiet Sun around them** (paired
  p = 0.28). The test cannot call them as a group: ~40% are individually as unipolar as a
  typical labelled hole (candidates for review), a third are balanced.
- By area: of the disputed area, 25% touches filaments (balanced), 46% is central and not
  touching (mixed), and 29% is near the limb (untested).
- Caveats:
  - 45 s magnetograms are noisier than the 720 s ones used in the papers.
  - CH detections are 512 px predictions upsampled to 1024.
  - The filament masks are model output.
- **Implication:** "the model is better than the labels" is weakened. For about a quarter of
  the disputed area the model was wrong. EUV alone cannot separate CHs from filament channels,
  which argues for HMI as an input (§17).

**Follow-up (2026-12-06): did adding filaments fix this?** Filaments were added to the
project to cut these false detections.

`scripts/check_ch_filament_confusion.py` → `outputs/analysis/ch_filament_confusion/` (both
removed 2026-12-06 after this result; the script is at 640dbc0).
- **Frames:** SCSS test (90 frames with CH labels) and NSSC test (485 frames), restricted to
  the disk within 70°. Detections are the §12.1 components (≥20 px).
- **Filament marker:** fixed for every CH model, the tolerant-Dice filament ensemble (§11.8).
- **Measure:** the share of a model's predicted CH area that is disputed (no labelled CH) and
  touches a filament.

| CH output, SCSS frames | Seeds | False CH on filaments, share of predicted CH area | Per 100 frames | Share of disputed area touching filaments |
|---|---|---|---|---|
| SCSS specialist (`all7_ch*`) | 5 | **1.4%** (0.5–3.7%) | 13.8 | 18% |
| Two-output SCSS+NSSC (no filaments) | 5 | 0.25% (0–0.85%) | 2.2 | 4% |
| General (with filaments) | 5 | 0.36% (0.02–0.87%) | 3.3 | 6% |
| General, equal weights | 2 | 0.0% | 0 | 0% |

On NSSC frames the rate is 0.03–0.08% for every arm, the NSSC specialist included.

- **The problem was real for the SCSS-only model and has mostly gone.**
  - Joint training with NSSC removed about 80% of it, before filaments were added.
  - Four of five specialist seeds are above every two-output seed but one.
- **Adding filaments did not reduce it further.** General 0.36% vs two-output 0.25%; the seed
  ranges overlap.
  - Equal weights give 0 on both seeds, but at these rates that is a few detections in 90
    frames, too few to resolve.
- **Likely reason:** the joint model's CH loss never sees a filament label. MAGFiLO frames
  carry no CH labels and CH frames carry no filament labels, so nothing in the loss says
  "filament, therefore not CH". The two tasks share only features.
  - NSSC's 2010–2024 frames, where annotators also leave channels out, taught the CH output
    more.
- **A filament veto hurts.** Removing CH detections that touch a filament lowers IoU in every
  arm: −0.016 for the SCSS specialist, −0.0003 to −0.008 for the joint models.
  - Holes often border filament channels: 0.2–3.7% of predicted CH area is true CH touching a
    filament, more than the false area.
  - Precision rises by 0.000–0.010; recall falls by 0.001–0.032.
  - The model's own filament output does the same.
- **Caveats:**
  - The marker is a model prediction of the filament itself; channels are broader.
  - SCSS test covers only 2012–2015.
  - Disputed area that touches no filament (the other 94–96%) is not addressed here.

### 12.3 What the filament model responds to

*Removed 2026-12-06 with the rest of the filament work (code, configs and run records in git history at 640dbc0); kept here as the record.*

`scripts/probe_filament_model.py` → `outputs/analysis/filament_model_probes/`. 1024 px
three-seed ensemble, 177 test frames, micro tolerant F1 0.707.

**Channel ablation** (drop one channel, in-distribution):

| Channel (Å) | 94 | 131 | 171 | 193 | 211 | 304 | 335 |
|---|---|---|---|---|---|---|---|
| F1 without it | .698 | **.663** | .686 | .699 | .709 | **.665** | .697 |
| F1 with only it | .08 | .10 | .20 | .33 | .21 | .29 | .11 |

- No channel suffices alone. 304 and 131 carry the most that the others don't.
- Measured filament contrast is negative in every channel, strongest in 304 (−0.64), then 193
  (−0.49) and 211 (−0.39). Why 131 matters despite weak contrast is untested.
- **By latitude:**
  - F1 0.66 (0–15°), 0.71 (15–30°), 0.75 (30–45°), 0.66 (45–60°);
  - recall 0.33 at 60–75°;
  - nothing above 75°.
  - The model cannot be used for polar-crown filaments.
- **Synthetic probes** (shapes with the measured per-channel contrast added to quiet-Sun
  places):
  - A 4 px curved ribbon gets mean P 0.78; a disk of the same area and darkness 0.06. **The
    model responds to thin, elongated dark structure, not dark area**; thinner is stronger.
  - Sharply non-linear: nothing fires at 0.5× contrast, and even 16 px ribbons fire at 1.5×.
  - A conjunction across channels: a ribbon dark in one channel barely registers even at 2×.
  - At 1.5–2× contrast, the inner rim of a large dark square lights up. Filament false
    positives along coronal-hole edges are therefore plausible; untested.

### 12.4 Filament pseudo-labels on SCSS frames

*Removed 2026-12-06 with the rest of the filament work (code, configs and run records in git history at 640dbc0); kept here as the record.*

`scripts/check_filament_pseudolabels.py`. 68 SCSS frames with a held-out MAGFiLO observation
within 12 h; annotators' polygons are differentially rotated to the SCSS time.

| Gap | Pairs | F1 on SCSS frame | F1 on own frame |
|---|---|---|---|
| ≤3 h | 7 | 0.690 | 0.700 |
| 3–6 h | 12 | 0.640 | 0.701 |
| 6–12 h | 49 | 0.616 | 0.680 |

- There is no domain penalty on SCSS frames.
- The drop with gap is the reference ageing.
- Filament pseudo-labels for a joint model would be about as good as the model on its own
  test set. They were not used.

### 12.5 Does the model reproduce the solar cycle?

From the Tracks art work (`art/tracks/validate_daily.py`). Detections are reduced to centroids
and tracked across days. The CH/AR model was trained only on 2012–2015 and run on every day
2010–2026. It reproduces:
- AR detections per day: 6.3 (2014) → 0.4 (2019);
- AR mean latitude: 13.6° → 24.4° in 2020, as the new cycle starts at high latitude;
- polar share of CH area: 34% → 77%;
- Spörer drift of the AR belts: 18.6° → 13.4° from 2012 H1 to 2015 H1;
- a later peak in the southern hemisphere.

The Wings piece is Maunder's butterfly diagram built from the detections. Its yearly ripple in
the polar ribbons is B0 (Earth's orbital tilt), not solar.

⚠ Caveats:
- This is qualitative agreement with known behaviour, not a quantitative comparison with a
  published catalogue.
- Minimum-year predictions carry the 8-bit-floor domain shift (§7.8).
- The 2010 points come from mis-scaled inputs in `daily_v1`.

### 12.6 Other findings recorded along the way

- **AIA inter-channel scale differences** against 304 range from 0.05% to 0.7% and are ordered
  by formation temperature (171 0.998 … 193 0.993). This is the projection of hotter, higher
  structures, not a header error; the 7-channel stacks are consistent.
- **The lunar transit of 2019-03-07** (art: Calibration Image, Transit Mosaic, Transit Film):
  - header disk centres are wrong during the transit;
  - channels disagree by up to 33 px, grouped by telescope;
  - Helioviewer's 171 Å short (0.5 s) exposures carry a raised sky floor beyond the limb: about
    2 bytes, and every fourth one (a 2-minute rhythm) about 9, against about 1 in the 3 s frames.
    Blended over the full disc they lit a pulsing cap at the frame edge (found 12-11; the
    slide's 171 Å film uses the long exposures only);
  - 34 JSOC synoptic files (2025-12-24) are all NaN with clean headers, now rejected.
- **QC exclusions of the daily sweep** (The Excluded): 180 of 41,591 frames on 66 dates.
  Calibration-image runs recur in early October (2011–2014). 69 of the 180 rejects look
  ordinary on all eight visual statistics.

### 12.7 Would neighbouring days help? (temporal context, 2026-12-03)

**Question.** Is a temporal model (e.g. a ConvLSTM over several days) worth building?

**Method.** A check that needs no training, `scripts/check_temporal_context.py`:
- Take the stored daily predictions of `scss_nssc_heads_s42` for days t−3…t+3 around each
  coronal-hole test frame.
- Rotate them to the label's time with the differential-rotation code of the rotation films.
- Average the probabilities, threshold, and score against the label.
- Compare with the single nearest day, rotated the same way.
- No neighbour day is a training day: the nearest is 4 days away.

**Results.**
- **Averaging neighbouring days lowers test IoU, everywhere on the disk.**

  | Window | SCSS labels (90 frames) | NSSC labels (485 frames) |
  |---|---|---|
  | t±1 | −0.013 [−0.018, −0.009] | −0.006 [−0.009, −0.003] |
  | t±2 | −0.045 | −0.025 |
  | t±3 | −0.089 | −0.049 |
  | t−3…t (past days only) | −0.171 | −0.101 |

  - The east/west limb is no exception: −0.027 and −0.017 for t±1. This is where a hole is
    seen better on other days, so it's where a gain was expected.
  - With each window's threshold re-chosen on validation, t±1 still loses 0.012 (SCSS) and
    0.005 (NSSC), and both intervals exclude 0.
- **The labels change from day to day more than the model does.**
  - On 199 consecutive pairs of NSSC days, yesterday's mask rotated to today is compared with
    today's mask (disk within 0.9 R☉).
  - The NSSC labels agree with themselves at median IoU 0.56. The model's NSSC output agrees
    at 0.66.
  - Without rotation the agreement is 0.15–0.17, so the rotation is doing its job.
  - Rotating at the rigid Carrington rate fits slightly better than the Howard differential
    rate (model 0.68 vs 0.66; labels 0.563 vs 0.559). This fits coronal holes rotating more
    rigidly than the photosphere; the difference is small.

**Reading.**
- Each day's label records that day's hole, as drawn that day. Neighbouring days add stale
  shape, not information.
- The model is already more consistent from day to day than its labels.
- *A reading across sections (12-07), not a separate test.* The two label sets agree at 0.52
  on the same days (§11.4), about as well as NSSC agrees with itself from one day to the next
  (0.56, within 0.9 R☉). The model's two outputs agree with each other at 0.81–0.90, and two
  separately trained models at 0.79 (§11.5). So most of the disagreement between SCSS-Net and
  NSSC looks like inconsistency within each label set, not a difference of definition, and
  that inconsistency is probably what holds every configuration near 0.65 (§11.1). The
  systematic difference is smaller: NSSC holes about 15–20% larger, mostly at the polar limbs.
  Caveats:
  - the day-to-day figure includes real evolution, so it understates NSSC's consistency;
  - the two outputs share a network, which pulls them together;
  - consistency isn't correctness.
- Averaging is a crude use of time, so this doesn't rule out a learned temporal model. But
  the expected gain against daily labels is small, likely below the seed-to-seed spread
  (SD 0.004), and the data-loading cost would multiply by the window length (§9.4).
- For films, smoothing over t±1 is an aesthetic choice that costs 0.005–0.013 IoU.

---

## 13. Inference at scale: the 2010–2026 daily sweep

`scripts/daily_inference.py`; predictions stored as uint8 round(p × 255) with a JSON sidecar
(runs, epochs, thresholds, sample ids). A list of runs gives a mean-probability ensemble at the
mean threshold.

| Cache | Prediction file | Model(s) | Outputs | px | Threshold |
|---|---|---|---|---|---|
| `daily_v1` | `predictions_unet_7ch_scratch` | `unet_7ch_scratch` (epoch 99) | CH, AR | 512 | 0.4 / 0.4 |
| `daily_v1` | `predictions_filament_512_lr5e4_s42` | `filament_512_lr5e4_s42` | filament | 512 | 0.4 |
| `daily_v1` | `predictions_filament_1024_ensemble` | three 1024 filament seeds | filament | 1024 | 0.433 |
| `daily_v2` | `predictions_unet_7ch_scratch` | rerun on corrected inputs | CH, AR | 512 | 0.4 / 0.4 |
| `daily_v2` | `predictions_nssc_ch_s42` | `nssc_ch_s42` (trained on v1) | CH | 512 | 0.6 |
| `daily_v2` | `predictions_scss_nssc_heads_s42` | combined, both outputs | CH ×2 | 512 | 0.5 / 0.5 |

All cover 5,948 days (2010-06-02 → 2026-11-21).

⚠ Daily caveats:
- The models were trained on 2012–2015 (SCSS) or 2010–2024 (NSSC). Everything after is
  extrapolation.
- Minimum years sit under the 8-bit floor (§7.8).
  - The seed study (§11.6) shows SCSS-only CH models extrapolate there unpredictably: 2019
    NSSC-label IoU is 0.22–0.60 depending on seed.
  - So the `unet_7ch_scratch` CH predictions for minimum years rest on one seed's arbitrary
    behaviour.
  - `predictions_scss_nssc_heads_s42` comes from a model trained across 2010–2024 and is
    stable there.
- Channels within a daily sample are not forced to be co-temporal: median spread 27 s, but
  15 days exceed 1 h.
- The `daily_v1` filament predictions for 2010 come from the old inputs.

### 13.1 The public API (`import solarsight`, 12-07)

```python
import solarsight
result = solarsight.detect("2024-12-19 00:00")  # fetch 7 channels, preprocess, predict
result.holes(); result.plot(); result.save("x.npz")
```

**Parts:**
- `src/solarsight/inference.py`:
  - `fetch`, from Helioviewer into a frame store, or `offline=True`;
  - `load_model`, which takes a name, a model file or a run directory;
  - `Model.predict`;
  - `detect`;
  - `Detection`: masks, overlap, holes, summary, plot, save.
- `examples/coronal_holes.py`: the same from the command line.
- `scripts/export_model.py`: writes a run as one model file.

**The model file** `solarsight-coronal-holes-v1.pt`, from `scss_nssc_heads_s42`, epoch 51:
- 98 MB; SHA-256 `7d992b5e…bda9c30`.
- It loads with `torch.load(weights_only=True)`.
- It holds the weights, the data config, the thresholds and the training cache's
  `preprocess_config.json`: normalisation, harmonisation and QC rules. The frame review's
  rejections are folded into `exclude_frames`.
- Not published yet.

**Same inputs as training:**
- Frames are registered and quality-checked by the training worker
  (`register_sample_frames`) into a temporary cache in the daily-cache format, then read by
  `ScssNetDataset`.
- On four dates (2024-12-19, 2017-09-10, 2011-03-01, 2010-06-23, the last with early
  byte scaling), the network inputs are bit-identical to `daily_v2`'s, and CPU fp32 outputs
  are identical.
- On GPU, bf16 differs from the stored predictions by ≤ 2/255 on ~3% of pixels, because the
  arithmetic depends on how the batch is made up.

**CPU cost** (32-core workstation):

| Step | Time |
|---|---|
| Load the model | 1.7 s |
| Prepare the 7 images | 0.45 s per time |
| Network: 1 / 4 / 8+ threads | 0.46 / 0.15 / 0.09 s |
| Peak memory | 1.7 GB |

- Preparation was 3.3 s per time until the inversion check was made optional
  (`check_inversion`).
  - That check decodes each frame again at 4096 px and took 85% of the time.
  - Its flag excludes nothing under this model's QC, and it compares a frame with the median
    of its own batch (one time).
  - The API keeps the check only if `inversion_outlier` is in `qc.exclude_flags`.
- A GPU matters only for large batches.

**Packaging:**
- `import solarsight` loads the API lazily, so torch isn't imported until it's used.
- Core dependencies are what inference needs. Training, curation, apps and figures moved to a
  `research` extra, which `dev` includes. The lock's versions didn't change.
- With every research package made unimportable, the full API path still runs.

⚠ **Not tested:**
- live Helioviewer fetching (downloads are blocked here; the code path is the daily sweep's
  `fetch_one`);
- a clean install from the package index (some locked packages aren't in the local cache).

**Areas:** in MSH with a 1/max(μ, 0.1) correction. `Detection.holes()` now uses the
tracker's hole definition (§13.2): union of both conventions, and a size rule on the area at
μ ≥ 0.3.

### 13.2 Coronal-hole tracking (12-07)

**Goal (the user's idea):** tag each detected hole with the day the model first identified it,
and follow that hole until it disappears. Decisions: one ID per disk passage (a hole coming
round again gets a new ID); identity is the union of both conventions' outlines, with each
convention's area recorded; polar holes tracked and flagged.

**Method** (`src/solarsight/tracking/`):
- **One hole definition** (`objects.py`), shared with `Detection.holes()`:
  - an 8-connected region of either convention's outline (each at its threshold);
  - it counts if ≥ 500 MSH lies at μ ≥ 0.3. The old rule, on total area with a 1/max(μ, 0.1)
    correction, let limb slivers through;
  - a region reaching |lat| ≥ 70° is polar: its part poleward of 60° joins that hemisphere's
    cap, and its other parts are ordinary holes flagged `attached_to_cap`;
  - centroids are vector means on the sphere.
- **Matching** (`grid.py`, `tracker.py`) on a 0.5° Carrington grid, where a rigidly rotating
  hole stays on the same cells, so no image warping:
  - overlap only on cells seen at μ ≥ 0.2 on both days;
  - a link needs 0.2 of the smaller co-visible area and 50 MSH shared;
  - each track takes the linked hole it overlaps most.
- **Merges and splits:** a merged hole carries all IDs, and each keeps its last outline of its
  own. A split within 5 days returns each piece to its ID by that outline; after 5 days the
  smaller ones end as `merged`. A piece that no track takes starts a track `split_from` its
  parent; one that rejoins within 3 days ends as `rejoined`.
- **Missed days:** one missed day is bridged; a "faint" day (p ≥ 0.35 over half the outline)
  is not a miss; a track ends after 2 misses while well in view. Visibility follows the size
  rule, so a hole is out of view when what remains at μ ≥ 0.3 is under 500 MSH.
- **Days:**
  - keyed by `requested_date`;
  - degraded days (no 193 Å, or under 4 channels) can't start or end tracks;
  - days with under 2 channels are skipped (23 in the archive);
  - gaps over 7 days end every hole track (`data_gap`).
- **Polar caps:** one track per hemisphere (`PCH-N-YYYYMMDD`), ending after 54 pole-facing
  days without a cap.
- **IDs:** `CH-YYYYMMDD-NN` (first day, rank of area among that day's new holes).
- **Catalogue** (`store.py`): observations, tracks, events and links as parquet, plus state.
  Adding days one at a time equals a full run (tested), and re-running a day changes nothing.
- **Entry points:** `solarsight.track(start, end)` returns `Tracks` (`on`, `history`, `plot`,
  `select`); `scripts/track_holes.py` runs the stored daily predictions (`--update` adds
  days); `scripts/track_report.py` writes statistics, review sheets and strips.
- **Tests:** 23 synthetic tests (`tests/test_tracking.py`; helpers in
  `tests/synthetic_holes.py`): Carrington-fixed caps drawn with the real B0 and L0, covering:
  - rotation in and out, appearing and disappearing, a bridged miss, faint days, data gaps
    and degraded days;
  - splits, a merge that separates again with its IDs back, a lasting merge, a split piece
    rejoining, and growth from a sub-threshold region;
  - a polar cap held through a year, and one ending;
  - full equal to incremental, and the API.

**Archive catalogue** (`outputs/tracks/scss_nssc_heads_s42/`; 5,948 days in 12.5 min on CPU):
- 3,342 hole tracks, 40% transient (seen on under 3 days); 8 polar-cap tracks; 1,107 holes
  attached to a cap at some point.
- Non-transient births (1,997):
  - `rotated_in` 32%;
  - `appeared` (on the disk) 38%;
  - `uncertain` (partly near the limb) 17%;
  - `from_cap` 6%, `split` 4%, `grew` 2%.
- Non-transient deaths: `rotated_out` 57%, `disappeared` 21%, `uncertain` 15%,
  `absorbed_by_cap` 4%, `merged` 3%.
- Full passages (rotated in and out, n = 500): seen on a median of 11 days (IQR 10–13), from a
  median of 68° east to 66° west.
- Merges: 1,147 merge events, 447 later separations, 254 lasting merges. Splits: 383, of
  which 110 rejoined within 3 days.
- Per year:
  - holes per day 2.4–4.1, highest 2018–19;
  - transient share 27–54%, highest in the minimum years 2018–21 (the 8-bit floor, §17
    item 8);
  - merges 0.06–0.45 per day;
  - the median overlap of a linked hole with its previous outline is 0.88–0.94.
- Review sheets for CR 2286–2298 and random strips (`report/`), checked by eye: IDs hold
  through rotation, and a merge on 2025-01-13 separated the next day with both IDs back.

**Finding: holes that "appear" on the disk are mostly the model's view, not formation.**
- **Where they appear:** 91% of on-disk appearances are east of the central meridian (mean
  CMD −30°), and 83% of on-disk disappearances west of it (+20°). Formation and decay would
  be spread evenly.
- **Re-detection:** a hole seen today is matched again tomorrow 97–99% of the time when it
  will be 30–75° east, 91% at the central meridian, and 66–76% within 30° of the west limb.
- **By eye:** in 6 of 8 large appearances checked, the hole is plainly dark in 193 Å the day
  before, about 55–65° east, without an outline. One was 15,900 MSH on its "birth" day.
- **Darkness test** (median 193 Å byte inside the outline minus quiet Sun at the same μ;
  ratio of the day before to the day of):
  - 57% of appearing holes' regions were already at least half as dark the day before
    (median ratio 0.54);
  - holes that genuinely rotated in from the limb give 0.51;
  - splitting appearances at 0.5 leaves both halves equally east-heavy (92% vs 91%), so a
    simple darkness threshold doesn't isolate formation either.
- **Why:** a hole's contrast falls toward the limb only modestly (relative to its value at the
  central meridian: 1.0 at μ ≥ 0.75, ~0.9 at μ 0.5, ~0.75 at μ 0.3, for detected holes).
  The model's starting distance depends on the hole's darkness: dark holes from about 68°
  east, fainter ones from 50–20°.
- **Consequences:**
  - the tracker calls these `appeared` / `disappeared`, records `contrast`, `dark_before` and
    `dark_after` as evidence, and makes no claim of formation;
  - first and last days are when the model saw the hole;
  - a rough population estimate: if formation were even across the disk, about 134 of the
    765 appearances are formation (twice the 67 west of the central meridian), and about 138
    of the 416 disappearances are decay.
- **What this means for the model:** its effective field of view for coronal holes is
  narrower than the disk and contrast-dependent, and the boundaries near the limb are
  where the two conventions also part (see the SCSS-Net outline shrinking faster toward the
  west limb in `Tracks.plot`).

### 13.3 The live site (12-07)

**Goal (user):** a website in a container that installs SolarSight from the repository, runs
the model on the newest SDO images about once an hour, keeps no images, saves each run's
objects and tracks in SQLite, and lets a visitor scrub through time over images pulled from
Helioviewer. Decisions: the model file is a GitHub release asset (`model-v1`, downloaded and
SHA-256-checked on first start); the history is seeded with the 2010–2026 archive; the image
is updated by rebuilding.

**Tracking at any cadence.** The tracker's rules counted frames: at an hourly cadence a hole
would have ended after 2 faint hours, a polar cap after 54 hours, and `rotated_in` births
would have vanished (an hour moves a hole 0.55°). Changes (`tracking/tracker.py`):
- **Two time keys.** A frame's requested time drives the rules; its observation time keys
  rows. A frame whose observation isn't newer than the last one's is skipped as `stale`
  (Helioviewer answering two requests with the same image).
- **Rules in time, not frames.** A missed frame adds the hours since the previous frame, at
  most 24, toward `max_misses` and `max_unseen` days. A cap's absence adds the days elapsed.
  Merge expiry and rejoining compare hours.
- **Births** are judged against the newest frame at least a day older (a small ring of
  recent frames), not the previous frame.
- **IDs** count on through a date across frames, kept in the state.
- **Check:** with one frame a day every rule reduces to the daily one. The re-run archive
  catalogue equals the earlier one table for table (32,984 observations, 3,350 tracks, 8,672
  events, 17,016 links; dtypes and the parameter hash `c07164a636cb` too). Golden tables from
  the earlier tracker are tests (`tests/data/tracking_golden/`).

**The SQLite catalogue** (`tracking/database.py`):
- **Tables.** The four parquet tables, plus:
  - `runs`: one per requested time, with its status (tracked, unusable, stale, no_data,
    error) and origin (archive, backfill, hourly);
  - `channel_frames`: each channel's Helioviewer image id and the header values that place
    it;
  - `objects`: the frame's holes and caps, with outlines;
  - `outlines`: each convention's region.
- **Partial state.** The tracker keeps only open tracks in the state; `drain` hands over each
  frame's changes and forgets closed tracks. Closed tracks are never read again, which was
  checked line by line.
- **Transactions.** Each run is one transaction with a revision check, so two writers can't
  both record.
- **Checks.** Hourly synthetic frames reloaded from SQLite before every frame equal one
  in-memory run, through flicker, merge expiry, rejoining, a gap, degraded, unusable and stale
  frames, and cap absence. An update not recorded is lost cleanly.

**Placing outlines on Helioviewer's images.** Outlines are stored in disk coordinates (x west,
y north, solar radii). Per channel, the inverse of the training registration maps them onto
that frame's pixels; the page applies it as an SVG matrix. Drawn on the decoded archive
JP2s, the outlines and the limb sit where they should, checked by eye:
- 2024-12-19, an ordinary frame;
- 2018-04-21, rolled 180°, where the JP2 is upside down and the outlines follow it.

Rolled frames are rare: 50 channel frames on 10 days (around 2018-04-19 to 04-23 among
them) are rolled about 180°, and about 3,900 others by 0.01–0.5°. Two things are for the user
to confirm in a browser:
- whether Helioviewer's rendered `downloadImage` keeps the JP2's geometry (with the page's
  limb circle);
- whether it turns rolled frames north-up. The limb circle can't show this; look at
  2018-04-21, where the holes should lie inside their outlines.

**Service** (`src/solarsight/service/`, `solarsight-service`):
- **Ingest.** Every hour at :15 a subprocess requests the times after the newest the
  catalogue has tried: daily at 00:00 while more than 36 h behind (so tracks open in the seed
  continue across downtime), then hourly. It fetches the 7 channels into a temporary
  directory, predicts on the CPU, tracks and records. No data → `no_data`; model or tracking
  error → `error` (not retried); network failure → nothing recorded (retried). A file lock
  stops two passes overlapping.
- **API and page.** A read-only JSON API (`/api/status`, `/timeline`, `/runs`,
  `/runs/{id}`, `/tracks/{id}`) and a vanilla-JS page:
  - the whole record as a strip, and a slider over a 27-day window;
  - the Helioviewer image with both conventions' outlines and hole IDs;
  - a hole's track: birth and death, area per convention over time.
- **Container** (`deploy/`): python:3.12-slim, CPU PyTorch, SolarSight from the repository's
  tarball at a ref, a non-root user and a data volume. A seed mounted at `/seed` is copied in
  on first start.
- **End to end, offline.** The real model on a CPU against the archive's frame store, from
  outside the repository: 2 frames tracked in about 5 s including the model load; the hours
  without a stored frame recorded as `no_data`.
- **Seed catalogue** (`scripts/build_site_db.py`, 18 min): 5,925 tracked runs and 23
  unusable ones, 24,191 objects with outlines, 49 MB. Its tables equal the parquet
  catalogue's, with the tracker reloaded from SQLite before every frame from 2026-01-01, as
  the service does. API queries on it take 9–83 ms.

**Deployment (12-07).**
- **Release.** `model-v1` is published on GitHub with the model file. GitHub's SHA-256 digest
  of the asset matches `MODELS`. The repository was made public, because the build and the
  model download don't log in to GitHub.
- **Where it runs.** The author's workstation, from a directory on its local disk outside
  the repository: the Dockerfile, `seed/`, and a script `site.sh` (build, start, logs, status,
  stop, replay). The workstation's Docker module is rootless Docker 28 without the Compose or
  Buildx plugins, so the script uses plain `docker build` (the legacy builder) and
  `docker run`; `deploy/compose.yaml` isn't used there.
- **Settings.** The catalogue and the model file live in `data/` next to the script,
  bind-mounted at `/data`. The container runs as its root user, which rootless Docker maps to
  the author, so the files in `data/` are the author's. Port 8000 on every interface; 8 CPU
  threads for the model.
- **Image:** commit `edf5eb6`, CPU PyTorch 2.15.
- **First pass** (2026-12-07, 21:46 UT): the seed copied, the model downloaded and its SHA-256
  checked, and 12 daily backfill frames (11-22 to 12-03) all `tracked`, about 6 s each
  including the Helioviewer fetch. 2–6 holes per frame, against 1–7 (mean 3.9) over the
  archive's previous 90 days. 4 new tracks.

**Move to a Linode server (12-13).** The site is being moved off the workstation to a
Linode server running rootless Podman, with the live catalogue copied across (6,128 runs on
12-13). Podman needs two changes to the workstation's `docker run`:
- **`--userns=keep-id:uid=1000,gid=1000` instead of `--user 0:0`.** This maps the author's
  account onto the image's own user, so nothing runs as root even inside the container.
- **`:Z` on the bind mounts.** On the SELinux host, without it the container couldn't even
  stat `/data/solarsight.sqlite` (`PermissionError`, in a restart loop).

**Slides at `/slides/` (12-13).** The service serves a folder with an `index.html` at
`/slides/` when one is mounted at `/slides` (`SOLARSIGHT_SLIDES`, `--slides`). It uses
Starlette's StaticFiles, so videos get range requests and images and videos aren't gzipped.
The course deck's copy (index.html plus the 33 files it uses, 30 MB) is made by
`outputs/slides/solarsight-course/bundle_site.py` and mounted read-only, so changing the
slides needs no rebuild. The speaker notes are in the page's HTML, so they're public with it.
Tested with FastAPI's test client (`tests/test_service.py`); the image needs a commit with
this code to pick it up.

**Live at https://solarsight.rocketjetpack.site (12-13).** A headless-Chrome screenshot of
the 2026-12-13 21:00 UT frame (6,106 frames since 2010-06-02, 7/7 channels) is on the course
deck's Live slide. In it, the outlines sit on the dark holes of Helioviewer's 193 Å image, so
for a recent, unrolled frame the placement is right. The site draws SCSS-Net in blue and NSSC
in orange, the reverse of the deck and the art (amber SCSS-Net, blue NSSC).
The server's nginx (1.20.1, in front of the container) at first cut off responses after
about 350 KB, at random depending on the client's speed: large slide images showed half-drawn
and videos stopped. Spooling a response to disk was failing, and the user fixed it in nginx.
Afterwards all 35 slide files downloaded identical to the local copies, three times over.

**Still not checked:**
- the outline alignment for a rolled frame (2018-04-21) and the limb circle;
- reachability from other machines (the workstation's firewall);
- hourly flicker. The model's view is contrast-dependent (§13.2), so hourly frames may split
  and rejoin holes more than daily ones. `solarsight-service replay` (`site.sh replay`)
  measures it on a copy of the seed.

---

## 14. Visualisation and art

### 14.1 Process and toolkit

- Pieces are made with a project **data-art skill**, built 11-21 from a survey of about 130
  data artists. New ideas come from a **solar-art-pitch skill** (11-25), which writes slates
  of 5–8 one-page pitches to `art/pitches/`.
- Each piece has `art/<piece>/{brief.md, journal.md, statement.md}`.
- Each render is a reproducible run in `outputs/art/<piece>/<run>/`. It records parameters,
  seed, git state, a copy of the script, and an **"honesty ledger"** of every selection,
  transform, repair and addition made to the data.
- `src/solarsight/art/`:

| Module | Provides |
|---|---|
| `sources` | frames in stated units (`relative_log`, `dn_per_s`, degradation-corrected `intensity`) with censoring masks; labels, probabilities, activations |
| `tone`, `color` | tone curves; OKLab/OKLCH ramps with lightness checks; AIA colour tables "as a quotation" |
| `export` | physical print sizes; 16-bit TIFF with ICC profile and embedded colophon |
| `studio`, `review` | run bookkeeping and the honesty ledger; contact sheets and 1:1 crops for review |
| `extremes` | censoring-aware per-pixel min/max stacks (tested) |
| `fields`, `vector` | orientation fields, streamlines, isolines; pen-plotter SVG |
| `animate` | real-time-aware timelines and ffmpeg encoding |

- Design rules learned from critique (stored as project preferences): pieces must hold as
  images first; captioned grids and catalogues of thumbnails read as boring; pitches should
  explore untried territory.

### 14.2 Explanatory visualisation

- **Network diagram** (`visualization/network.py`, `scripts/draw_network.py`): a U-shaped
  Graphviz diagram traced from the actual model, with shapes and parameter counts →
  `outputs/network/`.
- **"Inside the SolarSight U-Net"** (`scripts/export_unet_explainer.py` →
  `outputs/unet_explainer/index.html`): an interactive page using real activations of
  `unet_7ch_scratch` on three days. It covers:
  - what the model is given;
  - the 64 first-layer filters across 15 channels;
  - the descent to a 16² summary and back;
  - what the skips carry;
  - from a logit to a mask;
  - input attribution;
  - receptive fields.

  The three days:
  - a typical day;
  - a dark lane nobody labelled (2015-05-28, the largest unlabelled CH detection: coronal
    hole or filament channel?);
  - a day with a missing channel.
- **Activations module** (`visualization/activations.py`): stage traces, top channels,
  receptive and effective receptive fields, attribution.
- **Not built:** the feature atlas and the inference app.

### 14.3 Pieces

| Piece | Date | Data | Encoding / idea | Status |
|---|---|---|---|---|
| **Darkest Pass** | 11-21 (+11-24) | 13 days of 193 Å, Aug–Sep 2015, no model | Per-pixel minimum over half a rotation: holes "step west" as daily copies. Inverts solargraphy. Two-ink OKLab ramp, letter print | Final |
| **Seven Passes** | 11-21 | Same window, all 7 channels | Ring of channels in AIA false colour by temperature; 26 in still plus build-up loop | Final |
| **When / Script** (Years) | 11-21 | 854 frames 2012–15, 335 Å; 1,486 SCSS CH polygons | When: colour = date of each pixel's maximum (Spörer's law appears). Script: every CH polygon filled with its own 193 Å, set as 32 lines of "asemic writing" | Final (archived on Ceph) |
| **Extremes** | 11-23/24 | As above, corrected | Audit of Darkest Pass/When: byte-floor and ceiling censoring, a new degradation-corrected unit, variations (Darkest When, Darkest Pass 171) | Stills |
| **Cycles** | 11-22/23 | Daily sweep 2010–26 plus model predictions | Bartels wheel, Two Cycles, Magnetic Cycle (CH/AR by latitude; a filament ink until 12-06), **Darkness Catalogue** (one Darkest Pass per half-rotation) | Sketches and print drafts |
| **Tracks: Drift, Skein, Wings** | 11-21/22 | `unet_7ch_scratch` detections, 2012–15 and 2010–26 | Centroid tracks in the Carrington frame: a film (Drift), a still (Skein), and a butterfly diagram from detections (Wings) | Final |
| **The Excluded** | 11-25 | 180 QC-rejected daily frames | The methods section as the picture: grid of rejects with the pipeline's reason | Final, then judged weak ("tiled gallery of rejects") |
| **Calibration Image** | 11-25 | One rejected 171 Å frame, 2019 lunar transit | The frame shown large and alone, as archived (one gamma); 30 in print | Final |
| **Transit Mosaic** | 11-25 | Same moment, 7 channels | Bands parallel to the Moon's edge, ordered by temperature | Final |
| **Transit Film** | 11-25/26 | 3,207 frames of the 2019 transit | Seven-wedge film, re-registered on the lunar edge | v2 rendered. A 171 Å-only cut in Calibration Image's tone (long exposures, 38.8 s, 1080 px) replaced the still on the course deck's closing slide, 12-11 (`outputs/slides/solarsight-course/make_transit_171.py`). On 12-13 its contrast was raised: the plain gamma left the quiet-Sun disc in a flat band (10–90% of disc pixels between 78 and 110 of 255), so Transit Film's local contrast (MGN's local term at 5–40 px of 2048, Moon pixels left out of the statistics so its edge gets no halo) is multiplied in, stronger on bright structure, thinned at the limb, with deeper mid-tones and a highlight shoulder (study in `art/_studies/transit-enhance/`). Fine detail rose about 4× and the web copies with it; re-tuned to AV1 2.7 MB, H.264 3.7 MB |
| **Rotation** (Cycle 25) | 11-23/24 (+12-06) | JSOC synoptic 2024–25; CH/AR predictions | Two panels since 12-06: AR on 171, CH on 193 (a triptych with filaments on 304 until then), outlines carried by differential rotation; 13.4 min 4K; plus a reel (~83 s) with the U-Net explainer, its MAGFiLO beat and 304 pass removed 12-06 | In progress (pointing jerks unfixed; not re-rendered since 12-06) |
| **Agreement, "Two Lights"** | 11-30/12-01 (+12-06) | Combined model `scss_nssc_heads_s42`, CR 2286–2298 | SCSS boundary in amber light, NSSC in azure; added, so agreement makes white; 6:30 film. 12-06 refinements (`art/agreement/sketch_afterglow.py`, 30 s 4K tests v2–v5): light spill and a short afterglow, one slow push-in tracking a coronal hole, a more textured Sun, and a framed layout (`framing.py`). The frame puts the Sun right of centre with a text column: key, film time and a live overlap readout (area inside both outlines ÷ area inside either) with its trace. A green agreement colour was tried and dropped (red–green colour-blind viewers lose the amber/agreement difference) | 6:30 film rendered (old look). The full 4K film in the 12-06 look was rendered 12-07 (`render_4k.py`): 12 auto-picked push-ins, one per rotation except one, with at least 20 s between them; resumable one-rotation segments. 6:30, 11,701 frames, 3840×2160, 1.15 GB, 10.7 h (`outputs/art/agreement/20261207-022613-film-4k-cr2286-2298-v5/`). Push-ins where the Sun passes under the text are not yet checked at full size. Brief numbers need updating. The course deck's title slide (12-13) takes this piece's 2x camera (the 12-06 test's 13.0 s frame, recovered by template match): a 60 s loop of the turning Sun with outlines was tried and dropped (`make_title_turn.py`); it shows a 24 s grey loop of twelve hours of full-resolution 193 Å instead, no model: Helioviewer frames, 17 Dec 20:15 – 18 Dec 08:15 UT 2024, each turned to 02:15 UT by differential rotation so only the corona moves, Gaussian-blended in time (σ 37.5 s, gaps blended over), this look's grey with local detail 0.3, 1280×1080. Enhanced for the title on 12-13 (an addition, credited on the slide): local detail raised to 0.75 on bright corona (0.3 in the dark), and the corona's changes magnified 3× by linear Eulerian magnification (each pixel's change over about 1.5 s of film, i.e. 45 min of Sun time, times 2, added back; faded out in the dark corona, where it was mostly noise and turned the hole to grit). The share of the picture visibly changing per second rose from 15% to 24%. 3.7 MB as AV1, 5.2 MB as H.264 (see *Course deck videos* below); the study is in `art/_studies/title-enhance/`. Two hours at 300× (tried first) barely moved. 2,289 of 2,328 frames used: 16 flagged in QUALITY (a calibration sequence 20:00–20:25 UT on 12-17 with 3–18 s exposures, which Helioviewer's byte scaling leaves far too bright; they lit the first 12 h render's start) and 23 short-exposure ramp frames left out (`outputs/slides/solarsight-course/make_title_corona.py`) |
| Survey Sheet, Potential, Thermometer, The Cut, Impression | 11-26 | Various | Design-forward proofs. Potential (iron-filings field lines from HMI, mismatch as subject) was the author's favourite. The Cut failed and was shelved | Proofs |

**Course deck videos, made web-friendly (12-13).** The deck's three videos (title loop, a
22 s Two Lights excerpt, the 171 Å transit) went from 19.0 MB of H.264, all fetched when the
page opened, to the following (title and transit figures as enhanced later the same day):
- **Two copies of each.** A 10-bit AV1 copy (SVT-AV1) comes first, and an 8-bit H.264 copy
  (x264 veryslow, High@4.1) is the fallback for browsers without AV1. The two sets total
  10.2 MB and 16.1 MB.
- **Lazy loading.** Each video loads only when the slide before it is shown, so opening the
  deck fetches only the title loop (3.7 MB with AV1).
- **Settings from a VMAF sweep against lossless masters.** The Two Lights copies score at
  least 93 mean and 90 in the worst 1% of frames. The title's fine, moving corona is expensive
  at any setting, and more so once enhanced, so its copies aim at 3–4 MB instead (AV1 VMAF
  85.6 mean). The transit, once its contrast was raised, would have been 7.4 MB (AV1) at its
  first settings; it now sits at 2.7 MB (AV1 VMAF 90.7 mean, 87.5 worst 1%).
- **One keyframe per clip.** SVT-AV1's default keyframe every ~6.7 s showed as dips in detail,
  and VMAF's worst frames sat exactly on those keyframes.
- **A 16-bit, undithered title master** added little (3%). Its fixed 8-bit dither was not
  what made the title expensive.

The masters (outside the deck, `outputs/slides/masters/`) are: the title's 8-bit and 16-bit
renders, the transit render, and frames 60–719 of the 4K Two Lights film, which is where the
excerpt was cut. `outputs/slides/solarsight-course/encode_web.py` makes all six copies.

### 14.4 Where the art fed back into the science

- **The Darkness Catalogue found the 2010 byte-scaling error** (a pale 2010 row) **and the
  8-bit floor at solar minimum** (grey 2017–2021 rows). This led to the 11-30 fix and the
  re-evaluation that changed `all7_ch`'s 2010 NSSC score from 0.357 to 0.505.
- **The Extremes audit:** the ramp's darkest 11% was never used because of the byte floor;
  2.7–6.9% of When's maxima were the 8-bit ceiling. This led to the censoring-aware stack code
  and the degradation-corrected unit.
- **Tracks validated the model across the cycle** (§12.5).
- **Rotation:** found mis-registered synoptic level-1.5 files with clean QUALITY, and all-NaN
  files.
- **Agreement:** quantified that the two conventions dispute rims, not holes (§11.5).
- **The Cut:** showed the model is near-binary and its disagreement with labels is not a
  threshold choice.

---

## 15. Engineering and reproducibility

- **Code:**
  - `src/solarsight/`: data, preprocessing, models, training, analysis, visualisation and art,
    about 16,000 lines including scripts.
  - Configs are YAML, loaded into typed dataclasses (`solarsight.config`).
  - Data contracts are Pydantic models.
- **Tests:** 400 collected (pytest).
  - Covered: ingest models, losses (including the DML = soft-Dice identity for 0/1),
    resumable training, fetching, caches, art extremes.
  - ⚠ `tests/test_scss_net_ingest.py` is empty.
- **Development:**
  - Built with Claude Code as a coding assistant throughout. Design decisions are logged with
    dates in `notes/GeneralNotes.md`.
  - The 11-29 integrity audit (§11.4) was a deliberate check on that workflow.
- **⚠ Provenance gaps:**
  - The git history has 8 commits; most work since 11-24 is uncommitted.
  - Every run's `config.yaml` records a git revision, but the training code was uncommitted
    when most runs were made: CH/AR runs record `16761f4`, later ones `1f69e99`. The hash
    doesn't pin the code that produced a run.
  - The same holds for caches. Several builders (`nssc_cache.py`, `rescale_daily_cache.py`,
    `cross_evaluate.py`, `fetching.py`) are untracked.
  - A code cleanup (11-24) was validated file by file for output-identical behaviour, but is
    paused with one unreviewed part (`notes/CleanupCheckpoint.md`).
- **Determinism:** seeds fix Python/NumPy/torch RNGs. Multithreaded CPU training and GPU
  kernels are not bitwise reproducible.
- **Licences:** project code MIT; SCSS-Net GPL-3.0; MAGFiLO **CC BY-NC 4.0** (non-commercial;
  matters for any art sale using filament labels); NSSC CC BY 4.0.

---

## 16. Limitations and threats to validity

**Labels and what the metric measures**
1. Every score is agreement with one labelling convention. SCSS-Net labels are SPoCA-derived
   and inconsistent:
   - coverage varies (May–June 2015);
   - polygons are crude;
   - per-year offset residuals of 3–7 px remain.

   IoU against them cannot reward finding holes the annotators missed or rejecting filament
   channels, and may penalise it.
2. There is no gold set. The NSSC check shows consistency with an independent reference
   (0.54 vs label–label 0.52), not correctness.
3. The filament ceiling (tolerant F1 0.81) is H-alpha annotators on H-alpha. EUV-only inputs
   are expected to fall short for physical reasons.

**Statistics**

4. Small test sets: 90 SCSS CH images in 8 months (34 weeks). The CH 95% interval is ±0.05.
5. Most bootstrap intervals cover test sampling, not seed variance. Differences ≲0.01 are
   noise even when such an interval excludes 0 (§10.4).
   - The CH comparisons between label sets now have five seeds per arm (§11.6).
   - The CH/AR configuration sweep (§11.1) still has one seed per configuration.
   - The SCSS-only model's seed variance is large: SD 0.014 on its own labels, 0.032 on NSSC
     labels.
6. Checkpoint and threshold are chosen on the same validation split; validation scores are
   optimistic by 0.003–0.012. Only test scores are reported as results.

**Splits and leakage**

7. A 7-day buffer cannot stop recurring coronal holes (27-day rotation) or long-lived
   filaments appearing in train and test at different rotations. No longer-buffer sensitivity
   test was run.

**Inputs**

8. The inputs are 8-bit Helioviewer quicklook JP2s:
   - censored at floor and ceiling;
   - the floor binds coronal holes at solar minimum (unfixed domain shift);
   - level-1.0 harmonisation is extrapolated to 2016–2018;
   - the inversion check is weak for 94/304/335.
9. EUV alone cannot separate coronal holes from filament channels. No magnetic input.
10. Daily channels are not forced to be co-temporal.

**Specific data sets**

11. **MAGFiLO:**
    - frames were sampled from filament-rich intervals, so scores describe that population;
    - labels are on H-alpha, mapped to EUV;
    - the model is blind above ~60° latitude;
    - 42 January-2011 training frames still carry the old scaling.
12. **NSSC:**
    - masks are 0–12 h from their frame (median 4 h) and only derotated;
    - some were relabelled by a model (which ones is not recorded);
    - no masks in 2018 and few in 2021;
    - no test months in 2012, 2020, 2021, 2024;
    - the NSSC specialists and fine-tunes were trained on `nssc_v1` (2010 inputs mis-scaled).

**Measurement details**

13. The rasteriser grows polygons ~0.5 px. Areas are projected, not deprojected; R☉ = 960″
    is assumed (true value varies ±1.7%).
14. The magnetic test uses 45 s magnetograms and only regions with μ ≥ 0.5. 29% of the
    disputed area (near the limb) is untested.
15. The solar-cycle reproduction (§12.5) is qualitative.

**Reproducibility**

16. Runs and caches can't be tied to a commit (§15).

---

## 17. Open items and future work

From the notes and sessions, in rough order of scientific value:

1. **Independent reference work.**
   - Tag the 55 unlabelled and 16 missed CH objects in `objects.csv` (about 2 hours).
   - A small gold set.
   - CHASM-SWPC (2017/2019/2022/2024, including the 2019 minimum) as a third reference.
   - A head-to-head with SCSS-Net: its architecture retrained on these splits (no weights
     are released) and scored on the same test frames.
   - NSSC's AR masks (18 GB, still zipped) for an independent AR check.
2. **Magnetic input:** add an HMI channel. The disputed-detection test shows EUV can't
   separate filament channels from holes (CHRONNOS does this).
3. **Training that stops copying label noise:**
   - a boundary-band ignore mask;
   - a positive-unlabelled or down-weighted negative loss;
   - self-training or STAPLE consensus.

   Judge these only against an independent reference.
4. **Label-free checks:**
   - temporal consistency: measured 12-03 (§12.7). The model agrees with itself from one day
     to the next at median IoU 0.66, its NSSC labels at 0.56;
   - CH area and latitude statistics against published cycle-24 values.
   - A temporal model (LSTM) is not recommended on present evidence (§12.7).
5. ~~**One general CH/AR/filament model**~~ (12-03; five seeds done at 512 px, §11.7;
   closed 12-06: removed).
   - Four outputs: `coronal_hole`, `coronal_hole_nssc`, `active_region`, `filament`.
     It uses the same per-output loss masks as the two-output model (§8.3, §9.2).
   - Done 12-03: a per-output selection score; `magfilo_v2`; leakage check over all three
     caches (§7.7); a smoke run.
   - Result: CH outputs equal the specialists and AR equals the CH+AR model, but filaments
     trail the 512 px specialists by 0.057 tolerant F1.
   - Done 12-04 (§11.8):
     - equal output weights recover about 30% of the filament gap (0.566 ± 0.008), at
       −0.007 NSSC CH;
     - tolerant Dice gives the specialist 0.644 ± 0.007, but 15% thinner filaments;
     - clDice is worse;
     - ResNet-34 stays as the encoder (EfficientNetV2-S equal, ConvNeXt-Tiny worse).
   - Checked 12-06 (§12.2 follow-up): filaments were added to cut false CH detections on
     filament channels.
     - Joint SCSS+NSSC training already cut those by about 80%; adding filaments did not cut
       them further.
     - A filament veto lowers CH IoU.
     - For CH accuracy, more filament work is not needed. It is worth doing only if filaments
       are a product in their own right.
     - A direct fix would need a cross-task label ("filament, therefore not CH" on MAGFiLO
       frames) or HMI input.
   - Closed 12-06: the filament work was removed (code and run records at 640dbc0; raw
     MAGFiLO and GONG data kept). The next steps it had (the general model with equal weights
     and tolerant Dice; a Dice + tolerant Dice mix; five seeds at 1024 px) are dropped. If the
     remaining false CH on filament channels matters, HMI input (item 2) is the direct route.
6. **Seeds and ensembles.**
   - Done for the CH label-set comparison: five seeds per arm (§11.6).
   - Next: a five-seed ensemble of the two-output model (averaged probabilities), scored with
     `cross_evaluate.py`, and used for the daily sweep.
   - Regenerate the multi-year CH products from it: Cycles, Tracks/Wings, the §12.5
     solar-cycle check, and Rotation. The current ones come from an SCSS-only single seed that
     is unreliable at solar minimum.
   - The CH/AR configuration sweep still has one seed per configuration.
7. **Finish the data fixes:**
   - ~~rescale `magfilo_v1`~~ (done 12-03: `magfilo_v2`);
   - regenerate 2010 predictions and the art spanning 2010;
   - ~~retrain the NSSC specialists on `nssc_v2`~~ (done 12-02: `nssc_ch_v2_s42..46`, §11.6);
   - recover the 195 unused 13 UT NSSC masks (about 5% more data).
8. **The 8-bit floor:** move minimum-year inputs to full-range data, e.g. the JSOC synoptic
   level-1.5 used by the art; or validate the domain shift.
9. **Tracking** (built 12-07, §13.2). Open: separate formation from the model's view per
   hole (a contrast-matched comparison, or the model's own probability on neighbouring days);
   link a hole's returns across rotations; an external check against DETACH (Zenodo
   20461459, masks unverified; the user would download); the `howard` rotation option is
   implemented but unmeasured. The measurements that shaped the design, on the stored daily
   predictions (2024 unless noted):
   - **Matching is all-or-nothing.** After rigid rotation, 81% of holes overlap yesterday's at
     a median of 0.91 of the smaller area; the rest overlap nothing. The match rate is flat
     for thresholds 0.1–0.5.
   - **First seen ≠ formed.**
     - East-limb births last: 97% are seen on ≥ 3 days.
     - Of on-disk births, 35% are gone the next day (56% under 2,000 MSH). Yesterday's
       probability where they appear is ~0, so a lower continuation threshold wouldn't help.
     - West-limb births are artefacts.
   - **Merges and splits:** 0.03 per day in 2024, but 0.19 per day in 2019, with holes
     joining and separating repeatedly. Grouping by proximity barely helps, so identity
     must survive merges.
   - **Dates:** 3,738 of 5,948 sample times fall on the previous UT day, so IDs must use
     `requested_date`.
   - **Flaws found in `Detection.holes()`:** its 1/max(μ, 0.1) area let limb slivers pass
     `min_area`, and its plain lat/lon mean failed for polar caps. Fixed: it now shares the
     tracker's hole definition.

   Earlier ideas (12-01 discussion): video-native segmentation or learned tracking of
   individual holes through time; convex-hull or proximity merging for fragmenting holes.
10. **A query interface** (12-01 discussion): e.g. "dates when new coronal holes formed in the
   southern hemisphere", built on the daily predictions and tracks.
11. **The feature atlas and inference app** (original goal 2). The inference API exists
    (§13.1), and so does the live site (§13.3).
    - Done 12-07: release `model-v1` published; the container built and running on the
      workstation; live fetching works (first pass, §13.3).
    - Still to do:
      - run the hourly replay and decide whether hourly flicker needs provisional births;
      - check the outline alignment in a browser;
      - add a LICENSE file (`pyproject.toml` says MIT; the repository has no licence file);
      - publish the package (PyPI);
      - build the atlas.
12. **Engineering:**
    - cut the CPU cost of a training sample (§9.4), roughly 54 → 20 ms:
      - cache the 512 px normalised inputs, since the lookup table and resize are
        deterministic;
      - build μ and the availability planes on the GPU;
      - send targets and masks as uint8.

      Then about 8–10 workers would keep the GPU busy, instead of about 24;
    - finish the paused cleanup;
    - ingest unit tests;
    - commit the untracked builders;
    - make `diagnose_runs.py` stop overwriting cross-run tables.
13. **Art:**
    - fix the rotation-film pointing jerks;
    - update the Agreement brief's numbers;
    - Potential at print density.

### 17.1 Toward publication (assessment, 12-07)

**Decision (12-07): no paper is planned.** The project is written up as coursework. This
section stays as its limitations and future work. Before quoting a number, check it against
§18.

**What the work contributes.** No new solar physics. Findings about labels and methods:
- **The labels.** Most of the disagreement between SCSS-Net and NSSC looks like inconsistency
  within each label set, and that is probably the ~0.65 ceiling (§12.7). As far as is known,
  this hasn't been published for these two training sets.
- **One output per convention** matches each specialist, varies less by seed, and holds up
  outside 2012–15 (§11.6). It applies a known idea, one output per annotator (Guan et al.
  2018); it isn't a new method.
- **A caution about quicklook data from a narrow window:** SCSS-only models score 0.22–0.60
  on 2019 depending only on the seed (§11.6).
- **Tracking:** 91% of on-disk "appearances" are east of the central meridian, so detections
  can't be read as formation without correcting for where the model can see (§13.2).

**Not new.**
- Filament channels imitating coronal holes in EUV: Reiss et al. 2015 separate them using
  features that include HMI statistics, and CATCH screens candidates by flux balance.
- The solar-cycle reproduction is qualitative (§12.5).
- Daily automated hole maps across cycle 24 exist: SPoCA in HEK, and CHRONNOS (check its
  coverage before citing).

What is distinctive is having both conventions side by side, with track IDs and a live feed.

**What a journal paper needs,** by value for effort:
1. Tag the 55 unlabelled and 16 missed objects (§11.2; about 2 hours).
2. A head-to-head with SCSS-Net, its architecture retrained on these splits (§11.1).
3. A third reference: CHASM-SWPC, which covers 2019, or the Reiss et al. 2024 benchmark
   (too small to train on, the right size to evaluate on).
4. A physical test that doesn't depend on a convention: coronal-hole area in a strip around
   the central meridian against solar-wind speed at L1 3–4 days later (OMNI). The test is
   standard, so there are published values to compare with.
5. Quicklook against science-grade inputs: train on JSOC level-1.5 synoptic frames for the
   same days, or argue for quicklook as the operational choice and measure what it costs.
6. Regenerate or drop the SCSS-only products (§17 item 6); tie runs to commits (§15).

**Venues.**
- **IEEE VIS Arts Program (VISAP):** the closest to ready. Art that found faults in the
  pipeline (§14.4), and a film of two conventions disagreeing (§14.3).
- **A workshop paper or research note** (NeurIPS ML4PS, RNAAS): the label result with five
  seeds.
- **A journal** (Solar Physics, Space Weather, JSWSC): after items 2–5, in practice with a
  co-author who works on coronal holes.
- **JOSS**, for the package: after a LICENSE file, documentation and a statement of need.

**Conditions for any of them.**
- **Disclose AI assistance.** Much of the code, the analyses and these notes came out of
  sessions with an AI assistant, and so did most of the errors in §18.
- **Take every number and figure from stored outputs, by script, not from these notes.**
  For example, a `scripts/paper_numbers.py` that reads `cross_eval_v4_seeds.seeds.json`,
  `runs/<run>/metrics.json` and `outputs/diagnostics/test/<run>/diagnostics.json`, and writes
  the numbers the paper uses (as LaTeX macros if the paper is in LaTeX). Where a number has
  no file behind it, re-run the analysis or drop the number.

---

## 18. Errata: notes and files that disagree

Check these before copying numbers from the existing notes into the report. Better, take
numbers from the stored outputs (§17.1). The status of each row is under the table.

| # | Where | Says | Actually |
|---|---|---|---|
| 1 | `TrainingStatus.md` §2 | "The test set is 8 two-month blocks" | **4 two-month blocks = 8 months** (34 weeks for CH, 36 for AR) |
| 2 | `TrainingStatus.md` §1, §3.2 | "Every run used seed 42" | True of the ten runs at 11-20; later runs use seeds 43/44 |
| 3 | `TrainingStatus.md` §4.3 | "P(CH) mean" | Median of per-object means (mean of means 0.81 / 0.81 / 0.01) |
| 4 | `outputs/diagnostics/test/summary.csv`, `pairwise.csv`, two figures | CH/AR tables behind TrainingStatus §3 | **Overwritten** on 11-22 by a filament-only `diagnose_runs.py` run (`pairwise.csv` is empty; `band_iou_vs_tau.png` and `surface_dice_vs_tau.png` are empty axes). Per-run `diagnostics.json` files are intact and reproduce every TrainingStatus number |
| 5 | `GeneralNotes.md` 11-22 overlap table | Columns read as like-for-like | "touch" is by count; "share of their area" is the area of touching detections; "within 6 px" in the notes is area-weighted (by count it is 4.8% / 25.0%) |
| 6 | `GeneralNotes.md` 11-30 | heads NSSC output vs NSSC specialists, intervals "−0.002 to +0.011" | Correct range, but `heads_s43 − nssc_ch_s42` (+0.011) excludes 0. Within seed noise |
| 7 | 11-29 check (memory, session) | NSSC vs model 0.536 | Ad-hoc script, not saved. Reproducible value on the same 62 days: **0.542** (cross-eval v3, notebook) |
| 8 | `notebooks/training_walkthrough.ipynb` | Loss is soft Dice | Dice semimetric (DML1) since 11-22; identical for 0/1 targets |
| 9 | `notebooks/ch_model_comparison.ipynb` | 2010 is an exception (0.36 vs 0.55) | Run on `nssc_v1`; mostly the input bug. With fixed inputs 0.505 vs 0.522 |
| 10 | `README.md` | Label-offset correction "off by default" | Off in the code default; **on** in `configs/preprocess.yaml` (−10, +5) and in `scss_net_v2` |
| 11 | `preprocessing/samples.py` docstring | "156 pairs, almost all within 1 s" | 185 merged pairs, 3.5–31.5 s apart |
| 12 | `intensity.py` docstring / GeneralNotes | 1,365 early files | 1,361 early-scaled frames in `daily_v2`, plus 7 `unknown_byte_scaling` |
| 13 | `nssc_cache.py` docstring | Masks "May 2010 – May 2024" | Right for the archive (3,824 masks, 2010-05-13 to 2024-05-31), but the first mask matched to a frame is 2010-08-01's; the "2018: 1 train" entry is a 2019-01-01 mask on a 2018-12-31 frame |
| 14 | `daily_v2` / `nssc_v2` `preprocess_config.json` | `exclude_flags` without `unknown_byte_scaling` | It was applied; the metadata is stale |
| 15 | Tracks run metadata | "SolarSight archive 2012-2015" | Parameters come from the daily tracks; check before citing a run as the 2012–15 version |
| 16 | `README.md` roadmap | Visualisations unchecked | Explainer, network diagram and many art pieces exist; the atlas does not |
| 17 | `scripts/compare_runs.py` | — | Handles CH/AR only; would fail on filament or `coronal_hole_nssc` runs |
| 18 | `GeneralNotes.md` 11-30; §11.4–11.5 (two seeds per arm) | Two-output SCSS output vs SCSS specialist −0.017 to +0.004; cross-convention gain +0.02 to +0.04; shared costs 0.01–0.03 | Five seeds (§11.6): +0.004 [−0.014, +0.021]; +0.058; 0.016 / 0.009 against the two-output model. The two original SCSS seeds were the best two of five |
| 19 | Session of 11-29 (memory) | NSSC labels are "SWPC lineage" | Drawn by SEPC forecasters: independent of SPoCA, and only partly of SWPC (cross-checked against SWPC maps) |
| 20 | §13.3 draft (12-07) | Every archive frame has CROTA2 = 0 | 50 channel frames on 10 days are rolled about 180°, and about 3,900 by 0.01–0.5° |

**Status (12-07).**
- **Corrected at the source**, with a dated note where the source is a journal or a
  notebook's results: rows 1–3, 5–13, 16 and 18. Rows 19 and 20 were corrected when found.
- **Row 17:** `compare_runs.py` crashed on the current `runs/` directory. It now handles the
  NSSC output and says that each run's test column is on its own labels.
- **Still open:**
  - row 4, the overwritten tables: a `diagnose_runs.py` re-run, and the script still
    overwrites them (§17 item 12);
  - row 14, the caches' metadata;
  - row 15, the art run's metadata.

---

## 19. Key numbers

| Quantity | Value |
|---|---|
| SCSS-Net annotations | 1,070 files → 1,053 valid (528 AR, 525 CH) |
| SCSS training cache | 868 samples, 6,021 frames; train/val/test 519/133/147; CH test 90 images, AR test 98 |
| MAGFiLO | 958 GONG frames, 10,244 filaments; cache 939 obs, train/val/test 507/147/177 |
| NSSC | 3,824 masks → 3,581 usable days; train/val/test 2,216/604/485 |
| Daily sweep | 5,948 days, 41,591 frames, 2010-06-02 → 2026-11-21 |
| Model | U-Net, ResNet-34, 15 inputs, 24.47 M parameters |
| Training | 512 px, batch 16, AdamW 1e-3 (filament 5e-4 + clip), on one RTX A6000 |
| Training time per run (§9.6) | SCSS CH/AR 17–35 min; 1024 px 1.2 h; filament 0.4–2.3 h; NSSC 1.0–1.9 h; combined 1.3–3.1 h |
| Training time, all 51 runs | 60.6 h of epochs + 1.4 h final evaluation, on 27.4 h of workstation time |
| CH test IoU (SCSS labels) | 0.65–0.67, CI ±0.05; reference 0.663 [0.61, 0.71] |
| AR test IoU | 0.67–0.69; reference 0.678 [0.66, 0.70] |
| CH IoU ignoring ±24″ edge band | 0.75 |
| Share of CH error that is whole unlabelled objects | 23% |
| Filament tolerant F1 | 0.607 ± 0.010 (512), 0.640 ± 0.002 (1024); human 0.81 |
| SCSS vs NSSC label agreement | IoU 0.52 (62 days) |
| SCSS model vs NSSC labels (same days) | 0.54 |
| Specialist advantage on own labels (5 seeds) | +0.046 on SCSS labels; +0.100 on NSSC labels (+0.087 within 2012–15) |
| Two-output combined model (5 seeds) | SCSS output 0.654 ± 0.004, NSSC output 0.659 ± 0.003; specialists 0.651 ± 0.014 / 0.660 ± 0.003 |
| Cross-convention gain of its SCSS output | +0.058 on NSSC labels (+0.033 within 2012–15) |
| Shared output's cost vs two-output | 0.016 (SCSS labels), 0.009 (NSSC labels) |
| General CH/AR/filament model (5 seeds) | CH 0.658 ± 0.007 (SCSS), 0.660 ± 0.002 (NSSC); AR 0.677 ± 0.004; filament tolerant F1 0.550 ± 0.005 (specialists 0.607 ± 0.010) |
| Loss share per output in the general model | NSSC CH 66%, filament 15%, SCSS CH 10%, AR 9% |
| General model, equal output weights (2 seeds) | filament 0.566 ± 0.008; NSSC CH 0.653 ± 0.003 (−0.007); SCSS CH 0.668; AR 0.676 |
| Filament specialist, tolerant Dice (3 seeds) | tolerant F1 0.644 ± 0.007 (Dice 0.607 ± 0.010); IoU 0.304 (0.329); area ratio 0.85 (1.01) |
| Filament specialist, clDice / ConvNeXt-T / EffNetV2-S | 0.588 ± 0.002 / 0.552 ± 0.004 / 0.606 ± 0.015 |
| SCSS-only model on 2019 NSSC labels | 0.22–0.60 across 5 seeds (SD 0.007 within 2012–15) |
| Disputed CH area touching filaments | 25%; flux balance median 0.14 vs 0.41 labelled |
| Literature inter-method CH agreement | IoU 0.43–0.63 |
| Coronal-hole tracks, 2010–2026 | 3,342 hole tracks (40% transient), 8 polar caps; full passages seen 11 days (median) |
| Where holes appear / disappear on the disk | 91% east of the CM / 83% west: mostly the model's view, not formation |
| Live site seed catalogue | 5,925 tracked runs (23 unusable), 24,191 objects with outlines, 49 MB, built in 18 min; tables equal the parquet catalogue; API queries 9–83 ms |
| Model file | `solarsight-coronal-holes-v1.pt`, 98.1 MB, SHA-256 7d992b5e…bda9c30 (byte-stable re-export) |
| Live site, first pass (12-07) | 12 daily backfill frames tracked, ~6 s each including the Helioviewer fetch; 2–6 holes per frame (archive's previous 90 days: 1–7, mean 3.9) |

---

## 20. References

**From the project notes (already checked against primary sources there)**
- Mackovjak, Š., Harman, M., Maslej-Krešňáková, V., Butka, P. 2021, *SCSS-Net: solar corona
  structures segmentation by deep learning*, MNRAS 508(3), 3111–3124. doi:10.1093/mnras/stab2536
- Ahmadzadeh, A. et al. 2024, *MAGFiLO*, Scientific Data 11, 1031.
  doi:10.1038/s41597-024-03876-y; data doi:10.7910/DVN/J6JNVK
- Li et al. 2026, NSSC solar situation-awareness and flare-forecasting dataset, Scientific Data
  13, 1645. doi:10.1038/s41597-026-08005-5; data doi:10.57760/sciencedb.space.03541
- Jarolim, R. et al. 2021, CHRONNOS, A&A 652, A13. arXiv:2104.14313
- Verbeeck, C. et al. 2014, SPoCA, A&A 561, A29. arXiv:1208.1483
- Reiss, M. A. et al. 2021, ApJ 913, 28 (nine CH methods). arXiv:2103.14403
- Reiss, M. A. et al. 2015, JSWSC (CH candidate classification). arXiv:1506.06623
- Reiss, M. A. et al. 2024, ApJS 271, 6 (CH benchmark)
- Heinemann, S. G. et al. 2019, CATCH, Sol. Phys. 294, 144. arXiv:1907.01990
- Hofmeister, S. J. et al. 2017, ApJ 835, 268 (CH magnetic properties)
- Lowder, C. et al. 2014 (CH skewness; not transferable to HMI resolution)
- Illarionov, E. A. & Tlatov, A. G. 2018, MNRAS. doi:10.1093/mnras/sty2628
- Beck, J. et al. 2025, CHASM-SWPC, arXiv:2511.14044
- Howard, R. F., Harvey, J. W., Forgach, S. 1990 (differential rotation, synodic)
- Heinzel, P. et al. 2003; Schwartz, P. et al. 2006 (filaments in EUV)
- Scholl, I. F. & Habbal, S. R. 2008, Sol. Phys. 248, 425 (EUV filament detection)
- Labrosse, N. et al. 2010 (filament lifetimes)
- Johannesson, A. & Zirin, H. 1996 (H-alpha limb height)
- Wang, Z. et al. 2023, *Dice Semimetric Losses*, MICCAI
- Mnih, V. & Hinton, G. 2010, ECCV (relaxed precision/recall)
- Nikolov, S. et al. 2021, surface Dice. arXiv:1809.04430
- Cheng, B. et al. 2021, *Boundary IoU*, CVPR. arXiv:2103.16562
- Heller, N. et al. 2018, *Imperfect segmentation labels*. arXiv:1806.04618
- Karimi, D. et al. 2020, *Deep learning with noisy labels*, MedIA 65, 101759. arXiv:1912.02911
- Northcutt, C. et al. 2021, *Pervasive label errors in test sets*. arXiv:2103.14749
- AIA02840 Rev. K, *AIA FITS keyword document*, Appendix 3 (QUALITY bits), `docs/`

**Standard citations not in the notes (verify before citing)**
- Ronneberger, O., Fischer, P., Brox, T. 2015, *U-Net*, MICCAI.
- He, K., Zhang, X., Ren, S., Sun, J. 2016, *Deep Residual Learning*, CVPR.
- Loshchilov, I. & Hutter, F. 2019, *Decoupled Weight Decay Regularization* (AdamW), ICLR.
- Iakubovskii, P., *segmentation-models-pytorch* (software).
- Pesnell, W. D. et al. 2012, SDO, Sol. Phys. 275, 3.
- Lemen, J. R. et al. 2012, AIA, Sol. Phys. 275, 17.
- Scherrer, P. H. et al. 2012, HMI, Sol. Phys. 275, 207.
- Harvey, J. W. et al. 1996, GONG, Science 272, 1284.
- The SunPy Community 2020, ApJ 890, 68; Barnes, W. et al. 2020, aiapy, JOSS.
- Helioviewer project (helioviewer.org), API v2.
- Shit, S. et al. 2021, *clDice: a novel topology-preserving loss function for tubular
  structure segmentation*, CVPR (§9.1, §11.8).
- Liu, Z. et al. 2022, *A ConvNet for the 2020s* (ConvNeXt), CVPR.
- Tan, M. & Le, Q. 2021, *EfficientNetV2: Smaller Models and Faster Training*, ICML.
- Xie, E. et al. 2021, *SegFormer* (MiT encoders), NeurIPS.
- Isensee, F. et al. 2024, *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical
  Image Segmentation*, MICCAI (residual-encoder U-Nets against newer architectures).
- Guan, M. Y., Gulshan, V., Dai, A. M., Hinton, G. E. 2018, *Who Said What: Modeling
  Individual Labelers Improves Classification*, AAAI. One output per annotator: the closest
  ML precedent for the two-output model (§11.5).

---

## 21. Glossary

| Term | Meaning |
|---|---|
| AIA | Atmospheric Imaging Assembly on SDO; 4096² full-disk images in 7 EUV channels at 12 s cadence |
| B0 | Heliographic latitude of disk centre seen from Earth; varies ±7.25° over the year |
| Carrington rotation (CR) | Numbered ~27.3-day synodic rotation of the Sun |
| CH / AR / filament | See §4 |
| Filament channel | Broad dark lane in EUV around a filament, on a polarity inversion line; magnetically balanced |
| DN/s | Detector counts per second |
| Level 1.0 / 1.5 | AIA processing levels; 1.5 is re-centred, rotated to north and rescaled to 0.6″/px |
| Helioviewer JP2 | 8-bit JPEG2000 quicklook images with an embedded FITS header |
| μ | cos(angle between line of sight and surface normal); 1 at disk centre, 0 at the limb |
| R☉ | Solar radius (~960″ seen from Earth) |
| IoU / Dice | Overlap scores (§10.2) |
| Tolerant F1 | F1 where a pixel counts if the other mask is within τ pixels |
| Band IoU / surface Dice / HD95 | Boundary diagnostics (§10.5) |
| Flux balance R | \|Σ B_r A\| / Σ \|B_r\| A; ~0 balanced, ~1 unipolar |
| Buffer | Training samples within 7 days of a held-out block, set aside |
| Heads / shared | Combined model with one output per label set / one shared output |
| SPoCA | Spatial Possibilistic Clustering Algorithm (automated CH/AR detection; SCSS-Net's label source) |

---

## 22. Appendix: where things live

| What | Path |
|---|---|
| Work log and design decisions | `notes/GeneralNotes.md` |
| CH/AR diagnosis | `notes/TrainingStatus.md` |
| Dataset survey | `notes/CandidateDatasets.md` |
| Paused cleanup | `notes/CleanupCheckpoint.md` |
| Configs | `configs/` (`preprocess.yaml`, `data*.yaml`, `model_unet.yaml`, `train*.yaml`, `*_cache.yaml`) |
| Ingest, fetch, frame store, dataset | `src/solarsight/data/` |
| Registration, intensity, labels, QC, splits, caches | `src/solarsight/preprocessing/` |
| Model | `src/solarsight/models/unet.py` |
| Loss, metrics, trainer | `src/solarsight/training/` |
| Evaluation, diagnostics, prediction | `src/solarsight/analysis/` |
| Entry points | `scripts/` (`train.py`, `preprocess_scss_net.py`, `build_*_cache.py`, `daily_inference.py`, `cross_evaluate.py`, `compare_seeds.py`, `diagnose_runs.py`, `check_*.py` incl. `check_temporal_context.py`, `profile_data_loading.py`, `rescale_daily_cache.py`) |
| Public API, model file export, example | `src/solarsight/inference.py`, `scripts/export_model.py`, `examples/coronal_holes.py`; model files in `~/.cache/solarsight/models/` |
| Coronal-hole tracking | `src/solarsight/tracking/`, `scripts/track_holes.py`, `scripts/track_report.py`, `tests/test_tracking.py`; archive catalogue and report (review sheets CR 2286–2298, strips, figures) in `outputs/tracks/scss_nssc_heads_s42/` (git-ignored) |
| Live site | `src/solarsight/service/` (ingest, API, page), `src/solarsight/tracking/database.py` and `outlines.py`, `scripts/build_site_db.py`, `deploy/` (Dockerfile, compose, README), `tests/test_tracking_db.py`, `tests/test_service.py`; seed catalogue `outputs/service/solarsight-seed.sqlite`, model file `outputs/models/` (both git-ignored) |
| Runs | `runs/<name>/` |
| Evaluation outputs | `outputs/diagnostics/test/<run>/`, `outputs/cross_eval/`, `outputs/resolution_comparison/`, `outputs/analysis/` |
| Explainer and diagram | `outputs/unet_explainer/`, `outputs/network/` |
| Notebooks | `notebooks/` (exploration, preprocessing and training walkthroughs, `ch_model_comparison.ipynb`, `two_output_model_demo.ipynb`) |
| Caches | `data/processed/{scss_net_v2, daily_v2, nssc_v2}` |
| Art | `art/<piece>/` (brief, journal, statement, code); renders in `outputs/art/`; archive on Ceph `art_archive/` |
| Bulk raw data | `/mnt/ceph/users/kmclennan/solarsight/raw/` |
| Removed filament work (2026-12-06) | git history at 640dbc0: `src/solarsight/data/{magfilo, gong, label_frames, label_alignment}.py`, `src/solarsight/models/filaments.py`, `src/solarsight/preprocessing/filament_cache.py`; scripts `build_filament_cache`, `convert_magfilo`, `fetch_magfilo*`, `measure_magfilo_alignment`, `check_filament_pseudolabels`, `probe_filament_model`, `check_filament_ch_overlap`, `check_ch_filament_confusion`, `check_disputed_ch_magnetic`; `configs/*filament*`, `configs/{data,train}_general.yaml`; `data/splits/magfilo_v*.json`; the two MAGFiLO notebooks; `runs/filament_*`, `runs/general_*` (config, history, metrics). Raw data kept locally: `data/sources/magfilo/`, `data/raw/gong/` |
