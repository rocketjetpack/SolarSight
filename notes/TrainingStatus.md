# Training status: where the U-Net stands and what limits it

*Written 2026-11-20 from the ten runs in `runs/` and the diagnostics in
`outputs/diagnostics/test/` (produced by `scripts/diagnose_runs.py`). The literature numbers
come from the papers listed at the end.*

## 1. Bottom line

- **The models have reached the ceiling of what can be measured against these labels. They have
  not reached the ceiling of the model.** All ten runs score test IoU 0.65–0.66 on coronal holes
  (CH) and 0.67–0.69 on active regions (AR). The settings varied were encoder (ResNet-34 or
  ResNet-50), initialisation (ImageNet or scratch), resolution (512 or 1024 px) and input channels
  (1, 2 or 7). Once runs are compared on the same test images, no CH difference between any two
  runs is statistically distinguishable from zero. For AR, only one run is reliably worse: 1024 px
  at batch 8, by about 0.02. More architecture or hyperparameter sweeps will not move these numbers.
- **The residual disagreement is mostly about definitions, not pixel precision.** For the reference
  run (`unet_7ch_scratch`), at a ±9.6″ (2 px) tolerance:
  - About 39% of CH error pixels lie in the boundary band.
  - About 30% are whole objects one side has and the other doesn't.
  - The other 31% are larger shape differences.

  Ignoring a ±24″ band around every label edge raises CH IoU only from 0.66 to 0.75.
- **The labels are internally inconsistent in a way the model is not.**
  - Unlabelled CH detections are nearly as dark in 193 Å as labelled CHs (median z −1.38 vs −1.51),
    and the model is confident about them.
  - The labelled CHs the model rejects are distinctly fainter (z −1.12).
  - Half the unlabelled detections come from one test block, May–June 2015. There, the model
    finds about 4 CHs per image and the labels contain about 2.8.

  This fits your impression: the model applies one consistent rule, the annotators did not.
- **That does not show the model is right.** A dark lane in 193 Å can be a coronal hole or a
  filament channel, and nothing in the current inputs separates the two. Some of the largest
  unlabelled CH detections are long, narrow channels next to filaments visible in 304 Å.
  Settling it needs an independent reference (§5.1) and magnetic information (§5.2). Until then,
  "the model is better than the labels" is a hypothesis, not a result.
- **Compared with the literature, these numbers are normal, not low.** Independent CH detection
  methods agree with each other at IoU 0.43–0.63 (§3.3). CHRONNOS, a closely comparable
  multi-channel network, scores IoU 0.63 against independent manual labels.

## 2. How to read the metrics

All metrics compare the thresholded probability map with the rasterised SCSS-Net polygons, inside
the loss mask: on the disk, feature labelled in that sample, no CH/AR overlap.

| Metric | Formula | What it tells you | This project (CH / AR, test) |
|---|---|---|---|
| **IoU** (Jaccard) | TP / (TP + FP + FN) | Overlap ÷ union. Harsh: a prediction that is right but 20% too large in radius scores about 0.69. | 0.66 / 0.68 |
| **Dice** (F1) | 2TP / (2TP + FP + FN) | Same information as IoU, on a gentler scale: Dice = 2·IoU / (1 + IoU). | 0.78 / 0.80 |
| **Precision** | TP / (TP + FP) | Fraction of what the model painted that is labelled. | 0.79 / 0.80 |
| **Recall** | TP / (TP + FN) | Fraction of the labelled area the model painted. | 0.82 / 0.81 |
| **Area ratio** | (TP + FP) / (TP + FN) | Painted ÷ labelled area. 1.0 means no systematic over- or under-painting. | 1.04 / 0.98 |

Points that are easy to get wrong:

- **Mean per-image vs pooled.** The headline `iou` averages each image's IoU, so a day with one
  small CH weighs as much as a day with a giant one. `iou_pooled` sums pixels first. Small features
  score worst (`figures/iou_vs_label_area.png`), so the per-image mean is the stricter of the two.
- **Boundaries dominate IoU for small objects.** For a circle of radius R, an outline that is off
  by δ gives IoU ≈ 1 − 2δ/R. A 50″-radius CH with a 5″ (1 px) disagreement all round loses 0.17.
  The labels' own outlines are smoothed polygons, uncertain by more than that.
- **The loss is not a quality score.** BCE + (1 − Dice) on augmented training batches tells you
  whether optimisation is working. Its value isn't comparable between runs with different feature
  sets or channels, because the masks and the class balance differ. Its floor is set by how
  consistent the labels are. Training loss kept falling in every run while validation IoU stayed
  flat: the network was memorising training-label quirks, not learning more about the Sun.
- **Validation scores are optimistic.** `best.pt` is the maximum of a noisy series. On the
  plateau, per-feature validation IoU varies by a standard deviation of 0.002–0.027 from epoch to
  epoch; typically about 0.005–0.01. Its validation score is therefore inflated by 0.003–0.012
  (`selection_optimism` in `summary.csv`). Report test.
- **Uncertainty is larger than it looks.** The test set is 4 two-month blocks (8 months), roughly 34
  independent weeks. Consecutive days show the same features, so the confidence intervals here resample weeks,
  not images. The 95% interval on CH test IoU is about ±0.05 (0.61–0.71 for the reference run). For
  AR it is about ±0.02. Year-to-year numbers in `metrics.json` rest on about 20 CH images each and
  shouldn't be over-read.
- **New in the diagnostics:**
  - *band IoU@τ*: IoU with pixels within τ of the label edge removed.
  - *surface Dice@τ*: fraction of both outlines within τ of the other.
  - *boundary IoU@τ*: IoU of the τ-wide inner rims only; strict, and low for everyone.
  - *object recall/precision*: connected components matched by any overlap.

## 3. Where the runs stand

### 3.1 Scores (test split, validation-chosen thresholds, 95% week-cluster bootstrap CI)

| Run | CH IoU [CI] | AR IoU [CI] | CH band IoU ±9.6″ | AR band IoU ±9.6″ |
|---|---|---|---|---|
| `unet_7ch_scratch` (r34, scratch, 7 ch) | 0.663 [0.61, 0.71] | 0.678 [0.66, 0.70] | 0.733 | 0.756 |
| `unet_7ch_r50` (r50, ImageNet) | 0.651 [0.59, 0.70] | 0.681 [0.66, 0.70] | 0.723 | 0.756 |
| `unet_7ch_1024_b16` (1024 px) | 0.656 [0.59, 0.71] | 0.689 [0.67, 0.70] | 0.728 | 0.767 |
| `unet_7ch_1024` (1024 px, batch 8) | 0.648 [0.58, 0.70] | 0.669 [0.65, 0.69] | 0.716 | 0.744 |
| `all7_ch` / `all7_ar` (single feature) | 0.657 [0.60, 0.70] | 0.690 [0.67, 0.71] | 0.722 | 0.770 |
| `pair_ch_193_211` / `pair_ar_171_193` | 0.663 [0.60, 0.71] | 0.692 [0.68, 0.71] | 0.739 | 0.769 |
| `scssnet_ch_193` / `scssnet_ar_171` (1 ch) | 0.646 [0.59, 0.70] | 0.692 [0.67, 0.71] | 0.713 | 0.768 |

Full table: `outputs/diagnostics/test/summary.csv`. Forest plot: `figures/iou_intervals.png`.

⚠ *Correction (12-07):* a filament-only `diagnose_runs.py` run on 11-22 overwrote `summary.csv`
and `pairwise.csv` (now empty) and two figures. Every number in §3 is still reproduced by each
run's own `outputs/diagnostics/test/<run>/diagnostics.json` (ProjectReport §18, row 4).

### 3.2 Are any runs different? (paired comparisons, `pairwise.csv`)

Pairing on the same test images removes most of the image-to-image variance.

- **CH:** all 21 pairwise differences have 95% intervals that include 0. The largest gap,
  `unet_7ch_scratch` vs `scssnet_ch_193`, is +0.018 [−0.005, +0.041]. Extra channels *may* help CH
  by about 0.01–0.02, but this test set can't confirm it.
- **AR:** `unet_7ch_1024` (batch 8) is reliably about 0.02 below the others. A few other pairs
  barely exclude zero: `unet_7ch_1024_b16` beats `unet_7ch_scratch` by +0.012 [+0.001, +0.026],
  and the AR-only 171 Å model beats it by +0.015 [0.000, +0.031]. Those gaps are smaller than the
  plateau noise of a single run, so don't act on them without seed repeats. The single-channel
  171 Å model is as good as the 7-channel models. That is
  expected: the AR labels were drawn on 171 Å, and the model reproduces what the annotators saw.
- **Not measured here:** seed-to-seed variation; every run above used seed 42. *(12-07: measured
  later for coronal holes, five seeds per arm, ProjectReport §11.6. Seed SD on SCSS labels is up
  to 0.014, the size of the differences above.)*

### 3.3 Context from the literature

| Comparison | IoU | Source |
|---|---|---|
| SPoCA CH maps vs Region Growth (two algorithms) | 0.43 | Mackovjak+ 2021 |
| SPoCA-CH maps vs manual CATCH | 0.61 | Jarolim+ 2021 |
| CHRONNOS (CNN, 7 AIA ch + HMI) vs manual CATCH | 0.63 | Jarolim+ 2021 |
| SCSS-Net, held-out 2017, SPoCA-trained, vs SPoCA | 0.57 | Mackovjak+ 2021 |
| SCSS-Net validation on custom labels (rotated copies of the same days in train and val) | 0.74 | Mackovjak+ 2021 |
| CHRONNOS trained on SWPC-derived vs SPoCA labels, vs SWPC reference | 0.57 vs 0.48 | Beck+ 2025 (preprint) |
| **This project, CH, time-separated test vs custom labels** | **0.65–0.66** | |
| SCSS-Net, held-out 2016, AR vs SPoCA | 0.51 | Mackovjak+ 2021 |
| **This project, AR, time-separated test vs custom labels** | **0.67–0.69** | |

- **The comparisons are rough.** Label sources, resolution and splits all differ.
- **What they do show:** two reasonable references for the same CH typically agree at IoU 0.4–0.6.
  A single area can vary 4.5× across nine methods (Reiss+ 2021).
- **Implication:** against any single reference, an IoU in the mid-0.6s is about what a good model
  achieves. Pushing it to 0.8 would mostly mean fitting that one annotator's habits more closely.

## 4. What the diagnostics show

All numbers below are for `unet_7ch_scratch` on the test split unless stated. Other runs look the
same (`figures/error_decomposition.png`).

### 4.1 Boundary disagreement is real but is not the main story

- **Tolerance curves:** band-ignored IoU rises steadily with tolerance and then saturates
  (`figures/band_iou_vs_tau.png`):

  | Feature | τ = 0 | τ = 4.8″ | τ = 9.6″ | τ = 24″ |
  |---|---|---|---|---|
  | CH | 0.66 | 0.71 | 0.73 | 0.75 |
  | AR | 0.68 | 0.73 | 0.76 | 0.81 |

  The first few pixels matter most, consistent with smoothed polygon outlines. Beyond about 10″
  there is little to gain.
- **Surface Dice:** about 0.50 of both outlines lie within 9.6″ of each other, and about 0.77 within
  24″.
- **HD95:** the 95th-percentile outline distance has a median of about 150″ (CH) and 80″ (AR) per
  image. Somewhere on most images, the two outlines are 15–30 px apart. That is a difference of
  extent, not of tracing.

### 4.2 The error budget (share of all FP + FN pixels at τ = 9.6″)

| | CH | AR |
|---|---|---|
| FP, whole unlabelled objects | 23% | 8% |
| FP, within 9.6″ of a label edge | 15% | 17% |
| FP, other (attached extensions farther out) | 18% | 25% |
| FN, whole missed labelled objects | 7% | 8% |
| FN, within 9.6″ of a label edge | 24% | 25% |
| FN, other (parts of labelled objects left out) | 14% | 17% |

For CH, the single largest category is whole features the model finds and the labels don't.
These make up 23% of error pixels, although they are only 8.5% of the predicted area. They are
compact, separate objects, and the per-image IoU of a day with a small label drops sharply when
one appears.

### 4.3 What the unlabelled detections and missed labels look like

Objects at least as large as SPoCA's minimum size (CH 3000 arcsec², AR 1500 arcsec²). Values are
medians. z is the normalised intensity, 0 = typical disk.

| CH objects | n | area (arcsec²) | z 193 | z 211 | z 304 | object-mean P(CH) | μ < 0.4 |
|---|---|---|---|---|---|---|---|
| labelled and found | 225 | 37 000 | −1.51 | −1.49 | −0.87 | 0.86 | 14% |
| **found, not labelled** | 55 | 12 700 | −1.38 | −1.22 | −0.93 | 0.83 | 20% |
| **labelled, not found** | 16 | 13 100 | −1.12 | −1.08 | −0.77 | 0.01 | 6% |

- **Unlabelled detections:**
  - They are nearly as dark as labelled CHs, confident, and isolated (median 91 px from any label).
  - 28 of the 55 are from May–June 2015. There the model averages 1.2–1.7 unlabelled CHs per image;
    every other month averages 0.4–0.9.
  - That points to inconsistent annotation coverage in that period, possibly to a definition
    change, rather than to model noise.
  - In the gallery, some are near-limb polar-hole extensions, and others are long, narrow lanes
    flanked by filaments in 304 Å, which are filament-channel candidates.
- **Missed labels:**
  - They are fainter, and many are crude 4–6-vertex polygons over low-contrast patches. These are
    probably the human additions from the Zooniverse review.
  - The model rejects them with near-zero probability.
- **Unresolved by the current data:** whether those faint patches are coronal holes the model
  misses, or annotator over-calls.
- **AR is more balanced.** 43 unlabelled vs 47 missed, both small (7000–9000 arcsec²), both
  near-typical AR brightness. There is no comparable systematic pattern.

Galleries: `outputs/diagnostics/test/<run>/gallery/`. The object inventory, with an empty `verdict`
column for your own review, is in `objects.csv`. Gallery numbers match `gallery_id`.

## 5. What limits further progress, and what to do about it

In order of expected scientific value per unit of effort.

### 5.1 Build an independent reference *before* any more model work (highest priority)

- **The problem:** every number so far measures agreement with one inconsistent annotator. The
  improvements that matter scientifically would not show up in that metric, or could even lower it:
  - consistent boundaries;
  - finding the CHs the labels missed;
  - rejecting filament channels.
- **The fix:** three steps, each feeding the next.
  1. **Review the gallery.** Tag the 55 unlabelled CH detections and 16 missed CH labels of
     `unet_7ch_scratch` in `objects.csv`, using the categories CH, filament channel, quiet Sun or
     limb artefact. About two hours. This gives the first real number: what fraction of "false
     positives" are real CHs.
  2. **A gold set.** Hand-annotate about 40 test frames, 5 from each of the 8 test months, with
     careful CH boundaries. If someone else can independently annotate 10 of them, their agreement
     with you *is* the ceiling for this task. Expect IoU somewhere in 0.6–0.8.
  3. **An independent catalogue.** Score against one where the period overlaps 2012–2015, for
     example the CATCH catalogue (Heinemann+ 2019) or CHIMERA maps. Availability still needs
     checking.

### 5.2 Add magnetic information, first as a test, then as an input

- **The physics:** a coronal hole is open, predominantly unipolar field. A filament channel lies
  along a polarity-inversion line. EUV intensity alone cannot separate them; HMI line-of-sight
  magnetograms can.
- **First, a cheap test needing no retraining:**
  - Fetch the HMI magnetogram for each test sample. Helioviewer serves them, and the frame store
    already speaks Helioviewer.
  - Compute the flux imbalance |ΣB| / Σ|B| inside every labelled CH, every unlabelled detection
    and every missed label.
  - If unlabelled detections show CH-like imbalance, the model is finding real CHs. If they look
    balanced, they are filament channels or quiet Sun.
- **If that is informative:** add the magnetogram as an input channel. CHRONNOS uses HMI for
  exactly this.

### 5.3 Stop training the model to copy label noise

Only judge these against §5.1. Against the SCSS-Net labels they may score the same or lower.

- **Boundary-band ignore:** set the loss mask to 0 within about 2 px of every label edge. The
  `loss_mask` mechanism already supports this, so it is a small `DataConfig` option. The network
  then gets no gradient for reproducing the polygons' exact outline.
- **Missing labels:**
  - Down-weight the negative loss far from any labelled object (soft sampling), or use a
    positive-unlabelled loss.
  - The unlabelled-detection rate shows the labels are not exhaustive. The current loss trains
    the model to suppress the CHs the annotators skipped.
- **Label refinement:**
  - Self-training: confident predictions become soft labels and a new model is trained on them.
  - Or a consensus of several label sources, combined with STAPLE.
  - Riskier, and only worth trying once a gold set can tell whether it helped.

### 5.4 Measure training noise before acting on small differences

- **What:** retrain the reference configuration with 2–3 more seeds, about 25 min each on the
  local A6000.
- **Why:** current comparisons cannot resolve differences below about 0.02 (CH).

### 5.5 Label-free consistency checks

- **Temporal consistency:** CHs live for days to months and rotate predictably. A good model's mask
  on day d, differentially rotated to day d + 1 (sunpy), should match its own day-(d + 1) mask. That
  is a metric that doesn't depend on the labels at all.
- **Size and position statistics:** the model's CH area time series and latitude distribution can
  be compared with published CH statistics over cycle 24.

### What *not* to do now

- **More encoder, resolution, channel-count or learning-rate sweeps.** Ten runs show they don't
  move the metric beyond noise, and the metric isn't measuring what we care about.
- **More SCSS-Net-style labels from the same pipeline.** That data would mostly teach the same
  inconsistencies. More *unlabelled* frames could help later, through self-training or the
  consistency checks above.

## 6. Caveats of this analysis

- **Matching:** objects match on any overlap. A large prediction touching a small label counts as
  matched, and merges and splits are not separated.
- **Error categories depend on τ.** "Boundary" vs "other" moves with the tolerance. "Whole object"
  does not.
- **Areas are projected,** not corrected for foreshortening. The arcsec scale assumes R☉ = 960″,
  which varies ±1.7% over the year.
- **Intensities are z-scores of log brightness relative to each frame's disk median.** They are
  good for comparing objects within this dataset and are not calibrated physical quantities.
- **Inherited caveats from the runs:**
  - `config.yaml` records git revision 16761f4 for every run, but the training code was
    uncommitted then, so the hash doesn't pin the code that produced a run.
  - The best epochs were chosen on validation; everything above is on test.

## References

- Mackovjak, Š. et al. 2021, *SCSS-Net: solar corona structures segmentation by deep learning*,
  MNRAS, doi:10.1093/mnras/stab2536. [arXiv:2109.10834](https://arxiv.org/abs/2109.10834)
- Jarolim, R. et al. 2021, CHRONNOS, A&A 652, A13.
  [arXiv:2104.14313](https://arxiv.org/abs/2104.14313)
- Verbeeck, C. et al. 2014, the SPoCA suite, A&A 561, A29.
  [arXiv:1208.1483](https://arxiv.org/abs/1208.1483)
- Reiss, M. A. et al. 2021, ApJ 913, 28: nine CH detection methods applied to the same coronal
  hole. [arXiv:2103.14403](https://arxiv.org/abs/2103.14403)
- Reiss, M. A. et al. 2015, supervised classification of CH candidates (filament-channel
  contamination), JSWSC. [arXiv:1506.06623](https://arxiv.org/abs/1506.06623)
- Heinemann, S. G. et al. 2019, CATCH, Sol. Phys. 294, 144.
  [arXiv:1907.01990](https://arxiv.org/abs/1907.01990)
- Illarionov, E. A. & Tlatov, A. G. 2018, U-Net coronal hole segmentation, MNRAS,
  doi:10.1093/mnras/sty2628. [arXiv:1809.05748](https://arxiv.org/abs/1809.05748)
- Beck, J. et al. 2025, *CHASM-SWPC* (preprint). [arXiv:2511.14044](https://arxiv.org/abs/2511.14044)
- Nikolov, S. et al. 2021, surface Dice. [arXiv:1809.04430](https://arxiv.org/abs/1809.04430)
- Cheng, B. et al. 2021, *Boundary IoU*, CVPR. [arXiv:2103.16562](https://arxiv.org/abs/2103.16562)
- Heller, N. et al. 2018, *Imperfect segmentation labels: how much do they matter?*
  [arXiv:1806.04618](https://arxiv.org/abs/1806.04618)
- Karimi, D. et al. 2020, *Deep learning with noisy labels: exploring techniques and remedies in
  medical image analysis*, MedIA 65, 101759. [arXiv:1912.02911](https://arxiv.org/abs/1912.02911)
- Northcutt, C. et al. 2021, *Pervasive label errors in test sets destabilize ML benchmarks*.
  [arXiv:2103.14749](https://arxiv.org/abs/2103.14749)
