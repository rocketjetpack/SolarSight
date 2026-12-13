# General Notes on SolarSight Creation

## Overview
Two goals:
1. Scientific & Technical goal is to build a ML system to identify and perform segmentation of solar structures starting with coronal holes from the Solar Dynamics Observatory. 
2. Artistic goal is to turn the detections into compelling visualizations like solar portraits, feature maps, visualizations of uncertainty in the model, or an atlas of observed features.

# Work Log
## 2026-11-11:
1. Created project directory skeleton and initialized the uv environment for Python 3.12.13. 
2. Cloned the SCSS-Net github repo from https://github.com/space-lab-sk/scss-net
3. Began inspection of SCSS-Net data

### SCSS-Net Data Exploration
SCSS-Net is a published set of annotations for solar active regions and coronal holes that was presented in https://arxiv.org/pdf/2109.10834  
Within the repo there are a few python scripts, a couple of notebooks, and zip files containing the annotation data for active regions (ar_custom.zip) and coronal holes (ch_custom.zip).  
The repo does not contain the raw SDO imagery or downsampled imagery.  
The format of the annotation files is:

```
DATE: {Year}-{Month}-{Day} {Hour}:{Minute}{Second}.{microsecond}
RADIUS: {Apparent solar disk radius in pixels?}

CH: {Identified Coronal Hole Number}
  {A list of polygon vertices for a shape}
```

Each annotation file can contain multiple CH records defining more than one coronal hole for that observation.

The original processing workflow for SCSS-Net is:
1. Custom annotation text parsing
2. Obtain a 193-A SDO AIA image at 1024x1024 pixels from Helioviewer
3. Rasterize polygons at 4096x4096 resolution then scale to 1024x1024
4. Validate alignment visually
5. Apply a mask isolating the solar disk

### Validate one image with annotations

The `notebooks/explore_scss_net.ipynb` notebook validates that:
1. Annotation information can be extracted from the SCSS-Net ZIP archive files on the fly.
2. All required information for an annotation to be matched to a solar observation image are present.
3. Helioviewer API can provide the image upon request for the observation.
4. The polygon vertices from the SCSS Net annotation can be overlaid on the solar image cleanly without error or obvious visual problems.
5. The annotation can be converted into the Pydantic model contract that is constructed for annotation validation and saving/loading.

The final step for the day is to create a one-off script to bulk convert all the active region and coronal hole annotations from SCSS Net into SolarSight data structures that will later be used for training.

Claude was used to write pytest tests for the SCSS Net ingest workflow.

### Ingest of SCSS Net data

A workflow to convert the text records from the SCSS net archives into JSON files was built and tested successfully. The Pydantic contract has paid for itself already! There are:
- 5 records in the Active Region (ar_custom.zip) data set that have invalid polygons (2 or fewer vertices)
- 12 records in the Coronal Hole (ch_custom.zip) data set that have issues. 4 records have invalid polygons, and 8 records have zero polygons.

Invalid polygons are easy to discard, and I chose to discard the entire observation rather than discarding only the invalid polygon. Training on an image that has a very clear feature that was not labelled in the training data is pretty bad sounding, thus discarding the entire observation from the dataset.

The records with zero polygons are even more murky. I cannot tell if they are positive affirmations that no coronal hole is present in the observation, or if coronal holes were present but failed to be labelled. I once again chose to simply discard these records from ingest.

That leaves a cumulative 1053 records that successfully converted from the SCSS Net format to my own format without any validation issues.
## 2026-11-22: MAGFiLO filament annotations ingested

Source: MAGFiLO v1.0 (Ahmadzadeh et al. 2024, Sci. Data 11, 1031), Harvard Dataverse
doi:10.7910/DVN/J6JNVK, **CC BY-NC 4.0 (non-commercial)**. Fetched with
`scripts/fetch_magfilo.py` (checksums verified against Dataverse) and the 958 GONG H-alpha
JPEGs plus headers with `scripts/fetch_magfilo_images.py` (588 MB, `data/raw/gong/magfilo/`,
manifest `data/manifests/magfilo_gong.jsonl`). Converted with `scripts/convert_magfilo.py` to
`FilamentObservation` records (`src/solarsight/models/filaments.py`) in
`data/annotations/filaments/magfilo/`.

Decisions and findings:
- **Geometry is measured, not read.** GONG `.hdr` files carry P, B0 and apparent radius but
  zeros for the limb fit, so disk centre and radius are fitted from each JPEG's limb
  (`data/gong.py`; residual rms median 0.78 px, range 0.50–1.55; median 98% of rays
  kept; one frame flagged `limb_fit_poor`). The JPEGs are rescaled to a near-constant radius
  of 904 ± 1 px.
- **The JPEGs are solar-north-up.** Checked against AIA 304 Å at the same minute for 16 frames
  spanning P = −26° to +26° (`scripts/check_magfilo_alignment.py`, in git history at
  1f69e99): best rotation within
  ±3.5° of zero, no flips, no trend with P. Polygons therefore need only centre and radius.
- **Coordinates** are disk-normalised (as in the cache's labels.json). COCO pixel-corner
  convention assumed (−0.5 px before normalising; ~0.0006 R_sun, negligible).
- **Repeat annotations kept as instances** (958 frames: 548 once, 185 twice, 225 three times).
  Empty instances (154, on 95 frames) are kept and flagged: the source does not say whether
  they mean "no filaments" or "nothing drawn".
- **Inter-annotator agreement (not reported by the paper):** pairwise IoU of annotators'
  filament masks on the 1024 px grid, median 0.48 (IQR 0.37–0.56, 782 pairs); 0.59 when a
  2 px edge band is ignored; but a median 90% of one annotator's filaments are also drawn by
  the other. Annotators agree on which filaments exist and disagree on outlines of thin
  structures. Implications: a model cannot be expected to exceed ~0.5 IoU against one
  annotator; train with consensus or soft (vote) masks and evaluate with object-level and
  edge-tolerant metrics, not raw IoU.
- **H-alpha vs EUV:** outlines fall on the matching dark channels in AIA 304 Å, but filaments
  are broader and softer there; H-alpha outlines will be somewhat narrow on AIA frames.
- **AIA pairs for the GONG labels** (`scripts/fetch_magfilo_aia.py`, module
  `data/label_frames.py`): for each of the 958 labelled GONG frames, the Helioviewer frame
  nearest the GONG observation time in each of the 7 AIA EUV channels (tolerance 10 min),
  stored in the shared `data/raw/helioviewer/` store. The manifest
  `data/manifests/magfilo_helioviewer.jsonl` is self-describing: each `LabelFrameRecord`
  carries `label_dataset` (MAGFiLO), `label_feature` (filament), `label_instrument`
  (GONG H-alpha), `label_file` (the GONG JPEG), `label_time`, a `purpose` statement, and the
  AIA frame's path, sha256, DATE-OBS and offset from the GONG time. Failures are recorded the
  same way, with the reason (e.g. a Helioviewer gap: no AIA frame within 11 h of
  2011-01-14 10:50). `--summary` prints coverage. The labels stay on the GONG frames; map
  them onto AIA through the disk-normalised polygon coordinates.
- **GONG -> AIA alignment of the labels.** The global check above
  bounded rotation only to a few degrees, so it was measured three ways:
  - *Labels on their own GONG image* (darkness scan: scale/rotate/shift the polygons, find
    where they enclose the darkest flattened pixels): optimum at scale 1.000, rotation 0,
    shift 0. The conversion is right, and the darkness scan finds the truth when it is known.
  - *Labels on AIA* (same scan, 3,920 filaments on 300 observations): scale **~1.01** at every
    radius beyond 0.4 R (193: 1.008-1.010; 304: 1.011-1.013), rotation 0 to +0.5 deg. That is
    filaments landing 2-4.5 px too far inward on the 1024 grid if uncorrected: about the size
    of the annotators' own edge disagreement.
  - *Whole-disk image registration* (`data/gong_registration.py`, in git history at 1f69e99;
    band-passed GONG vs AIA,
    rotation + scale + shift, jackknife errors, validated by injecting known rotations):
    rotation mostly within +-0.6 deg, but scale ~1.03 (1.02-1.04 per frame), the same against
    AIA 304 and 1600, and larger (~1.05) using only the inner disk. It disagrees with the
    labels; unexplained. Kept as a diagnostic, not used for corrections.
  - Conclusion: per-frame rotation correction is not warranted (rotations are within what
    can be measured). A single global scale of ~1.01 is what the labels want.
  - **Applied: global scale 1.0101, no rotation.** Measured with
    `scripts/measure_magfilo_alignment.py` on all observations with AIA 193 and 304 (848
    observations, 9,871 filaments; 9 dropped whose polygons leave the disk): 193 1.0089
    (95% CI 1.0080-1.0097), 304 1.0128 (1.0114-1.0143), combined 1.0108 (1.0099-1.0117),
    divided by the GONG control (1.0008: the scan's own bias where the truth is 1.000).
    Rotation +0.2 deg in both channels (~1 px at the limb on 1024): recorded, not applied.
    Report: `data/annotations/filaments/magfilo_alignment.json`. `scripts/convert_magfilo.py`
    applies it to every polygon and spine and records it on each observation
    (`aia_alignment`, schema 1.1; `source_points` undoes it); flags are computed on the
    GONG-frame coordinates. Check on the stored records: the darkness optimum on AIA is now
    0.9988 (193) / 1.0027 (304), mean 1.0008 = the scan's bias level; on GONG 0.9908, as
    expected. The residual 193/304 difference (+-0.2%, <1 px at the limb) is real and is not
    corrected by a single scale.
- **AIA pairing coverage:** 917 of 958 observations have all 7 channels; 6,509 frames stored,
  197 failed (all no AIA frame within 10 min: Helioviewer gaps). AIA offset from the GONG time:
  median 8.6 s, 95% within 17 s.
- **Side findings.** AIA EUV channels registered from their headers agree with 304 to within
  0.05-0.7% in scale, ordered by formation temperature (171 0.998, 131 0.997, 94/211/335
  0.994-0.995, 193 0.993): the expected projection of hotter, higher structures, not a header
  error, so the 7-channel training stacks are consistent. Helioviewer AIA 1600 frames, by
  contrast, come out 1.2% too large against 304 in 8 of 10 frames (two 2012 frames are
  fine): their R_SUN looks wrong. 1600 is not used.

## 2026-11-22: Filament training cache (MAGFiLO on AIA)

`scripts/build_filament_cache.py` (configs/filament_cache.yaml; module
`preprocessing/filament_cache.py`) -> `data/processed/magfilo_v1`, splits in
`data/splits/magfilo_v1.json`. Training-cache layout, so the dataset, trainer and
diagnostics read it unchanged; normalisation and level-1.0 harmonisation are copied from
`scss_net_v2`, never refitted, so filament and CH/AR models see identical inputs.

- **Samples:** 939 GONG observations with AIA frames (sample_id
  `YYYY_MM_DD__HH_MM_SS_gong_<site>`): train 507, validation 147, test 177, buffer 78,
  excluded 30 (29 with no AIA channel left after QC, 1 `limb_fit_poor`). 883 usable samples
  have all 7 channels. Splits are month blocks per year with 7-day buffers; 2012-2015 match
  the CH/AR cache.
- **Soft targets:** `label_votes.json` keeps each annotator's polygons; the dataset's default
  target is the fraction of annotators marking a pixel (`annotator_votes: mean`; also
  `majority`, `union`). `labels.json` holds the union. Metrics count a pixel as filament where
  at least half the annotators marked it (`target >= 0.5`; unchanged for 0/1 labels).
- **Empty annotations:** in frames where others drew filaments, empty instances are not votes
  ("nothing drawn" is likelier). Frames where *every* instance is empty (70) are negatives with
  an empty target (`empty_frames: negative`): they cluster at solar minimum (2017-2020: 58 of
  ~210 frames, vs 6 of ~650 in 2011-2016), the disks are visibly quiet, and often all three
  annotators independently drew nothing. Excluding them would hide where a model over-predicts.
- **Human ceiling** (pairwise between annotators on the disk at 512 px, 707 pairs): IoU median
  0.51, tolerant F1 (1 px) median 0.81. Test split: 0.53 / 0.82.
- **Metrics:** `TrainConfig.relaxed_tolerance_px` adds boundary-tolerant precision, recall and
  F1 (a pixel counts if the other mask lies within the tolerance); `selection_metric:
  relaxed_f1` uses the per-image tolerant F1 for checkpoints, plateau rules and threshold
  choice. `configs/train_filament.yaml` sets 1 px at 512 (2 px at 1024, ~3.5 Mm).
- **Bug fixed:** `preprocessing.labels.rasterize` filled several polygons in one `fillPoly`
  call, which leaves holes where polygons overlap (parity fill). Now each polygon is filled on
  its own. No SCSS-Net sample has overlapping polygons, so CH/AR caches and runs are
  unaffected; the MAGFiLO alignment was re-measured (1.0101 -> 1.0102).

## 2026-11-22: Audit of the filament pipeline against the literature

Checked each assumption against primary sources: the MAGFiLO paper (Ahmadzadeh et al. 2024,
Sci. Data 11, 1031, read in full), NSO's NISP H-alpha product page, and the papers cited
below.

**Confirmed**
- Repeat instances are independent annotators: 24 groups of three, double-blind, each
  annotation reviewed in two stages; "no duplicate observations were annotated by a single
  annotator" (MAGFiLO Fig. 5). 548/185/225 frames annotated once/twice/three times, as here.
- GONG geometry: NSO finds the centre and radius "using a maximum-gradient limb fitter" (the
  same limb definition as `data.gong.fit_limb`), rotates to solar north (pole accuracy
  ~0.1 deg) and remaps to a circle of constant radius (900 px; the page also says 860). The
  MAGFiLO images were made from the FITS by NSO's procedure, the same images as the archive
  JPEGs without the overlays. Our measured 0 to +0.2 deg rotation fits the 0.1 deg accuracy.
- Filaments appear in EUV and are broader there than in H-alpha: Lyman-continuum absorption
  plus volume (emissivity) blocking, which extends the dark region beyond the H-alpha
  filament (Heinzel et al. 2003; Schwartz et al. 2006). EUV-based filament detection exists
  in the literature (Scholl & Habbal 2008, Sol. Phys. 248, 425).
- AIA inter-channel scale differences (0.05-0.7% vs 304) are not instrumental: Venus-transit
  checks put AIA level-1.5 co-alignment at ~0.1" and the scale corrections at 0.26" at the
  limb, against ~6.7" for a 0.7% scale. Projection of features formed at different heights
  remains the likely explanation (interpretation, not measured). The 1.2% offset of
  Helioviewer AIA 1600 is not a formation-height effect (1600's limb is only 1.66" above the
  white-light limb), so it is a header or processing issue.
- The label-based GONG -> AIA scale (1.0102) is what the documented geometry predicts: our
  fitted radius 904 px vs NSO's 900 px remap (1.0044) times the H-alpha limb height above
  the photosphere (1-4.4 Mm, Johannesson & Zirin 1996 and later, factor 1.0015-1.0063):
  1.006-1.011. The whole-disk registration's 1.03 would need ~20 Mm and is not physical; it
  stays a diagnostic.

**Wrong or incomplete, and fixed**
- **Near-limb labels.** MAGFiLO annotators were told to ignore "filaments which are close to
  the limb of the solar disk (roughly beyond +-70 deg from the central meridian)" and those
  "too small or too faint to exhibit any feature" (p. 8). The loss and metrics covered the
  whole disk, so a model was penalised for finding real filaments in the unlabelled limb
  crescents (6% of the disk). Fixed: `DataConfig.label_max_cmd_deg: {filament: 70}`
  restricts loss and metrics there (B0 from each sample's time via sunpy, which matches the
  GONG headers' SOLAR-B0). Small or faint unlabelled filaments cannot be masked: some
  "false positives" will be real filaments.
- **Soft Dice with soft targets.** Soft Dice "cannot handle soft labels": it drives
  predictions toward 0/1 (for t = 0.5 its minimum is at p = 1) (Wang et al. 2023, MICCAI,
  "Dice Semimetric Losses"). The Dice term is now their DML1, identical to soft Dice for 0/1
  targets (their Theorem 2.2, verified in a test), so CH/AR training is unchanged. The run
  `filament_unet_scratch` was trained before this fix and before the limb fix.
- **Kappa.** MAGFiLO's kappa 0.66 is agreement on chirality labels (0.47 for three
  annotators, 0.66 when "unidentifiable" disagreements are excluded), not on segmentation;
  the paper reports no segmentation agreement. Our pixel agreement (IoU 0.51, tolerant F1
  0.81) remains our own measurement.

**Limitations to keep in mind (not changed)**
- Selection: frames were sampled from filament-rich intervals (HEK AAFDCC detections,
  2011-2017; the 2018-2022 selection is not described) and anomalous images removed. Scores
  on the test split describe that population, not every GONG/AIA frame.
- Split buffer: filaments live from days to several rotations (Labrosse et al. 2010), so a
  7-day buffer cannot stop a long-lived filament appearing in both train and test (at other
  positions and times). A 14-day sensitivity check would bound the effect.
- Evaluation target: `target >= 0.5` means the union for two-annotator frames and the majority
  for three. The QUBIQ challenge's binarized Dice (thresholds 0.1-0.9 applied to both the
  soft label and the prediction, averaged) is the literature standard for soft-label
  evaluation and could be added.
- Ceiling: the human ceiling (tolerant F1 0.81) is H-alpha annotators on H-alpha. The model
  sees only EUV, where filaments are broader and not always co-spatial with H-alpha, so it
  should be expected to fall short of that ceiling for physical reasons, not only modelling.
- Relaxed metrics follow Mnih & Hinton (2010, ECCV) with a square (Chebyshev) neighbourhood:
  1 px tolerance includes diagonals.
- No external baseline exists for EUV-input filament segmentation against MAGFiLO. EdgeAttNet
  (arXiv:2509.02964) trains on H-alpha, treats annotator copies as separate samples, drops
  empty images and does not describe its split, so its numbers are not comparable.

## 2026-11-22: First filament models

U-Net (ResNet-34 from scratch, 512 px, batch 16, 7 EUV channels + mu + availability planes),
MAGFiLO cache `magfilo_v1`, selection on per-image tolerant F1 (1 px at 512). About 35 min each
on the local A6000 (11-13 s/epoch).

| Run | Changes | Stopped (best) | Test tolerant F1 | Test IoU | Val tolerant F1 |
|---|---|---|---|---|---|
| `filament_unet_scratch` | soft Dice, whole-disk loss | 167 (166) | 0.569* | 0.300* | 0.548* |
| `filament_unet_scratch_v2` | Dice semimetric loss, loss/metrics within 70 deg of the central meridian | 105 (101) | 0.568 | 0.300 | 0.529 |

\* re-evaluated with the 70-deg region (`metrics_limb_masked.json`); on the whole disk 0.567 /
0.299 / 0.546, so the first model predicted little in the limb crescents.

- **The audit fixes don't change accuracy** (differences within the ~0.02 run-to-run noise
  seen for CH/AR). They are fixes to what is optimised and scored, not performance levers.
- **Calibration moved the expected way, a little.** On three-annotator validation frames, the
  mean probability on pixels marked by 1/3, 2/3 and 3/3 annotators went from 0.18/0.34/0.59
  to 0.22/0.39/0.61, and in-between probabilities (0.2-0.8) from 7-10% to 9-13% of those
  pixels. Both models are still near-binary (median 0.94 on unanimous pixels): the means mostly
  reflect whether a filament is found at all.
- **What limits the model is detection, especially of small filaments.** Object level
  (baseline, test): labelled filaments above 3,000 arcsec^2 are found 86-97% of the time with
  86-93% precision; below 1,500 arcsec^2, recall is 44% and precision 33%, and those fragments
  are 1,258 of 2,034 predicted objects. Small, faint and grouped filaments are left unlabelled
  by design (MAGFiLO instructions), so part of that "precision" loss is real filaments.
- **304 A carries the signal:** without it (171+193+211) tolerant F1 falls to 0.34; without 94
  and 335 it is 0.55. Consistent with filaments looking most like their H-alpha selves in He II.
- **Solar minimum is harder:** test tolerant F1 0.62-0.64 in 2012-2016, 0.40-0.51 in 2017-2019
  (few, small filaments); 2020-2021 rest on 4 test images.
- **Against the ceiling:** annotators agree with each other at tolerant F1 ~0.82 on H-alpha;
  the model reaches 0.57 from EUV alone. At 512 px the median filament is 2.4 px wide
  (IQR 1.8-3.3); at 1024 it is 4.8 px. A 1024 run (~1.5 h) is the obvious next test, plus seeds
  before reading anything into differences below ~0.02.

## 2026-11-22: Resumable training and running several jobs on the workstation

- **Checkpoints:** `last.pt` now holds the full training state after every epoch (weights,
  AdamW, reduce-on-plateau scheduler, stopping-rule history, step counter, best score and
  epoch, Python/NumPy/torch/CUDA RNG states); `best.pt` stays weights-only. Both are written
  atomically (temporary file, then rename): an interrupted save leaves a `.partial` file, never
  a corrupt checkpoint. `python scripts/train.py --name <run> --resume` continues a run with its
  own `config.yaml` (including `--limit`); only runtime settings (`--num-workers`,
  `--prefetch`, `--no-compile`, `--no-eval`) may change. History rows written after the last
  checkpoint are dropped and TensorBoard events purged. Tested: on deterministic CPU kernels an
  interrupted-and-resumed run reproduces an uninterrupted one exactly (losses, learning rate,
  validation scores, final weights); a real GPU run killed and resumed continued its warm-up
  exactly. Multithreaded CPU training is not bitwise reproducible even without resuming.
- **Resources (measured):** RTX A6000 48 GB, 32 cores, 125 GB RAM and no swap. Per run (batch
  16): 512 px ~5 GB GPU, ~10 GB RAM, GPU ~40% busy alone; 1024 px 18.3 GB GPU, ~31 GB RAM with
  8 workers x prefetch 2, GPU ~52% busy alone (validation and worker start-up idle it ~10 s per
  epoch). Two jobs sharing raise GPU use to ~73%. Two 1024 runs plus a 512 run with default
  prefetch exhausted RAM: the kernel evicted the memmapped cache and every run stalled until one
  was stopped. Queued batches cost batch-bytes x workers x prefetch (~1.1 GB per 1024 batch);
  use `--prefetch 1` and fewer workers for concurrent runs.
- **Throughput fixes:** persistent validation workers; the near-limb mask is cached per B0
  (rounded to 0.1 deg); 1024 px data preparation fell from 184 to 112 ms per training sample
  and 138 to 67 ms per validation sample. Gradient clipping (`--grad-clip`) and lr 5e-4 made
  1024 px filament training stable (at lr 1e-3 it diverged from epoch 35).

## 2026-11-22: Many disputed coronal-hole detections are filament channels

`scripts/check_filament_ch_overlap.py` (outputs in `outputs/analysis/filament_ch_overlap/`):
on the SCSS-Net validation and test frames, the CH/AR model's coronal-hole detections
(`unet_7ch_scratch`, threshold 0.4; components >= 20 px at 512) are split into those overlapping
a labelled coronal hole ("matched", 413) and those that don't ("disputed", 108), and compared
with filament predictions (mean of the three 512 px filament models, threshold 0.43), all
within 70 deg of the central meridian.

| | detections | touch a filament | share of their area | within 6 px |
|---|---|---|---|---|
| matched | 413 | 3% | 4% | 6% |
| disputed | 108 | **21%** | **25%** | 27% |

*Correction (12-07, from the 12-02 audit; ProjectReport §18 row 5): the columns aren't like
for like. "touch a filament" counts detections; "share of their area" is the area of the
touching detections; "within 6 px" is area-weighted (by count: 4.8% / 25.0%).*

- Filament predictions cover only 0.5% of labelled coronal-hole area (the filament models do
  not fire inside real coronal holes).
- The share rises with size: 4% of disputed detections under 100 px touch a filament, 19% at
  100-400 px, 29% at 400-1,600 px, 40% above 1,600 px.
- The gallery shows the mechanism: the disputed detection is the broad dark lane around a
  filament in 193 Å (a filament channel), with the filament itself as a sharp dark ribbon in
  304 Å inside it. TrainingStatus §1 suspected exactly this confusion.
- So for about a quarter of the disputed area the annotators were right and the model wrong,
  which weakens "the model is better than the labels". The other three quarters (unlabelled
  real coronal holes, quiet Sun, limb) remain unresolved; the HMI unipolarity test
  (TrainingStatus §5.2) is the way to settle those.
- Caveat: both models respond to dark elongated structure, and the filament predictions are
  model output (MAGFiLO-trained), not labels.

## 2026-11-22: Filament models, 512 vs 1024 px (three seeds each)

All six at learning rate 5e-4 with gradient clipping 1.0 (at 1e-3 the first 1024 run diverged
from epoch 35), Dice semimetric loss, the 70-deg label region, batch 16. Scored on the test split
on a common grid by `scripts/compare_resolutions.py` (probabilities resampled to the grid, labels
rasterised at it, the tolerance fixed at 4.8" = 1 px at 512 / 2 px at 1024; each run's own
validation-chosen threshold). Results in `outputs/resolution_comparison/test.json`.

| scored on | trained at 512 px | trained at 1024 px |
|---|---|---|
| 512 grid, tolerant F1 | 0.607 ± 0.010 (0.618, 0.601, 0.603) | **0.640 ± 0.002** (0.637, 0.642, 0.640) |
| 1024 grid, tolerant F1 | 0.606 ± 0.011 | **0.642 ± 0.004** |
| 512 grid, IoU | 0.329 | 0.357 |

- **Resolution helps filaments**: +0.033 to +0.036 tolerant F1, every 1024 seed above every 512
  seed (Welch t ~5.6 on three seeds each, p ~0.03). Gains in both precision and recall. Unlike
  CH/AR, where 1024 px gave ~+0.01 within noise, consistent with filaments being thin (median
  2.4 px wide at 512, 4.8 px at 1024).
- **The learning-rate fix mattered more than the Dice and limb fixes**: at 512 px, lr 5e-4 +
  clipping raised test tolerant F1 from 0.568 (lr 1e-3) to 0.607 (three-seed mean).
- **Seed noise**: about ±0.01 at 512, ±0.003 at 1024 (three seeds each).
- Cost: 1024 px trains ~3x slower (34 vs 11.5 s per epoch alone on the A6000).
- Use the three 1024 models (an ensemble) as the filament reference, including as the teacher
  if filament pseudo-labels are made for SCSS-Net frames. The overlap check above used the
  512 ensemble; rerunning it at 1024 requires the CH/AR model's predictions resampled to 1024.

## 2026-11-22: Filament pseudo-labels on SCSS-Net frames: quality check

`scripts/check_filament_pseudolabels.py` (outputs in `outputs/analysis/filament_pseudolabels/`):
68 SCSS-Net frames with a held-out MAGFiLO observation (validation/test, unseen by the filament
models) within 12 h. The annotators' polygons are rotated from the GONG time to the SCSS time
(sunpy Howard differential rotation, synodic; polygons crossing the limb dropped) and compared
with the 1024 px filament ensemble (three seeds) on the SCSS frame; as a reference, the same
ensemble against the unrotated polygons on the MAGFiLO observation's own AIA frame. Tolerant F1,
2 px at 1024, within 70 deg of the central meridian, majority-vote labels.

| gap | pairs | F1 on SCSS frame | F1 on own frame |
|---|---|---|---|
| <= 3 h | 7 | 0.690 | 0.700 |
| 3-6 h | 12 | 0.640 | 0.701 |
| 6-12 h | 49 | 0.616 | 0.680 |

- At short gaps the ensemble scores the same on SCSS-Net frames as on MAGFiLO frames: no
  domain penalty (same instrument, identical preprocessing).
- The drop with gap is the reference ageing (filament evolution; rotation is approximate);
  recall falls first.
- So filament pseudo-labels on SCSS-Net frames would match humans about as well as the models
  do on their own test set (tolerant F1 ~0.65-0.70; humans agree at ~0.81), with the same error
  profile (small filaments missed, some false positives). Only 7 pairs in the shortest bin.
- If used for a joint model: confident pixels only, soft (ensemble-mean) targets, uncertain
  pixels out of the loss.

## 2026-11-23: What the filament model responds to

`scripts/probe_filament_model.py` (outputs in `outputs/analysis/filament_model_probes/`): the
1024 px three-seed ensemble on the 177 MAGFiLO test frames. Tolerant scores (2 px), pixel
counts summed over frames (micro), majority-vote labels, 70 deg of the central meridian. The
ensemble's micro tolerant F1 is 0.707 (the single runs' 0.64 is a different aggregation).

**Channel ablation** (drop a channel as training's 30% channel dropout does, so in-distribution):

| channel (Å) | 94 | 131 | 171 | 193 | 211 | 304 | 335 |
|---|---|---|---|---|---|---|---|
| F1 without it | 0.698 | 0.663 | 0.686 | 0.699 | 0.709 | 0.665 | 0.697 |
| F1 with only it | 0.08 | 0.10 | 0.20 | 0.33 | 0.21 | 0.29 | 0.11 |

No channel suffices alone; 304 and 131 carry the most that the others don't (-0.04 each).
Measured filament contrast (inside label minus a 3-6 px ring, normalised units) is negative
in every channel, strongest in 304 (-0.64), 193 (-0.49), 211 (-0.39); weakest in 131 (-0.15).
Why 131 matters despite its weak contrast is untested (one guess: telling filaments from
coronal holes, which differ in 131; not checked).

**Skill by latitude** (|latitude| bands, test split): F1 0.66 (0-15 deg), 0.71 (15-30), 0.75
(30-45), 0.66 (45-60); 60-75 deg has only 1,349 label pixels, recall 0.33; nothing above 75
deg. The model cannot be used for polar-crown filaments.

**Synthetic probes** (36 quiet-Sun places in 12 test frames; shapes carry the measured
per-channel filament contrast, scaled 0-2x; mean ensemble probability inside the shape):

| shape (at 1x contrast) | 4 px | 8 px | 16 px |
|---|---|---|---|
| curved ribbon, 120 px long | 0.78 | 0.43 | 0.10 |
| disk of the same area | 0.06 | 0.02 | 0.007 |

- It responds to thin, elongated dark structures, not dark area: same darkness and area,
  10-40x more response when elongated; thinner is stronger.
- Sharply nonlinear: at 0.5x contrast nothing fires (<= 0.03); at 1.5x even 16 px ribbons do.
- A conjunction across channels: a ribbon dark in one channel only barely registers even at
  2x (304 alone 0.002, 193 alone 0.05, 335 alone 0.25).
- Not an edge detector at filament contrast (120 px dark square: rim 0.04, interior 0.001),
  but at 1.5-2x the square's inner rim lights up (0.37-0.71) while its interior stays dark:
  the rim of a strongly dark region looks like a thin dark band. Coronal holes are darker than
  filaments, so filament false positives along coronal-hole edges are plausible; untested.
- Probes are additions to real frames in normalised units, a question to the model, not a
  solar feature; contrasts are pixel-weighted means and real filaments vary.

## 2026-11-23: Disputed coronal holes, magnetic test

`scripts/fetch_hmi_magnetograms.py` + `scripts/check_disputed_ch_magnetic.py` (outputs in
`outputs/analysis/disputed_ch_magnetic/`). Question: are the CH model's disputed detections
(no overlap with an SCSS-Net label) coronal holes the annotators missed, or something else?

**Method, from the literature.** Coronal holes sit on one dominant polarity; filament channels
on polarity inversion lines. Measure: flux balance R = |sum B_r A| / sum |B_r| A over the
region (Hofmeister et al. 2017 ApJ 835, 268: 49 +- 16 % for their coronal holes; Heinemann et
al. 2019 Sol. Phys., CATCH: mean 36 %, non-CH screen R < 10 % or skewness < 1; Reiss et al.
2015: ideally 1 for coronal holes, 0 for filament channels). Lowder et al. 2014's |skewness| >
0.5 does not transfer to HMI resolution (CATCH: coronal-hole skewness 8.2 +- 2.1; here even
random quiet-Sun patches exceed it), so not used. No paper validates a threshold, so the
decision rests on comparisons: SCSS-Net labelled coronal holes as the reference, and each
disputed shape moved to 3 random quiet-Sun places as a paired null.

**Data.** HMI hmi.m_45s line-of-sight magnetograms (JSOC via VSO, real Gauss; Helioviewer's
8-bit HMI JP2s don't record their scaling), nearest to each of the 156 SCSS-Net
validation/test frames with a labelled coronal hole (gaps of seconds; 17 transient VSO
failures re-fetched). B_r = B_los / mu, true area 1/mu (as Hofmeister et al.), box-averaged to
the 1024 grid (2.4", 45 s noise ~2 G). Alignment check: |B_r| vs AIA 304 correlation peaks at
zero shift in all 12 frames tested.

**Limb.** Toward the limb the line-of-sight field is mostly horizontal and 1/mu amplifies the
noise; balance there is unreliable (a polar-limb disputed region gave R = 0.01 on noise). All
conclusions below use regions with mean mu >= 0.5 (within ~60 deg of disk centre). On the
whole disk the same comparisons look more "balanced" for every group (labels 0.33 vs 0.41).

| group (mean mu >= 0.5) | n | median R | CH-like (R >= label median 0.41) | balanced (R < label p10 0.14) |
|---|---|---|---|---|
| labelled coronal holes | 326 | 0.41 | 50 % | 10 % |
| CH-model detections matching a label | 316 | 0.42 | | |
| disputed, touching a filament | 23 | 0.14 | 0 % | 48 % |
| disputed, not touching | 52 | 0.30 | 40 % | 33 % |
| same shapes moved to quiet Sun | 295 | 0.29 | 33 % | 28 % |

- Labelled coronal holes behave as the literature says (median 0.41; 6 % fail CATCH's screen).
- **Disputed detections touching filaments are magnetically balanced**: none CH-like; 78 % more
  balanced than their own shape elsewhere (paired Wilcoxon p = 1e-4). Together with the
  overlap result (2026-11-22), they are filament channels, and the annotators were right.
- **The other central disputed detections look like the quiet Sun around them**: CH-like and
  balanced shares match the shape-matched null (paired p = 0.28). The magnetic test cannot call
  them as a group; individually ~40 % are as unipolar as a typical labelled hole (candidates
  for a manual look) and a third are balanced. Quiet Sun near coronal holes is often unipolar
  too, so CH-like balance is necessary, not sufficient.
- 31 of the 83 non-touching disputed detections lie near the limb (mean mu < 0.5): untested.
- By area: of the disputed area (316,572 px at 1024), 25 % touches filaments (balanced), 46 %
  is central and non-touching (mixed), 29 % is near the limb (untested).
- Caveats: 45 s magnetograms (noisier than the 720 s used in the papers; dilutes R for all
  groups alike); mu-correction; small regions are noisy; CH detections are model predictions at
  512 px upsampled to 1024; filament masks are the 512 ensemble's predictions.
- Next steps that could settle the mixed group: persistence and rigid rotation over several
  days (coronal holes persist), and darkness relative to the labelled holes.

## 2026-11-23: Two input problems in the 2010-2026 daily sweep (found via the Darkness Catalogue)

1. **June 2010 - January 2011 frames are mis-scaled.** Every 193 Å frame in that span is flagged
   `inversion_outlier` (inverted mean over header DATAMEAN/EXPTIME = 3.1-4.0; 1.02 from
   February 2011): Helioviewer's early JP2s use a byte scaling different from `HV_SCALING`.
   The flag exists, but `scripts/daily_inference.py` and the art extracts did not drop flagged
   frames, so the 2010 model predictions (Wings, Drift 2010-2026, the Magnetic Cycle) come
   from wrongly scaled inputs. Other channels not yet checked. Fix: derive the early scaling
   from header statistics (DATAMEDN, DATAP01/P99) or exclude those frames.
2. **The 8-bit floor binds at solar minimum.** 193 Å bytes floor at 20 DN/s; as the detector aged
   (aiapy degradation 0.95 -> 0.56 by 2019) and the minimum corona dimmed, the floor in
   relative_log rose from -0.88 (2011-2014, the training years) to -0.44 (2019). In 2017-2021
   coronal holes are clipped far above anything the CH model saw in training: a domain shift
   for its minimum-years predictions, unvalidated. The rise in `inversion_outlier` flags in
   2019-2020 (21-30% of frames, ratio ~1.12) is the same censoring.

## 2026-11-30: One model trained on SCSS-Net and NSSC coronal holes together

- **Code.** `DataConfig.extra_caches` adds caches whose samples join every split of `cache`
  (`CombinedDataset`); each must normalise inputs exactly as the main cache (checked) and sample
  ids must be unique across caches. `ExtraCache.rename` maps a cache's label features onto model
  outputs: unlisted features share the output of the same name; `{coronal_hole:
  coronal_hole_nssc}` gives NSSC holes an output of their own. A sample trains only the outputs
  its cache labels (the existing per-feature loss mask). Checkpoint selection, the plateau rules
  and threshold choice use the mean over (cache, feature) pairs (`evaluate.balanced_metric`,
  `best_thresholds(groups=...)`), so the 324-day SCSS set counts as much as the 2,216-day NSSC
  set; with one cache this is the old mean over features exactly. metrics.json gains
  `by_source` (validation and test per cache) and `validation_balanced`. `cross_evaluate.py`
  scores each coronal-hole output of a run as `run:output` and counts the training days of every
  cache a run trained on for leakage.
- **Configs.** `configs/data_scss_nssc.yaml` (one shared CH output) and
  `configs/data_scss_nssc_heads.yaml` (an output per label set, shared encoder and decoder).
  Train 2,735 samples (SCSS 519, of which 324 have CH labels; NSSC 2,216), validation 737, test 632.
- **Leakage: none.** Every validation and test day of either cache is at least 7 days (the split
  buffer) from every training day of both caches; the two caches hold out the same month blocks
  in 2012-2015.
- **Why an output per label set is the main candidate.** The label sets agree at IoU 0.52 on
  shared test frames, and each specialist beats the other on its own labels by 0.05-0.08:
  they are different conventions. 228 days carry CH training labels from both caches, so a
  shared output is given two different targets for the same Sun, and with ~7x more NSSC days it
  learns mostly the NSSC convention. Separate outputs keep each convention and share the
  features; the shared-output run is there to measure what blending costs.
- **Restarted on nssc_v2** (15:14, after the early-scaling fix below; the first launch on
  nssc_v1 was stopped at epoch ~22 and deleted). nssc_ch_s4x and scss_ch_ft4x were trained
  on nssc_v1.
- **Runs** (4 concurrent, 6 workers, prefetch 1; one run alone: ~5 GB GPU, 36 s per epoch,
  GPU ~50% busy): scss_nssc_heads_s42/s43, scss_nssc_shared_s42/s43.
- **Results** (`scripts/cross_evaluate.py`, `outputs/cross_eval/cross_eval_v3_combined.json`;
  every run scored on scss_net_v2 and the corrected nssc_v2; the NSSC specialists and the
  fine-tune were trained on nssc_v1). Test IoU, whole disk, own thresholds:

  | Run (output) | SCSS labels (90 img) | NSSC labels (485 img) |
  |---|---|---|
  | heads_s42 SCSS output / NSSC output | 0.650 / 0.598 | 0.623 / 0.657 |
  | heads_s43 SCSS output / NSSC output | 0.661 / 0.597 | 0.613 / 0.663 |
  | shared_s42, shared_s43 | 0.634, 0.644 | 0.639, 0.645 |
  | all7_ch, all7_ch_s43 (SCSS) | 0.657, 0.667 | 0.587, 0.595 |
  | nssc_ch_s42, nssc_ch_s43 (NSSC, v1) | 0.604, 0.601 | 0.652, 0.658 |
  | scss_ch_ft43_lr3e4 (NSSC -> SCSS fine-tune) | 0.662 | 0.624 |

  Month-bootstrap 95% intervals: each output of the two-output model equals the specialist
  of its own convention on that convention's labels (SCSS: -0.017 to +0.004, all but one
  interval include 0; NSSC: -0.002 to +0.011); its SCSS output also gains +0.02 to +0.04 on
  NSSC labels over the SCSS specialists (intervals exclude 0), as the fine-tune did (heads vs
  fine-tune -0.011 to -0.001). The shared output costs 0.01-0.03 on both label sets against
  the specialists (most intervals exclude 0): blending the conventions loses each. No leakage
  (nearest training day 7-8 days from every test day). Validation picks heads_s42 (balanced
  0.6653 vs 0.6633); its validation threshold sweep is flat from 0.4 to 0.6 and both outputs
  chose 0.5. **Conclusion: one model with an output per convention gives both conventions at
  specialist level, plus the fine-tune's cross-convention gain, in a single network.**

  *Superseded (12-02, five seeds per arm; entry below and ProjectReport §11.6, §18 rows 6 and
  18): the conclusion holds, but the numbers change. SCSS output vs SCSS specialist on SCSS
  labels +0.004 [−0.014, +0.021]; the cross-convention gain is +0.058, not +0.02 to +0.04,
  because the two SCSS seeds used here were the best two of five; the shared output costs
  0.016 (SCSS labels) and 0.009 (NSSC labels) against the two-output model. Of the NSSC
  intervals quoted above, heads_s43 − nssc_ch_s42 (+0.011) excludes 0: within seed noise.*
- **The two outputs agree far more than two separate models** (2024-2025 daily sweep, 730
  days, `art/agreement/immerse.py --combined`): median daily IoU 0.90 (two separately trained
  models: 0.79), 95% of the disputed pixels on a rim of an agreed hole (67%), 0.6% of the disk
  disputed (1.5%), 0.2 single-convention holes a day (1.0). About half of the disagreement
  between separate models came from their being separate networks; what the conventions
  themselves dispute is mostly where a hole's edge lies (the NSSC output draws slightly wider:
  6.0% vs 5.8% of the disk).

## 2026-11-30: The June 2010 - January 2011 Helioviewer files, decoded with their own scaling

- **Cause.** Every AIA JP2 before 2011-01-31 23:59 UT carries `HV_JP2GEN_VERSION 0.8` and
  `HV_HVS_DETAILS_FILENAME hvs_default_aia.pro` (v1.0; one day, 2010-07-01, `hvs_version2.pro`
  with `hv_aia_list2jp2_gs2`). Later files carry no setup keyword; `HV_SCALING` describes them.
  Per the SolarSoft sources (`packages/helioviewer/idl/sdo/aia/`: `hvs_default_aia.pro`,
  `hv_aia_list2jp2_gs.pro` of 22 April 2010), the early files were made as
  `img = (img > 0) < dataMax` in **DN, without exposure normalisation**, then
  `bytscl(alog10(img), /nan)` (sqrt for 171) **with no MIN/MAX**, so each image runs between
  its own extremes: dataMax = 800 (94), 1900 (131), 3500 (171, sqrt), 5500 (193), 3500 (211,
  304, 335).
- **Model of the early bytes.** log10(DN) at byte b = (b + 0.5)/256 x log10(top), top =
  min(dataMax, DATAMAX); the bottom is 1 DN (integer data; non-positive pixels are -Inf, i.e.
  byte 0). Fitted per frame from the byte median against DATAMEDN, the bottom comes out at
  log10 = 0.00 +- 0.01 for 193/211/304/131. Independent check on DATAMEAN (1,365 files
  *[12-07: the cache decodes 1,361 frames this way (1,166 log, 195 sqrt) and excludes 7 more as
  `unknown_byte_scaling`; the check's 1,365 isn't reproduced]*): median
  ratio 0.999 (193), 0.994 (211), 0.999 (171), 0.989 (304), 0.97 (94, 131), 0.95 (335);
  DATAMEDN 1.00/0.99/1.00/1.01, 1.06 (94), 1.00 (131), 0.81 (335). The low-count channels check
  loosely, but so do the later files (their 94/335 median ratios are 0.66/0.72).
- **What it did.** Inputs are relative to each frame's disk median, so the exposure scale
  cancels but the span doesn't: early log spans are 3.74 decades (193), 3.54 (211, 304), 2.94
  (131), 2.83 (335), 2.75 (94) against the later 2.10, 2.33, 2.49, 2.85, 2.30, 2.48. Decoding
  them with the later scaling compressed contrast to 56% (193), 66% (211), 70% (304), 81% (335),
  90% (94), 97% (131); 171 has the same sqrt shape. A 2010 pixel 40 bytes below the 193 disk
  median entered the model at z = -1.17 instead of -2.00.
- **Fix.** `intensity.frame_scaling` reads each file's scaling from its embedded header (None
  for standard files; `UnknownScaling` for other setups, flagged `unknown_byte_scaling` and
  excluded: the 7 frames of 2010-07-01). The registration worker records it (frames
  `scale_kind/low/high`; samples `scale_kind_<w>/low/high`), the inversion check and the model
  and art lookup tables use it, and caches without those columns read as before.
  `scripts/rescale_daily_cache.py` rewrites an existing daily cache without re-registering
  (images hard-linked; tested equal to a rebuild): daily_v1 -> **daily_v2** (1,166 log + 195
  sqrt frames rescaled, 7 excluded; later frames' lookup tables unchanged, max difference 0);
  **nssc_v2** rebuilt from it (same splits and ids; 114 train / 25 test / 6 buffer days
  affected). Configs and cross_evaluate.py now use nssc_v2. Early-frame inversion ratios are now
  0.98-1.00 (94: 1.10); 171/193/211 early frames are no longer flagged; 94/304/335 still are,
  because those channels' later-file ratios themselves sit at 0.57/1.12/1.13 (an older,
  separate looseness of the check, not an exclusion).
- **Still to do.** magfilo_v1 has 42 January-2011 frames from the early setup (filament models
  trained on them); daily_v1 `predictions_*` for 2010 came from the old inputs (art pieces that
  span 2010: Wings, Drift 2010-2026, the Magnetic Cycle). Every NSSC-trained run so far used
  nssc_v1.

## 2026-12-02: Five seeds per arm for the SCSS/NSSC coronal-hole comparison

The comparisons of 2026-11-30 rested on two seeds per arm, and seed noise (~0.01) was the size
of the claimed effects. 14 new runs (`logs/seed_sweep.sh`, 4 at a time, 15:29-21:37) give five
seeds for each arm; settings as before except 6 workers and prefetch 1 for every run:
`all7_ch` + `all7_ch_s43..s46` (SCSS specialist), `nssc_ch_v2_s42..s46` (NSSC specialist,
retrained on nssc_v2), `scss_nssc_heads_s42..s46` (both outputs), `scss_nssc_shared_s42..s46`.
Scored with `scripts/cross_evaluate.py` (`outputs/cross_eval/cross_eval_v4_seeds.json`; the
script now also writes `.per_image.csv`) and compared with the new `scripts/compare_seeds.py`
(`.seeds.json`): per-arm mean and SD over seeds, and each difference with two 95% intervals, a
Welch t over the per-seed means (test images fixed) and a bootstrap over months and seeds.

Test IoU, mean +- SD over 5 seeds (whole disk, own thresholds):

| Arm | SCSS labels (90) | NSSC labels (485) |
|---|---|---|
| SCSS specialist | 0.651 +- 0.014 | 0.560 +- 0.032 |
| NSSC specialist (nssc_v2) | 0.605 +- 0.008 | 0.660 +- 0.003 |
| heads, SCSS output | 0.654 +- 0.004 | 0.618 +- 0.004 |
| heads, NSSC output | 0.604 +- 0.008 | 0.659 +- 0.003 |
| shared | 0.639 +- 0.005 | 0.651 +- 0.008 |

- **Each heads output equals its specialist on its own labels:** SCSS +0.004 [-0.014, +0.021]
  (seed t; bootstrap [-0.016, +0.026]); NSSC -0.000 [-0.004, +0.004].
- **The heads model is far more consistent across seeds** than the SCSS specialist: SD 0.004
  vs 0.014 on SCSS labels, 0.004 vs 0.032 on NSSC labels. The two SCSS seeds used until now
  (0.657, 0.667) were the best two of five on both label sets, so the two-seed comparisons
  understated the combined model.
- **Cross-convention:** the heads SCSS output beats the SCSS specialist on NSSC labels by +0.058
  [+0.019, +0.097]: +0.033 within 2012-2015 (same years as the SCSS training data), +0.070 in
  other years. No gain the other way (heads NSSC output vs NSSC specialist on SCSS labels
  -0.001): NSSC already covers the years.
- **The shared output costs** 0.016 against the heads model on SCSS labels ([-0.023, -0.008];
  bootstrap excludes 0 too) and 0.009 on NSSC labels ([-0.019, +0.001]; bootstrap
  [-0.019, -0.000]). Smaller than the two-seed 0.01-0.03; its NSSC score varies most by seed
  (0.639-0.658).
- **SCSS-only models extrapolate unpredictably to solar minimum.** On NSSC labels the SCSS
  specialist's seed SD is 0.007 within 2012-2015 but 0.044 in other years, and in 2019 (May-June,
  59 test days) the five seeds score 0.583, 0.599, 0.488, 0.216, 0.263. This is the domain shift
  of the 8-bit floor (2026-11-23). Every model trained across 2010-2024 is stable there (heads
  SCSS output 0.658 +- 0.005). So the CH predictions of `unet_7ch_scratch` (SCSS-only, one seed)
  for minimum years, used by Cycles, Tracks/Wings and Rotation, rest on one seed's arbitrary
  extrapolation; `predictions_scss_nssc_heads_s42` does not have this problem.
- NSSC specialist on nssc_v2 (0.660 +- 0.003) vs the old nssc_v1 runs (0.653, 0.658): no change.
- No sign that code changes since 2026-11-30 shifted results: new and old heads seeds agree;
  new shared seeds are higher than old ones and new SCSS seeds lower only outside 2012-2015,
  where seed variance is large. Not conclusive with two old runs per arm.
- Caveats: resampling 5 seeds understates seed variance by about (n-1)/n; the encoder starts
  from the same ImageNet weights in every seed, so the spread excludes encoder initialisation.

## 2026-12-03: Two-output model demo notebook; training times

- **`notebooks/two_output_model_demo.ipynb`** (runs in about 50 s on the A6000) demonstrates
  `scss_nssc_heads_s42`: what the two outputs share (all but 2 x 145 of 24.47 M parameters),
  the per-output loss masks of a combined training sample, the training history, one test frame
  from input planes to both masks and both labels, test scores of each output on each label set
  (equal to cross_evaluate.py frame for frame), where the outputs differ, the five-seed results
  by year, and the daily sweep.
- **New: where the outputs differ on the 575 test frames.** The two outputs agree at median
  IoU 0.85 / 0.81 (NSSC / SCSS test frames); the labels at 0.54. The SCSS-output mask is almost
  a subset of the NSSC one (2% of marked pixels SCSS-only, 15% NSSC-only). 46% of the
  NSSC-only pixels lie in the polar caps (|y| > 0.8 R, 10% of the disk), consistent with the
  NSSC labels carrying polar holes out to the limb (as in the notebook's example frame). On the 2024-25 daily sweep the dispute looked like hole
  edges instead; near maximum there are few polar holes.
- **Stored daily predictions reproduce:** rerunning a day in its original batch of 16 matches
  `predictions_scss_nssc_heads_s42.npy` within the uint8 rounding; run alone, bf16 arithmetic
  differs by up to 0.009 (8 of 1,005,408 mask pixels).
- **Training times for all 46 runs** are in `notes/ProjectReport.md` §9.6 (from history.csv and
  file times): 48.8 h of epochs plus 1.1 h final evaluation, on 20.6 h of workstation time with
  a run going. The 12-02 combined runs were ~35% slower per epoch than the 11-30 ones at the
  same concurrency and loader settings (data wait 47-62% vs 22-26%); cause not measured.

### 2026-12-03 (later): temporal context and data loading

- **Would an LSTM help?** Zero-training check (`scripts/check_temporal_context.py`,
  `outputs/analysis/temporal_context/`): daily predictions of `scss_nssc_heads_s42` for days
  t-3..t+3, rotated (art/rotation/derotate.py) to each test label's time and averaged. Averaging
  lowers test IoU in every zone, including the east/west limb where a gain was expected:
  t±1 -0.013 [-0.018, -0.009] (SCSS) and -0.006 [-0.009, -0.003] (NSSC); still -0.012 / -0.005
  with thresholds re-chosen on validation; past-only windows -0.17 / -0.10. On consecutive NSSC
  days the labels agree with themselves (rotated) at median IoU 0.56, the model at 0.66: the
  labels change more from day to day than the model does. Rigid Carrington rotation fits a
  little better than Howard (0.68 vs 0.66). Conclusion: no LSTM for now; any gain against daily
  labels would likely be below the seed spread, and loading cost scales with the window.
- **Data loading** (`scripts/profile_data_loading.py`): the caches are on local NVMe, never
  Ceph; the combined training + validation set (25.5 GB) was fully in the page cache; a read
  costs 1.9 ms cached, 7.2 ms cold. The cost is CPU: 46 ms per sample on one thread (LUT 9,
  1024->512 resize 16, warp 7.5, rest 12) plus 8 ms to pickle 20 MB to the trainer. GPU
  ceiling ~170-180 samples/s at 512; loaders 73 (6 workers), 125 (12), ~172 (24), 148 (30) on
  16 physical cores. Staging to /dev/shm would save nothing. ceph-fuse (root) holds 36 GB RAM.
  Proposed fix (not done): cache 512 px normalised inputs, build mu and availability planes on
  the GPU, ship targets/masks as uint8 -> ~20 ms per sample, ~8-10 workers per GPU.

## 2026-12-03: General CH/AR/filament model

The user asked for one model trained on every labelled cache, segmenting coronal holes, active
regions and filaments.

- **Outputs** (`configs/data_general.yaml`): `coronal_hole` (SCSS-Net), `coronal_hole_nssc`
  (NSSC; own output, different convention), `active_region` (SCSS-Net), `filament` (MAGFiLO,
  annotator-vote soft target, 70° region). Caches `scss_net_v2` + `nssc_v2` + `magfilo_v2`:
  train 519 + 2,216 + 507 = 3,242, validation 133 + 604 + 147 = 884, test 147 + 485 + 177 = 809.
  Each cache trains only the outputs it labels (checked: 20 random samples per cache put loss
  pixels only on their own outputs).
- **Per-output selection score** (`TrainConfig.selection_metric` may now be a mapping
  `{output: metric}`, unlisted outputs IoU; `selection_keys()`, `selection_name`): used by
  `balanced_metric`, `mean_metric`, `SegmentationMetrics.best_thresholds`, the validation
  threshold sweep, history (`val_mean_score`) and `diagnostics.plateau_noise`. best.pt stores
  the configured `selection_metric`. Tests: `test_each_feature_can_be_selected_on_its_own_metric`,
  `test_a_run_selected_on_each_features_own_metric`; 43 tests in the touched files pass.
- **Recipe** (`configs/train_general.yaml`): the filament one for all outputs (lr 5e-4, clip
  1.0, from scratch, thresholds from 0.05), because lr 1e-3 cost filaments 0.04 tolerant F1 at
  512 px and ImageNet weights made no difference for CH/AR. CH/AR have never been trained with
  it, so CH/AR differences from earlier models mix recipe and sharing.
- **`magfilo_v2`**: `rescale_daily_cache` now also takes filament caches (copies
  label_votes.json, keeps the filament report with the frame counts redone, refuses if a
  labelled sample would lose every channel); the script writes `data/splits/<name>.json`.
  magfilo_v1 -> v2 in 10 s: 42 early frames (36 log10, 6 sqrt) in 6 training samples
  (2011-01-09..30). Checked against v1: same images (hard links), labels, votes, ids, splits
  and availability; LUTs differ only for those 6 samples (validation and test max diff 0); 30
  false `inversion_outlier` flags gone, one 131 Å frame gains it (group median moved); no
  exclusion changed. `configs/data_filament.yaml` and `filament_cache.yaml` now name v2.
- **Leakage over the three caches:** every test sample is >=7.0 days from every training
  sample of all three caches. Two MAGFiLO validation samples (2011-12-26, 12-29) are 5.3 and 2.7
  days from an SCSS-Net training sample in early January 2012 (buffers are per cache; CH/AR
  labels only; affects checkpoint choice, not test). Left as is.
- **Smoke run** (48 samples, 2 epochs, deleted): metrics.json `by_source` counts each output
  on its own cache only; validation of 884 samples took 8 s with 12 workers.
- **Five seeds launched 14:07** (`logs/general_sweep.sh`, `logs/general_sweep.status`,
  `runs/general_s42..46.log`): two at a time with 11 workers and prefetch 1 each (loaders top
  out at ~22-24 workers in total). The desktop (Xorg/Firefox) was using 35-77% of the GPU at
  launch.
- **Huge-page stalls (14:15-14:25).** Epochs 2-3 of general_s42/s43 took 230-390 s (validation
  260 s against 16 s later): 65-69% kernel CPU, ~370 compaction stalls/s (98% failing), free
  memory ~0.5 GB per NUMA node. NumPy madvises huge pages for arrays over 4 MB; the data
  workers held 0.7-0.8 GB of THP each. One thread at the time: 353 ms per sample with madvise
  (302 ms sys), 62 ms without; no difference once memory recovered (62-77 ms either way).
  `solarsight.data.dataset` now calls `np._core.multiarray._set_madvise_hugepage(False)` at
  import (test in test_dataset.py); s42/s43 were already running, s44-46 start with it. A
  possible cause of the unexplained 12-02 slowdown, not checked. Steady state since epoch 4: 72
  s per epoch per run (train 56, data wait 4, val 16), two runs = ~116 samples/s, GPU at 100%
  with the desktop (gnome-shell/Xorg) taking part of it.
- **general_s42 done 16:32** (111 epochs, best 85; thresholds CH .3, CH-NSSC .5, AR .4, Fil .3).
  Test: SCSS CH IoU 0.659 (heads 5 seeds 0.654 +- 0.004), NSSC CH 0.662 (heads 0.659), AR 0.673
  (single-seed AR models 0.678-0.692), filament tolerant F1 0.551 (specialists
  filament_512_lr5e4_s42..44: 0.618/0.601/0.603), i.e. filaments -0.056, about 5x their seed
  spread. Likely causes: filament share of the loss is 15% (loss weights = labelled pairs:
  NSSC CH 66%, Fil 15%, SCSS CH 10%, AR 9%), and the stop rule on the four-output mean fired at
  111 epochs while specialists peaked at 102-174. The filament curve trailed specialists by
  0.07 at epoch 27, 0.03 at 54. general_s44 started 16:32.
- **general_s43 done 16:43** (121 epochs, best 91; thresholds CH .2, CH-NSSC .5, AR .7, Fil
  .4). Test: SCSS CH 0.648, NSSC CH 0.658, AR 0.674, filament tolerant F1 0.546. Two seeds
  agree: CH outputs match the two-output model, AR 0.673-0.674 (single-seed AR models
  0.678-0.692), filaments 0.546-0.551 against 0.601-0.618. general_s45 started 16:43.
- **general_s44 done 18:59** (127 epochs, best 115). Test: SCSS CH 0.668, NSSC CH 0.663, AR
  0.674, filament tolerant F1 0.558. general_s46 started 18:59.
- **general_s45 done 19:38** (152 epochs, best 123). Test: SCSS CH 0.657, NSSC CH 0.658, AR
  0.679, filament tolerant F1 0.551. Best epoch 123 did not help filaments (0.546-0.558 over
  four seeds, best epochs 85-123), so the deficit is not just early stopping.
- **general_s46 done 20:53; sweep done** (14:07-20:53, 6.8 h; 11.8 h of epochs). s46: 126
  epochs, best 112; mostly alone at 46 s/epoch (~90 samples/s vs ~116 for two runs together).
  Five seeds, test (ProjectReport §11.7): SCSS CH 0.658 +- 0.007 (two-output 0.654 +- 0.004,
  specialist 0.651 +- 0.014); NSSC CH 0.660 +- 0.002 (0.659 / 0.660); AR 0.677 +- 0.004
  (unet_7ch_scratch 0.678, all7_ar 0.690, one seed each); filament tolerant F1 0.550 +- 0.005,
  IoU 0.287 (512 px specialists 0.607 +- 0.010, IoU 0.329). CH costs nothing; filaments trail by
  0.057. Next proposed: equal per-output loss weights (or MAGFiLO oversampling), two seeds.

## 2026-12-04: Loss and encoder sweep

- **Question 1 (loss).** The general model's filament deficit (tolerant F1 0.550 vs 0.607) is a
  loss-share problem: `bce_dice_loss` weighs outputs by labelled (sample, output) pairs, so NSSC
  CH carries 66% and filaments 15%. Separately, Dice scores a filament drawn one pixel to the
  side as a complete miss, while the metric it is selected on (tolerant F1, 1 px) forgives it.
- **Code.** `losses.segmentation_loss` (the old `bce_dice_loss` is its default and a thin
  wrapper): `weighting` "pixels" (old) or "outputs" (each output's BCE and region term averaged
  on its own, then the outputs present in the batch averaged); `region` per output: "dice"
  (DML1), "tolerant_dice" (soft P/R with a (2k+1)^2 max-pool dilation, the metric's
  neighbourhood), "cldice" ((Dice + clDice)/2, Shit et al. 2021 soft skeleton). TrainConfig:
  `loss_weighting`, `region_loss`, `loss_tolerance_px` (1), `cldice_iterations` (5),
  `cldice_weight` (0.5). train.py: `--loss-weighting`, `--region-loss OUTPUT=KIND`. Tests: 12
  new loss tests (a 1 px offset costs ~0 under tolerant Dice, ~1 under Dice; clDice ignores a
  1 px width error, penalises a gap) and a trainer run; 415 pass.
- **Filament widths at 512 px** (60 magfilo_v1 validation frames, distance transform on the
  skeleton): half-width median 2.0 px, p90 3.0, p99 4.1, max 6 -> typical filament 3-4 px across,
  0.9% of the labelled disk, median 8 per frame. Hence 5 clDice iterations.
- **Question 2 (encoder; the user asked whether ResNet-34, 2015, is still right).** Benchmarked
  at 512 px, batch 16, bf16, channels-last, 15 inputs, eager, A6000 (train step):
  | Encoder | Encoder params | Step | samples/s | Peak GB | Finest feature |
  |---|---|---|---|---|---|
  | resnet34 | 21.3 M | 98 ms | 163 | 5.8 | 1/2 (256 px) |
  | resnet50 | 23.5 M | 148 ms | 108 | 6.6 | 1/2 |
  | tu-convnext_tiny (2022) | 27.8 M | 153 ms | 105 | 7.5 | 1/4 (128 px) |
  | tu-convnextv2_tiny | 27.9 M | 296 ms | 54 | 11.1 | 1/4 |
  | mit_b2 (SegFormer, 2021) | 24.2 M | 219 ms | 73 | 10.7 | 1/4 |
  | tu-tf_efficientnetv2_s (2021) | 19.8 M | 152 ms | 105 | 8.6 | 1/2 |
  | efficientnet-b3 | 10.7 M | 165 ms | 97 | 9.5 | 1/2 |
  ConvNeXt and MiT patchify by 4 at the stem: no 1/2-scale skip, so a 3-4 px filament is under a
  pixel wide at their finest feature map. Chosen: ConvNeXt-T (modern CNN, stride-4 stem) and
  EfficientNetV2-S (modern CNN, keeps the 1/2 skip). Tested on filaments, not CH/AR: CH/AR
  already showed no response to encoder (ResNet-50), initialisation, resolution or channels
  (ProjectReport §11.1), and score above SCSS-vs-NSSC label agreement (IoU 0.52); filaments have
  the headroom (0.607 vs annotators' 0.81) and responded to resolution (1024 px: 0.640).
  Caveat: one recipe (AdamW 5e-4, wd 1e-4, clip 1.0, no drop-path), tuned on ResNet-34.
- **Smoke** (4 concurrent, 3 epochs, real data, compiled): all train. Filament 13-18 s/epoch
  with 3.5-6.7 s data wait; ConvNeXt/EffV2 no slower than ResNet-34 when sharing (data-bound),
  +50 s / +115 s compile; general (1,024-sample limit) 49 samples/s + 12 s val. RAM low 41 GB.
- **Sweep launched 13:30** (`logs/loss_sweep.sh`, 4 at a time, workers 7 general / 5 filament):
  general_eq_s42/43 (`--loss-weighting outputs`); filament_512_tdice_s42..44,
  filament_512_cldice_s42..44, filament_512_convnext_s42..44, filament_512_effv2s_s42..44, all
  on `configs/data_filament_v1.yaml` (magfilo_v1) as repeats of filament_512_lr5e4_s42..44 with
  one change each. Status in logs/loss_sweep.status. At 13:38: GPU 95%, RAM 30 GB available,
  load 22; filament epochs 21-24 s.
- **filament_512_cldice_s42 done 14:31** (137 epochs, best 132; threshold 0.7). Test tolerant F1
  0.585 (P 0.684, R 0.606), IoU 0.315, area ratio 1.00: below the baseline (0.601-0.618, IoU
  0.323-0.338). clDice rewards centrelines at any width; the metric wants outlines within 1 px.
- **filament_512_tdice_s42 done 14:58** (218 epochs, best 218; threshold 0.5). Test tolerant F1
  **0.652** (P 0.740, R 0.680; pooled 0.709), above every baseline seed (0.601-0.618) and the
  1024 px models on the 512 grid (0.640). But IoU 0.305 (baseline 0.323-0.338), strict recall
  0.450 (0.502-0.558), area ratio **0.81** (0.88-1.13): it draws filaments ~1/5 thinner than
  labelled. Under a 1 px tolerance a narrower mask still "covers" a 3-4 px filament, and the loss
  learned that. Tolerant P and R both rose, so detection/continuity improved too; width got
  worse. Candidate fix if seeds 43/44 agree: mix (Dice + tolerant Dice)/2.
- **Sweep done 12-04 18:54** (13:31-18:54, 5.4 h; 20.2 h of runs; all exit 0). Test, 3 seeds
  (ProjectReport §11.8):
  | Filament specialist | tolerant F1 | IoU | area ratio |
  |---|---|---|---|
  | baseline (Dice, ResNet-34) | 0.607 +- 0.010 | 0.329 | 1.01 |
  | tolerant Dice | 0.644 +- 0.007 (.652/.638/.643) | 0.304 | 0.85 |
  | clDice | 0.588 +- 0.002 | 0.316 | 1.04 |
  | ConvNeXt-Tiny | 0.552 +- 0.004 | 0.288 | 1.02 |
  | EfficientNetV2-S | 0.606 +- 0.015 | 0.331 | 1.01 |
  general_eq_s42/43 (equal output weights): filament F1 0.572/0.560 (label-share 0.550 +-
  0.005), IoU 0.298 (0.287); NSSC CH 0.651/0.656 (0.660 +- 0.002, -0.007, both below all five);
  SCSS CH 0.668/0.668 (0.658 +- 0.007); AR 0.681/0.670 (0.677). Filament gap to the specialist
  0.057 -> 0.041: loss share explains ~30%. Run times 3:18/3:56 (106-108 s/epoch with 4 runs).
  Conclusions: tolerant Dice wins on tolerant F1 but draws filaments 15% thin (IoU -0.025);
  clDice out; ResNet-34 stays (EffV2-S equal and ~35% slower per sample; ConvNeXt -0.055, fits
  its stride-4 stem, recipe confound). Next proposed: general_eq + tolerant Dice for filaments
  (2 seeds), and/or (Dice + tolerant Dice)/2 on the specialist (3 seeds).

## 2026-12-06: Did filaments fix false CH detections on filament channels?

- User: filaments were added because the CH model called long, narrow dark features
  (filament channels) CH; the hope was fewer false CH detections.
- `scripts/check_ch_filament_confusion.py` (test, disk within 70 deg, components >= 20 px,
  fixed marker = tolerant-Dice filament ensemble; general runs also vetoed by their own filament
  output). SCSS test 90 CH frames, NSSC test 485.
  - False CH on filaments (disputed AND touching a filament), share of predicted CH area, SCSS
    frames: SCSS specialist all7_ch* 1.4% (3.68/1.59/0.52/0.52/0.66%; 13.8 per 100 frames; 18%
    of disputed area) -> two-output heads 0.25% (0.19/0/0.85/0.21/0.01%) -> general 0.36%
    (0.02/0.41/0.07/0.87/0.44%) -> general_eq 0% (2 seeds). NSSC frames: 0.03-0.08% for all,
    NSSC specialist included.
  - So joint SCSS+NSSC training removed ~80% of it; filaments added nothing measurable. By
    construction the CH loss never sees filament labels (masks are disjoint across caches).
  - Veto (drop CH components touching a filament) lowers IoU for every arm (-0.016 specialist,
    -0.0003..-0.008 joint): true CHs border filament channels more often (0.2-3.7% of predicted
    area) than false ones do. Own filament output: same.
- ProjectReport §12.2 follow-up.

## 2026-12-06: Filament work removed

- User decision, after the check above: filaments did not help CH accuracy, so purge the
  filament work. Everything removed is in git history at 640dbc0 (the pre-cleanup commit);
  no history rewrite.
- **Removed from the repo:**
  - Code: `data/{magfilo, gong, label_frames, label_alignment}.py`, `models/filaments.py`,
    `preprocessing/filament_cache.py`, `fetching.stored_records`, `frames.LabelFrameRecord`,
    `config.FilamentCacheConfig`. `rescale_daily_cache` is now daily-only.
  - Scripts: the MAGFiLO fetch/convert/alignment scripts, `build_filament_cache`,
    `check_filament_pseudolabels`, `probe_filament_model`, and the three CH analyses that used
    filament predictions (`check_filament_ch_overlap`, `check_disputed_ch_magnetic`,
    `check_ch_filament_confusion`).
  - Also the filament and general configs, `data/splits/magfilo_v*.json`, the two MAGFiLO
    notebooks, their tests, and the run records of `runs/filament_*` and `runs/general_*`
    (general_eq included).
- **Kept as generic:**
  - annotator votes as soft targets (DML1 Dice);
  - `label_max_cmd_deg`;
  - tolerant metrics and per-output selection metrics;
  - `segmentation_loss` (output weighting, tolerant Dice, clDice).

  Their tests now use placeholder output names instead of "filament".
- **Deleted locally (derived):**
  - the `magfilo_v1/v2` caches and `data/annotations/filaments`;
  - the filament daily predictions (`predictions_filament_*`);
  - the filament/general run directories (checkpoints, events) and their logs;
  - `outputs/analysis/{ch_filament_confusion, disputed_ch_magnetic, filament_ch_overlap,
    filament_model_probes, filament_pseudolabels}`, `outputs/magfilo_alignment`,
    `outputs/diagnostics/test/filament_unet_scratch`;
  - the general/loss sweep scripts and logs.

  The raw downloads stay: `data/sources/magfilo/` (now fully git-ignored), `data/raw/gong/`
  and the manifests.
- **Art:**
  - *Rotation* is two panels, AR 171 | CH 193, centred at 1280 px on the 3840 x 2160 canvas
    (`look.PANELS`, `look.panel_left`). No 304 tone rule; `stack.py` defaults to 171 and 193.
  - The reel lost its filament beat and its 304 pass: 2,475 frames, 82.5 s (was 107.5 s).
    Checked with one film frame and eight reel beats rendered to scratch.
  - `outlines.CMD_FADE` is kept as an empty, generic mechanism.
  - *Cycles*: `profiles.py` writes CH/AR only (`profiles_unet_7ch_scratch_0.5deg.npz`; its
    arrays are bit-identical to the old file's CH/AR); `sketch_cycle.py` has two inks.
- Left on disk, not filament-specific:
  - the 304 synoptic stacks (`data/processed/rotation/30fps-30s/304`), now unused;
  - the outline field cache, whose files still hold a third (filament) channel that the loader
    ignores.
- 393 tests pass; ruff clean on src, scripts, app, art and tests. ProjectReport has a notice at
  the top, §1, §5.4, §11–12 notes, §14.3, §17 item 5 closed, §22.
