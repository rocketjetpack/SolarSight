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
  spanning P = −26° to +26° (`scripts/check_magfilo_alignment.py`): best rotation within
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
  - *Whole-disk image registration* (`data/gong_registration.py`; band-passed GONG vs AIA,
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
