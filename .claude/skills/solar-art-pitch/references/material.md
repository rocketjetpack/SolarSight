# SolarSight as raw material

Load at step 3 (the *data surprise* generator) and step 4 (feasibility). Measured on
2026-11-25 from the sample indexes, not from memory; re-measure if a cache is rebuilt. For
technical depth (units, tone ranges, geometry, artefacts) see
`../../data-art/references/solarsight.md`. It describes only the 2012–15 archive. For how
pieces load data today, see `art/README.md` ("Data the pieces need").

The families are listed least-used first, because the frontier is where the art hasn't
been yet. The "Art use" column is a snapshot, not a rule. Re-read `art/README.md` at pitch
time.

## Inventory

| Family | What exists | Range and cadence | Model | Where | Art use (2026-11-25) |
|---|---|---|---|---|---|
| **HMI magnetograms** | 157 line-of-sight magnetograms (45 s series), signed field strength | 2012-05-12 to 2015-12-29, near 00 UT | none | `data/raw/hmi_m45s/` (FITS) | none; used once in a flux-balance test (removed with the filament work on 2026-12-06; script in git history at 640dbc0) |
| **MAGFiLO filaments** | GONG H-alpha images with filament polygons from 1–3 annotators (raw download only; the AIA-paired cache, label records and filament model were removed on 2026-12-06, code in git history at 640dbc0) | 939 samples, 2011-01 to 2022-08; irregular | none now | `data/sources/magfilo/` (archive), `data/raw/gong/magfilo/` (JPEGs) | was one strand of *Rotation* until 2026-12-06 |
| **The six GONG sites** | Each MAGFiLO image comes from one ground station: Learmonth 170, Mauna Loa 162, Big Bear 161, Cerro Tololo 158, El Teide 149, Udaipur 139 | as above | — | the site letter in each GONG file name | none |
| **Model internals** | inputs, top feature maps for every encoder and decoder stage, probabilities; about 10 alternative runs | one full snapshot: `daily_v1/explain/daily_2024_05_08.npz` (the Gannon storm); others on demand via `sources.activations` | U-Nets | `data/processed/daily_v1/explain/`, `outputs/unet_explainer/` | light (the explainer beat in the reel) |
| **AIA synoptic stacks** | 171, 193, 304 at 1024 px, float16 log10 DN/s, **full dynamic range** (not 8-bit). Each frame averages four 2-minute JSOC synoptic frames; the raw 2-minute files were deleted after stacking | 2024-01 to 2026-01, one frame every **~44 minutes** (the *Rotation* film clock, `clock.json`) | outlines carried from daily predictions | `data/processed/rotation/30fps-30s/<wl>/<YYYY-MM>.npy` + `.parquet` (times, centre, radius, observed/filled) | *Rotation* film only |
| **The 16-year daily sweep** | 7 channels near 00 UT, plus stored predictions for coronal holes and active regions | 5,948 samples, 2010-06-02 to 2026-11-21, about 360 a year; 5,884 have all 7 channels | `unet_7ch_scratch` | `data/processed/daily_v1/` | heavy (*Drift*, *Wings*) |
| **The 2012–15 labelled archive** | 868 dates; 1,495 coronal-hole and 2,945 active-region polygons; per-object model–label disagreements | 2012–2015, about daily | 10 runs | `data/processed/scss_net_v2/`, `SolarArchive` | heavy (*Darkest Pass*, *Seven Passes*, *When*, *Script*) |
| **Helioviewer 4096 px** | 8-bit lossy JPEG2000, about one file per 36 s per channel, any date since 2010 | on demand | — | `data/raw/helioviewer/` and the shard stores | native-resolution stills, *Rotation* |
| **Derived** | tracked detections; outline fields (18 GB); daily feature areas | 2010–2026 | — | track parquets, `data/processed/rotation/` | *Drift*, *Skein*, *Wings*, *Rotation* |

### Facts worth knowing about the least-used families

- **The magnetograms** are what the EUV traces. Their signed polarity (black and white,
  north and south) is the Sun's magnetic structure itself. The flux-balance test showed
  that disputed coronal-hole detections touching filaments are filament channels. That
  is a small argument the magnetograms settle.
- **MAGFiLO annotators** agree about whether a filament exists but not where its edge is.
  The median inter-annotator IoU is 0.48. Usable samples have 1 annotator (494), 2
  (164) or 3 (181); 70 are negatives. So 345 images give the same filament drawn by two
  or three different people.
- **There is no filament model now.** One was trained on these outlines from EUV alone
  and removed on 2026-12-06 (it did not make the coronal-hole model more accurate). A
  pitch that needs model filaments means restoring and rerunning it: the user's decision.
- **The six GONG sites** sit around the globe, so the Sun is handed from station to
  station as the Earth turns. Each image shows the weather and seeing of one place.
- **The explainer snapshot** is from 2024-05-08, the start of the Gannon storm week.
- **The synoptic stacks** (~44-minute steps, 2024–26) show a flaring region evolving over
  hours but rarely catch the impulsive minutes. The daily sweep almost never catches a
  flare at all. To show a flare *happening*, re-fetch the raw 2-minute synoptic frames
  (`scripts/fetch_aia_synoptic.py`) or Helioviewer 36 s frames for a window of an hour or
  two. That download is small, but it's new data: the user's decision.

## Days with public memory

The archive state was checked against `daily_v1/samples.parquet` and
`daily_v1/frames.parquet`. Sample IDs are named by the **requested** date: a frame taken
at 23:59 UT on day X belongs to sample X+1. Event times come from
`history/popular-and-viral.md`; confirm them there before quoting.

| Date | Event | Archive state |
|---|---|---|
| 2012-06-05/06 | Transit of Venus (geocentric 22:09 UT on 06-05 to 04:49 UT on 06-06) | Raw 00 UT JP2s for 2012-06-06 exist in `data/raw/helioviewer/`. **All 7 were excluded by QC**: flagged "calibration image" (bit 18) and "register flag" (bit 21); 193 Å also has missing pixels. The cache has a gap on the day Venus crossed the disk. |
| 2014-10-07/08 | The "jack-o'-lantern" Sun (NASA's image: 8 October, a 171 + 193 blend) | `daily_2014_10_08` (frame at 2014-10-07 23:59 UT): all 7 channels. `daily_2014_10_09` was excluded by QC (bit 18). |
| late Oct 2014 | AR 12192, the largest sunspot group of cycle 24 | present (e.g. `daily_2014_10_22`) |
| 2017-09-06 and 09-10 | the X9.3 flare and the X8.2 limb flare | samples on both sides of each (frames at 23:59 UT on 09-05, 09-06 and 09-09); the flares themselves fall between samples |
| Dec 2019 | the cycle 24/25 minimum | present; spotless days |
| 2022-10-26 | the "smiling" Sun (NASA's image is AIA 193; three coronal holes) | `daily_2022_10_26` at 00:00 UT: 6 of 7 channels; 171 missing, 193 present. Only model predictions exist for 2022 (no human labels) |
| 2016-07-14 | the "nervous" face (#FaceOfTheSun; two active regions and a coronal hole) | `daily_2016_07_14` and `_15` (frames at 23:59 UT on 07-13 and 07-14): all 7 channels |
| 2025-10-28 | the Halloween "spooky face" (AIA 193) | `daily_2025_10_28` at 00:00 UT: all 7; also in the ~44-minute stacks |
| 2025-11-08 | McCarthy and Brown's *The Fall of Icarus* (ground-based H-alpha, about 16:00 UT) | `daily_2025_11_08` and `_09` at 00:00 UT: all 7; also in the ~44-minute stacks |
| 2017-08-21, 2024-04-08 | US total eclipses (seen from the ground, not in SDO's frame) | present |
| 2024-05-08 to 05-14 | the Gannon storm, AR 13664 (X5.8 at 01:23 UT on 05-11; X8.7 at 16:51 UT on 05-14; G5 from 22:54 UT on 05-10) | all present; the explainer snapshot is 05-08; also in the ~44-minute stacks |
| 2024-10-03 | the X9.0 flare from AR 13842, peak 12:18 UT | present daily; also in the ~44-minute stacks |

**QC exclusions cluster on notable days.** In AIA's QUALITY keyword, bit 18 is
"Calibration image" and bit 21 is "Register flag is set". This is aiapy's table, which
cites the SDO User Guide §7.7.6
([aiapy source](https://aiapy.readthedocs.io/en/stable/_modules/aiapy/utils/utils.html)).

So the 00 UT frames on the morning of the Venus transit were marked as calibration
images, and the pipeline set them aside. Bit 18 also flags 2011-10-12/13, 2012-10-03/04,
2013-10-02/03 and 2014-10-08/09. Whether these come from the transit campaign or from
routine calibration sequences is **[unverified]**.

The fact is usable as it stands. The archive's cleaning rules dropped the Venus transit
and the day after the jack-o'-lantern, and the raw frames survive. A pitch about what
quality control removes rests on a true, checkable case.

## Limits that shape pitches

- **No visible light.** There's no white-light or continuum imagery, so the sunspots
  people know from photographs aren't in this data. Fetching HMI continuum would be new
  data. EUV has no true colour; every palette is a choice.
- **No outer corona** beyond about 1.15 R☉. The 8-bit floor eats it.
- **8-bit Helioviewer data.** Banding under strong stretches, JPEG2000 blocking in dark
  regions, and floor clipping in 2017–21. 193 Å is mis-scaled from June 2010 to January
  2011.
- **Saturation.** Flare cores are censored high. The true peak is unknown.
- **Rotation.** The Sun turns about 13° a day, so daily frames jump. Smooth motion needs
  derotation or the ~44-minute synoptic stacks (2024–26).
- **Model output is prediction.** Test IoU is about 0.65 for coronal holes and active
  regions. Whether the model or the labels are right is unresolved, so no pitch may settle
  it by sleight of hand.
- **No far side and no sound.** Any sonification is a mapping, and should be declared as
  one.

## Licences and credits

- **SDO (AIA, HMI):** NASA open data. Use NASA's standard SDO credit; check the wording
  at the SDO site before printing it.
- **SCSS-Net labels:** GPL-3.0. Derived label data isn't redistributed.
- **MAGFiLO:** CC BY-NC. Anything sold that contains MAGFiLO-derived content needs
  permission. Flag this in any pitch that could become an edition.
- **GONG H-alpha:** NSO. The JPEGs carry NSO text and a logo; crop or credit.

## Effort tier by family

| Family | Tier |
|---|---|
| 2012–15 archive | toolkit now (`SolarArchive`) |
| Daily sweep, synoptic stacks | toolkit, plus loaders that live only in piece scripts (`art/tracks/`, `art/rotation/outlines.py`, `hires.py`): light new code |
| Magnetograms, GONG images, MAGFiLO votes | new code; no art loaders exist (the MAGFiLO ingest was removed 2026-12-06; it can be restored from git history at 640dbc0) |
| Anything outside the held ranges (HMI after 2015, continuum, true 2-minute or 36 s cadence for any window, other instruments) | new data: a separate decision with the user |
