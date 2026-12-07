# SolarSight: Candidate Datasets for Expanding Solar Feature Coverage

**Prepared:** 13 November 2026  
**Scope:** Publicly available or potentially accessible datasets identified during the SolarSight dataset review. This is a preliminary research inventory, not a confirmation that every download endpoint, license, or data product is currently accessible.

SolarSight currently uses SCSS-Net human annotations for coronal holes (CH; SDO/AIA 193 Å) and active regions (AR; SDO/AIA 171 Å). The candidates below could expand the project to additional feature classes, magnetic-context labels, and multi-wavelength observations.

> **Status 2026-12-06:** MAGFiLO (§1.1) was ingested and a filament model trained on it, to
> see whether filaments would reduce false coronal-hole detections on filament channels. They
> did not (joint SCSS-Net + NSSC training had already removed most of them), so the filament
> work was removed; its code and run records are in git history at 640dbc0
> (`notes/ProjectReport.md` §12.2, §17).

## Executive summary

The most promising candidates to investigate first are:

1. **MAGFiLO** — a substantial collection of polygon annotations for solar filaments in GONG H-alpha imagery.
2. **ARPIL / SuryaBench Active Region Segmentation** — a large HMI-derived segmentation dataset for active regions and polarity inversion lines (PILs).
3. **Solar Situation Awareness and Flare Forecasting dataset** — a potentially valuable multi-feature dataset reporting manually annotated masks for active regions, coronal holes, and filaments; downloadable artifacts and exact release details still need verification.
4. **DETACH** — a long-running coronal-hole detection and tracking database; verify whether its downloadable products include pixel masks or usable boundaries.

The KASI DeepSDO datasets offer useful labels and feature coverage, but their annotations are primarily object-level bounding boxes or captions rather than segmentation masks. SuryaBench Core SDO, SDOML, NWRA AIA Active Region Patches, and the SDO/JSOC archive are principally image sources; they can provide multi-wavelength imagery but do not, by themselves, provide segmentation ground truth.

## 1. Segmentation labels and boundary annotations

### 1.1 MAGFiLO — solar filaments

- **Feature:** Solar filaments.
- **Imagery:** GONG H-alpha observations.
- **Coverage and scale:** Reported 10,244 filament annotations across 958 unique observations, spanning 2011–2022.
- **Labels:** COCO-style annotations, including polygon segmentation, bounding boxes, filament spines, and chirality information.
- **Why it matters:** This is a strong candidate for adding a new feature class with existing human-produced pixel-level boundaries. It can support a filament segmentation task and provide an opportunity to study the relationship between filament morphology and derived properties such as chirality.
- **Important caveat:** GONG H-alpha is a different instrument and observing regime from SDO/AIA EUV. Treat it as a separate imaging domain. Do not assume its masks can be transferred directly to AIA images.
- **Suggested use:** Build a separate GONG-H-alpha filament dataset first. Preserve the original COCO annotations and image identifiers, then validate polygon-to-image alignment on sampled observations.
- **Access:** [MAGFiLO project and dataset information](https://www.mlecofi.net/magfilo)

### 1.2 ARPIL / SuryaBench Active Region Segmentation — active regions and polarity inversion lines

- **Features:** Active regions and polarity inversion lines (PILs).
- **Imagery / label basis:** HMI magnetic-field data; the segmentation labels are magnetogram-derived.
- **Coverage and scale:** Reported 128,352 hourly instances, with 4096 × 4096 masks, spanning 2010–2024. The dataset was reported to be approximately 1.2 GB.
- **Labels:** HDF5 products with masks named `intersection` and `union_with_intersect`. The latter represents active-region areas associated with PILs; inspect the dataset documentation and sample masks before assigning more specific semantics.
- **License:** Reported as CC BY 4.0; verify the current dataset card and attribution requirements before redistribution.
- **Why it matters:** It provides a large, high-resolution source of magnetic-structure segmentation labels and could support an AR/PIL task distinct from the current SCSS-Net AR annotations.
- **Important caveat:** An HMI-derived active-region/PIL mask is not the same label as the EUV-visible extent of an active region in AIA 171 Å or 193 Å. Pairing it with co-temporal AIA imagery is a cross-instrument supervision experiment, not an established equivalence.
- **Suggested use:** Inspect HDF5 schema and masks, reproduce the source label definitions, then pair a small timestamp sample with co-temporal AIA images. Keep AR-region and PIL labels as separate target classes.
- **Access:** [SuryaBench AR segmentation dataset on Hugging Face](https://huggingface.co/datasets/nasa-ibm-ai4science/surya-bench-ar-segmentation)

### 1.3 DETACH — coronal-hole detection and tracking database

- **Feature:** Coronal holes.
- **Imagery / measurements:** Uses AIA 193 Å for geometry and radiative properties, with HMI magnetic properties also represented.
- **Coverage:** Reported May 2010 through December 2025 at 12-hour cadence.
- **Labels / products:** Detection and tracking records with snapshot- and tracked-object-level information, including geometric and physical measurements.
- **Why it matters:** It could substantially expand the temporal coverage of coronal-hole observations, complement SCSS-Net, and provide a route to studying CH evolution.
- **Important caveat:** The reviewed description established automated detections and measurements, but did not establish that downloadable products include pixel masks or polygon vertices. A catalog entry or geometric measurements alone are not necessarily sufficient for pixel-level supervised learning.
- **Suggested use:** Inspect the archive structure and sample records first. Determine whether boundaries can be reconstructed from delivered products. If not, use it for candidate selection, temporal analysis, or weak supervision rather than treating it as a segmentation dataset.
- **Access:** [DETACH record on Zenodo](https://zenodo.org/records/20461459)

### 1.4 Solar Situation Awareness and Flare Forecasting dataset — multiple solar structures

- **Features:** Active regions, coronal holes, and filaments.
- **Imagery:** Described as combining SDO AIA/HMI observations with ground-based H-alpha imagery; earlier coverage reportedly incorporates SOHO MDI and EIT.
- **Coverage:** Reported May 2010 through May 2024, with earlier historical observations also discussed in the publication.
- **Labels:** The publication describes manually annotated segmentation masks for multiple feature classes.
- **Why it matters:** Potentially the most directly aligned single resource for a multi-feature SolarSight dataset because it reports manual masks for several of the structures of interest.
- **Important caveat:** The exact downloadable artifacts, per-channel image/mask pairing, spatial resolution, annotation format, and reuse license were not confirmed in the review. Do not assume the paper's described dataset is fully available as a ready-to-ingest public release.
- **Suggested use:** Locate the paper's data-availability statement and any linked repository or archive. Confirm that image files and corresponding masks are actually downloadable, then inspect sample alignment and licensing before planning ingestion.
- **Access:** Direct dataset repository/download endpoint was not confirmed in the review; identify it from the paper's data-availability statement.

## 2. Detection annotations and image-level descriptions

These resources can help expand feature coverage, locate candidate regions, and prioritize human annotation. Their labels should not be mistaken for pixel-level segmentation masks.

### 2.1 KASI DeepSDO Event Dataset — coronal holes, sunspots, and prominences

- **Features:** Coronal holes, sunspots, and prominences.
- **Scale:** Reported 12,000 images and more than 30,000 expert-labelled objects.
- **Labels:** XML object-detection annotations, primarily bounding boxes.
- **Why it matters:** Adds feature categories beyond the current CH/AR work and can help identify candidate regions for annotation or support a separate object-detection baseline.
- **Important caveat:** Bounding boxes do not define detailed object boundaries and are not directly interchangeable with SCSS-Net polygons or binary masks.
- **Suggested use:** Use the annotations to identify and crop candidate objects, then manually produce segmentation masks for a carefully selected subset.
- **Access:** [KASI DeepSDO object-detection dataset](https://sdo.kasi.re.kr/dataset_object_detection.aspx)

### 2.2 DeepSDO Description Dataset — image captions and feature taxonomy

- **Features described:** Sunspots, flares, prominences and eruptions, coronal holes, coronal loops, filaments, active regions, and eclipses.
- **Scale:** Reported 1,051 full-disk SDO images with human-written captions, spanning 2010–2019.
- **Labels:** Natural-language captions rather than object masks or polygons.
- **Why it matters:** Useful for identifying feature categories, exploring image-level classification, and developing a candidate-selection or weak-supervision workflow.
- **Important caveat:** Captions generally do not specify exact pixel locations, so they cannot directly supervise segmentation.
- **Suggested use:** Treat it as an image-level semantic resource. Use it to help define a feature taxonomy or identify observations for later annotation.
- **Access:** [KASI DeepSDO description dataset](https://sdo.kasi.re.kr/dataset_deepsdo_description.aspx)

## 3. Multi-wavelength image sources

These resources can supply observations for multi-channel models and cross-wavelength experiments. They should be considered image sources unless a separate label product is explicitly identified.

### 3.1 SuryaBench Core SDO

- **Imagery:** SDO AIA channels 94, 131, 171, 193, 211, 304, and 335 Å, together with HMI products.
- **Coverage / cadence:** Reported 2010–2024 at 12-minute cadence, with 4096 × 4096 image products.
- **Scale:** The full collection was reported at roughly 360 TB.
- **Why it matters:** A rich source for co-temporal multi-wavelength observations and magnetic context. It could support models that take multiple AIA channels as input, or controlled experiments comparing single-channel and multi-channel segmentation.
- **Important caveat:** This is a very large archive, not a segmentation-label collection. Download targeted observations rather than attempting to retrieve the full dataset.
- **Suggested use:** Use it as a source of images corresponding to existing annotations or selected scientific case studies.
- **Access:** [SuryaBench Core SDO on Hugging Face](https://huggingface.co/datasets/nasa-ibm-ai4science/core-sdo)

### 3.2 SDOML

- **Imagery:** AIA and HMI products across ten bands/products.
- **Coverage / cadence:** Reported 2010–2020 at six-minute cadence.
- **Resolution:** 512 × 512.
- **Why it matters:** A comparatively convenient, preprocessed multi-channel source for prototyping, model development, and image-level experiments.
- **Important caveat:** The lower spatial resolution may not preserve fine boundaries needed for detailed segmentation. It is an image dataset, not a source of pixel-level feature labels.
- **Suggested use:** Use for pipeline development or lower-resolution experiments; compare against native-resolution observations before making claims about boundary performance.
- **Access:** [SDOML on the AWS Open Data Registry](https://registry.opendata.aws/sdoml-fdl/)

### 3.3 NWRA AIA Active Region Patches (AARP)

- **Features / selection:** Active-region patches selected using HMI HARP definitions.
- **Imagery:** AIA 94, 131, 171, 193, 211, 304, 335, and 1600 Å channels, with HMI context.
- **Processing:** Described as retaining native spatial sampling without spatial binning or regridding.
- **Why it matters:** Particularly relevant to the current AR work because it provides multi-wavelength imagery around HMI-defined active regions.
- **Important caveat:** HARP-based patch selection does not itself provide pixel-level segmentation masks of the EUV-visible active-region boundary.
- **Suggested use:** Use as an image source for multi-channel AR studies and for pairing with independently defined HMI or manually created masks.
- **Access:** [NWRA AIA Active Region Patches on Data.gov](https://catalog.data.gov/dataset/nwra-aia-active-region-patches-aarp-database)

### 3.4 SDO / JSOC archive

- **Imagery:** Source access to SDO science observations, including AIA and HMI data products.
- **Why it matters:** Useful for retrieving the original or consistently processed observations corresponding to annotation timestamps, and for expanding a curated sample across wavelengths and time.
- **Important caveat:** JSOC is an observation archive, not a feature-annotation dataset. Data-series selection, calibration level, cadence, exposure, image registration, and coordinate metadata must be handled explicitly.
- **Suggested use:** Treat it as a controlled image-acquisition source behind a reproducible SolarSight retrieval component.
- **Access:** [NASA SDO data access information](https://sdo.gsfc.nasa.gov/data/dataaccess.php)

## 4. Practical prioritization

| Priority | Candidate | Main feature(s) | Label / data type | Recommended first action |
|---:|---|---|---|---|
| 1 | MAGFiLO | Filaments | Human polygon masks plus related annotations | Download a small sample; verify COCO polygon alignment with GONG images. |
| 2 | ARPIL / SuryaBench AR Segmentation | Active regions, PILs | HMI-derived segmentation masks | Inspect HDF5 schema and label semantics; pair a small sample with co-temporal AIA. |
| 3 | Solar Situation Awareness dataset | ARs, CHs, filaments | Reported manual segmentation masks | Verify the actual public release, image/mask pairing, and license. |
| 4 | DETACH | Coronal holes | Detection/tracking records and measurements; mask availability uncertain | Inspect delivered records for polygons or raster masks. |
| 5 | KASI DeepSDO Event | CHs, sunspots, prominences | Bounding boxes | Use to select regions for a new segmentation annotation effort. |
| 6 | SuryaBench Core SDO | Multiple structures via imagery | Multi-wavelength images | Retrieve a small, targeted set of co-temporal observations. |
| 7 | NWRA AARP | Active regions via imagery | Multi-wavelength AR patches | Evaluate as an image source for AR/PIL experiments. |
| 8 | SDOML | Multiple structures via imagery | Preprocessed multi-channel images | Use for prototyping and lower-resolution comparisons. |
| 9 | DeepSDO Description | Multiple structures | Image captions | Use for taxonomy and candidate discovery, not direct segmentation. |
| 10 | SDO / JSOC | Any SDO-visible feature | Source observations | Use as the underlying controlled image source. |

## 5. Integration cautions for SolarSight

Do not merge these datasets into one training collection without preserving their label semantics and provenance. In particular:

1. **Instrument and wavelength are part of the observation definition.** GONG H-alpha, AIA EUV, HMI magnetograms, and HMI continuum imagery are different modalities. A model trained on one should not be assumed to generalize to another.
2. **A feature's definition depends on the annotation source.** An HMI-defined active-region mask is not necessarily equivalent to an EUV-visible active-region boundary. Record what each mask actually represents.
3. **Bounding boxes, captions, measurements, polygons, and raster masks are different supervision types.** Preserve the original format and do not silently convert weak labels into pixel-level ground truth.
4. **Temporal leakage is a real risk.** Nearby images may show the same evolving structure. Prefer time-period or tracked-feature splits over random image-level splits when evaluating generalization.
5. **Coordinate transformations need explicit validation.** Preserve source coordinate frames, image dimensions, WCS/registration information where available, and every resampling operation. Validate overlays on representative examples before training.
6. **Keep annotation uncertainty and provenance.** Record the annotator/source, method, feature definition, dataset version, and any known ambiguity. Automated detections should be identified as automated labels, not human ground truth.
7. **Check licensing and redistribution conditions.** Confirm the current license and required attribution for each dataset and any derived masks before redistributing data or publishing a combined collection.

## 6. Suggested next investigations

A practical next sequence would be:

1. **MAGFiLO sample audit:** Confirm access, license, COCO schema, image matching, and polygon alignment on a few examples.
2. **ARPIL sample audit:** Inspect the HDF5 files, reproduce the source mask definitions, and pair several timestamps with AIA 171/193 Å images.
3. **Solar Situation Awareness release check:** Find the data-availability statement and establish whether the reported manual masks are actually downloadable.
4. **DETACH product check:** Determine whether CH boundaries are distributed in a form that can be converted to SolarSight polygons or masks.
5. **Only then design ingestion adapters.** Keep one adapter and provenance profile per source rather than forcing all external data into SCSS-Net-specific assumptions.

## 7. Terminology

- **AIA:** Atmospheric Imaging Assembly on SDO; observes the Sun in multiple EUV, UV, and visible channels.
- **HMI:** Helioseismic and Magnetic Imager on SDO; provides magnetic-field and continuum observations.
- **PIL:** Polarity inversion line, where the line-of-sight magnetic field changes sign.
- **H-alpha:** A hydrogen spectral line commonly used to observe chromospheric structures such as filaments.
- **HARP:** HMI Active Region Patch; an active-region data product/definition used to identify and follow active-region areas.
- **Segmentation mask:** A pixel-level label map. It is distinct from a bounding box, caption, or object-level catalog entry.

---

**Status note:** Dataset scale, temporal coverage, label descriptions, and access links in this inventory reflect the earlier candidate review. They should be rechecked against the current dataset documentation before implementation, citation in a paper, or public redistribution.

---

## 8. Verification and new candidates (22 November 2026)

Checked against primary sources (repositories, DataCite/Dataverse/Zenodo metadata, Hugging
Face cards, live HEK queries). No archives were opened, so mask grid sizes inside archives
remain unverified.

**Independence warning.** SCSS-Net's custom labels derive from SPoCA (raw HEK SPoCA plus
Zooniverse-revised SPoCA masks; Mackovjak et al. 2021). HEK SPoCA records and CHRONNOS (trained
on SPoCA-CH) are therefore not independent of SCSS-Net.

### Verified details of earlier candidates

| Dataset | Verified facts | Labels made by | Licence / size |
|---|---|---|---|
| NSSC "Solar Situation Awareness and Flare Forecasting" (Li et al., Sci. Data 13, 1645, 2026, doi:10.1038/s41597-026-08005-5) | Science Data Bank doi:10.57760/sciencedb.space.03541, V3; AR, CH and filament submodules with images and NumPy instance masks (AR values mapped to NOAA numbers); H-alpha images included; May 2010–May 2024 core. Precursor (arXiv:2508.06892): AR drawn on HMI, CH on AIA 193, filaments on H-alpha; one image per day; 512 px at 1.1 R_sun (structure-mask resolution in V3 unverified) | SEPC forecasters in LabelMe (2010–2022: AR 4,070 days, CH 3,311, filament 1,746), later expanded with model labels plus human review; omits non-NOAA ARs, some polar CHs, small filaments; no agreement metric | CC BY 4.0; one 4.72 GB file |
| MAGFiLO (Ahmadzadeh et al., Sci. Data 11, 1031, 2024, doi:10.1038/s41597-024-03876-y) | Harvard Dataverse doi:10.7910/DVN/J6JNVK; COCO JSON with polygon, spine, bbox, chirality; 10,244 filaments on 958 GONG H-alpha images (1,593 annotation instances; repeats kept); 2011–2022 within 67 high-activity intervals, 6-hour cadence; images not included (URLs given) | 41 trained annotators, double-blind triplicate batches, review, expert final pass; chirality kappa 0.47–0.66; no segmentation IoU reported; skips faint/small filaments and beyond about ±70° | CC BY-NC 4.0; 65 MB |
| SuryaBench AR segmentation (Roy et al., Sci. Data 13, 712, 2026; HF doi:10.57967/hf/7278) | HDF5 [2, 4096, 4096] per hour: `intersection` = PIL map, `union_with_intersect` = ARs containing PILs; 2010/2011–2024; sample counts disagree across sources (109k–128k); WCS/orientation unverified | Fully automated HMI LOS thresholds (±50 G, size filter, dilation, intersection) | CC BY 4.0; 1.31 GB |
| DETACH (Liu & Shen, Zenodo 10.5281/zenodo.20461459; Sol. Phys. 301, 17, 2026) | SQLite with COCO-RLE masks in image plane and Carrington; AIA 193 + HMI; May 2010–Dec 2025; 12-hour cadence; mask grid unstated | Automated Mask R-CNN (training labels undocumented) plus tracking | CC BY 4.0; 62 MB zip |
| CATCH (Heinemann et al. 2019) | VizieR table of 707 non-polar CH parameters, 2010–2019; no boundaries (thresholds given, so boundaries can be regenerated) | Semi-automatic, user-tuned | Table only |
| CHRONNOS (Jarolim et al. 2021) | Training labels (reviewed SPoCA-CH) and 239 CATCH evaluation maps not released; pretrained weights available | — | GPL-3.0 code |
| HEK SPoCA / AAFDCC | `hpc_boundcc` polygons (SPoCA coarse, 4–48 vertices; AAFDCC 25–181, stopped mid-2017); `frm_humanflag=false` | Automated | — |

### New candidates

| Dataset | Feature | Labels | Fit |
|---|---|---|---|
| CHASM-SWPC (Beck et al., arXiv:2511.14044, 2025) | Coronal holes | SWPC forecasters' hand-drawn CH maps digitised with SAM + edits; 1,111/1,407 masks for 2017, 2019, 2022, 2024 on 4096 AIA/HMI grid; polarity and confidence; Google Drive; dataset licence unstated (paper CC BY-NC-SA) | Independent human CH labels in years outside 2012–2015, including the 2019 minimum: an out-of-sample test set |
| Reiss et al. 2024 (ApJS 271, 6) | Coronal holes | 29-image expert-annotated community benchmark | Too small to train on; good independent test |
| SPARDA (Zhang, Hao & Chen 2024, arXiv:2402.13502; data Zenodo 10.5281/zenodo.10717333) | Limb prominences, above-limb ARs | Hand-drawn 3-class masks on AIA 304, polar coordinates 4608×192, off-limb only; 128 images (first of each month, 2010-06 to 2021-01) | Only human pixel-level non-CH/AR set on AIA EUV; CC BY 4.0, 990 MB; invert polar transform to align |
| Solar Jet Hunter (Musset et al., A&A 688, A127, 2024) | Coronal jets | Zooniverse consensus rotated boxes and base points, 883 jets, AIA 304; conservancy.umn.edu/handle/11299/257209 (licence unverified) | Box-level; jets last minutes, so needs event-time frames |
| McCauley et al. 2015 (Sol. Phys. 290, 1703) | Filament eruptions | 904 human-classified events (AR/intermediate/quiescent/polar crown) with HEK boxes, 171/193/304 | Weak labels / evaluation list |
| Solar Demon (Kraaikamp & Verbeeck 2015) | Coronal dimmings | Algorithmic full-disk AIA 211 masks, 2010–now; bulk access unconfirmed | Weak labels; event-time frames |
| RibbonDB (Kazachenko et al. 2017) | Flare ribbons | Per-flare numbers only; masks (8× median AIA 1600 threshold) not distributed | Regenerate by rule; not independent |

No public human-drawn mask sets were found for sunspot umbra/penumbra, coronal bright
points, loops, plage, filament channels or EUV waves.
