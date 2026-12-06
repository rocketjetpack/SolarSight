# SolarSight

Machine-learning segmentation of solar corona structures in SDO/AIA imagery, plus scientific
and artistic visualization of what the model finds.

SolarSight has two goals:

1. **Science:** train a model that finds and segments solar structures in Solar Dynamics
   Observatory (SDO) Atmospheric Imaging Assembly (AIA) images. It starts with **coronal
   holes** (AIA 193 Å) and moves on to **active regions** (AIA 171 Å).
2. **Visualization:** turn the detections into compelling images, such as solar portraits,
   feature maps, views of model uncertainty, and an interactive atlas of observed features.

> **Status:** data ingest, preprocessing, training and evaluation work end to end for coronal
> holes and active regions (SCSS-Net labels) and filaments (MAGFiLO labels). Where the models
> stand and what limits them: `notes/TrainingStatus.md`. See
> [Project status](#project-status).

---

## Contents

- [Project status](#project-status)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Data: SCSS-Net annotations](#data-scss-net-annotations)
- [The SolarAnnotation schema](#the-solarannotation-schema)
- [Usage](#usage)
- [Configuration](#configuration)
- [Modeling approach](#modeling-approach)
- [Development](#development)
- [Roadmap](#roadmap)
- [Acknowledgements and data credits](#acknowledgements-and-data-credits)
- [License](#license)

---

## Project status

| Component | Location | Status |
|---|---|---|
| SCSS-Net annotation ingest and validation | `src/solarsight/data/scss_net_ingest.py` | Implemented |
| Annotation data contract (Pydantic) | `src/solarsight/models/annotations.py` | Implemented |
| Bulk conversion script | `scripts/convert_scss_net.py` | Implemented |
| Annotation and image overlay exploration | `notebooks/explore_scss_net.ipynb` | Implemented |
| U-Net model builder (segmentation-models-pytorch) | `src/solarsight/models/unet.py` | Implemented |
| BCE + Dice (semimetric) loss, masked per feature | `src/solarsight/training/losses.py` | Implemented |
| AIA image retrieval (Helioviewer) | `src/solarsight/data/scss_net_images.py`, `scripts/fetch_scss_net_images.py` | Implemented |
| Preprocessing: registration, calibration, labels, QC, splits | `src/solarsight/preprocessing/`, `scripts/preprocess_scss_net.py` | Implemented |
| Frame QC review app (Streamlit) | `app/frame_review.py` | Implemented |
| Dataset / dataloader | `src/solarsight/data/dataset.py` | Implemented |
| Training loop (resumable, TensorBoard) | `src/solarsight/training/`, `scripts/train.py` | Implemented |
| Evaluation and diagnostics | `src/solarsight/analysis/`, `scripts/compare_runs.py`, `scripts/diagnose_runs.py` | Implemented |
| Inference on unlabelled dates | `scripts/daily_inference.py` (`analysis.diagnostics.predict`) | Implemented |
| MAGFiLO filament labels and cache | `src/solarsight/data/magfilo.py`, `src/solarsight/preprocessing/filament_cache.py` | Implemented |
| Visualization: network diagram, activations, overlays | `src/solarsight/visualization/` | Implemented |
| Data-art toolkit | `src/solarsight/art/`, `art/` | Implemented |
| Feature atlas and inference app | `outputs/atlas/` | Not started |

`configs/preprocess.yaml`, `configs/data*.yaml` and `configs/train*.yaml` are loaded by
`solarsight.config`; `configs/model_unet.yaml` by `models.unet.load_model_config`.

---

## Repository layout

```text
solarsight/
├── app/
│   └── frame_review.py         # Streamlit review of QC-flagged frames
├── configs/
│   ├── data.yaml               # Image size, target feature, normalization, splits
│   ├── model_unet.yaml         # U-Net architecture and encoder
│   └── train.yaml              # Optimizer and training hyperparameters
├── data/                       # Most of this is git-ignored (see below)
│   ├── sources/scss-net/       # Git submodule: upstream SCSS-Net repository
│   ├── annotations/            # Generated: validated SolarSight JSON annotations
│   │   ├── ar/                 #   Active regions (AIA 171 Å)
│   │   ├── ch/                 #   Coronal holes (AIA 193 Å)
│   │   └── reports/            #   Rejected-record reports from ingest
│   ├── raw/helioviewer/aia/    # Generated: Helioviewer JP2 frames + JSON sidecars
│   ├── manifests/              # Generated: annotation-to-frame manifest (JSON Lines)
│   ├── calibration/            # Pinned aiapy degradation table (committed)
│   ├── processed/scss_net_v2/  # Generated: preprocessed training cache
│   └── splits/                 # Generated: train/validation/test sample ids
├── notebooks/
│   └── explore_scss_net.ipynb  # SCSS-Net exploration and overlay validation
├── notes/
│   └── GeneralNotes.md         # Design notes and dated work log
├── scripts/
│   └── convert_scss_net.py     # Bulk SCSS-Net → SolarSight JSON conversion
├── src/solarsight/
│   ├── data/                   # Ingest, downloads, frame store, dataset
│   ├── preprocessing/          # Registration, intensity, labels, QC, splits, caches
│   ├── models/                 # Data contracts and network definitions
│   ├── training/               # Losses, metrics, training loop
│   ├── analysis/               # Evaluation, diagnostics, prediction
│   ├── visualization/          # Network diagram, activations, overlays
│   └── art/                    # Data-art toolkit (see .claude/skills/data-art)
├── tests/
├── checkpoints/  experiments/  outputs/  docs/   # Reserved for later stages
└── pyproject.toml
```

`data/raw/`, `data/processed/`, `data/manifests/`, `data/annotations/` and all
`*.fits`, `*.fits.gz` and `*.jp2` files are git-ignored. You regenerate them locally. You
don't commit them.

---

## Getting started

### Prerequisites

- Python **3.11 or 3.12** (`requires-python = ">=3.11,<3.13"`). Development uses 3.12.
- [uv](https://docs.astral.sh/uv/) for environment and dependency management.
- Git, with submodule support.
- Optional: a CUDA-capable GPU for training. PyTorch is a core dependency.

### Install

```bash
# Clone with the SCSS-Net submodule
git clone --recurse-submodules git@github.com:rocketjetpack/SolarSight.git
cd SolarSight

# If you already cloned without submodules:
git submodule update --init --recursive

# Create the environment and install SolarSight (editable) with its dependencies
uv sync

# Include the development tools (pytest, ruff, mypy, JupyterLab, ...)
uv sync --extra dev
```

If you need local environment variables, copy `.env.example` to `.env`. Git ignores `.env`.

---

## Data: SCSS-Net annotations

SolarSight's first training labels come from **SCSS-Net**
([paper](https://doi.org/10.1093/mnras/stab2536), [arXiv](https://arxiv.org/abs/2109.10834),
[repository](https://github.com/space-lab-sk/scss-net)). It is a published set of
hand-curated polygon annotations for solar active regions and coronal holes. The repository
is a git submodule at `data/sources/scss-net/`.

SCSS-Net ships annotations only. **It doesn't include SDO imagery.** You fetch the matching
images separately. The exploration notebook uses the
[Helioviewer API](https://api.helioviewer.org/docs/v2/).

### Source archives

| Archive | Feature | AIA wavelength | Polygon marker |
|---|---|---|---|
| `data/sources/scss-net/data/ar_custom.zip` | Active region | 171 Å | `AR:` |
| `data/sources/scss-net/data/ch_custom.zip` | Coronal hole | 193 Å | `CH:` |

Each archive holds one `.txt` file per observation, named like
`2012_01_03__00_00_12_34__SDO_AIA_AIA_171.txt`:

```text
DATE: 2012-01-03 00:00:12.340
RADIUS: 1625.8715275062357

CH: 0
  2024.4561 2315.031
  2092.8407 2512.1392
  ...
CH: 1
  ...
```

- `DATE` is the observation time. It has no time zone, and SolarSight interprets it as
  **UTC**.
- `RADIUS` is the apparent solar-disk radius, in pixels.
- Each `CH:`/`AR:` block is one polygon, given as `x y` vertex pairs.
- Coordinates are in **4096 × 4096** pixel space. Scale them for other resolutions; for
  example, multiply by 0.25 for a 1024 × 1024 Helioviewer image.

### Ingest and validation

`solarsight.data.scss_net_ingest` reads the TXT files **directly from the ZIP archives**.
It never extracts or modifies the originals. It parses and validates each file, then
converts it into a `SolarAnnotation` model. It checks that:

- the archive name is one of the supported archives, and every member sits in the
  expected directory;
- the wavelength in the filename matches the archive (171 Å for AR, 193 Å for CH);
- `DATE` and `RADIUS` each appear exactly once, and `RADIUS` is a finite positive number;
- polygon markers match the archive (no `CH:` blocks inside the AR archive) and polygon IDs
  are unique;
- every coordinate is a finite number, and no coordinates appear before a polygon header;
- each polygon has **at least 3 vertices**, and each observation has **at least 1
  polygon**.

**Rejection policy:** if any part of an observation fails validation, the whole
observation is dropped. SolarSight doesn't repair it or drop only the bad polygon. A
feature that is visible but unlabelled would teach the model to call it background. A file
with zero polygons is ambiguous: it could mean "no feature present" or "not labelled", so
it is excluded too. See `notes/GeneralNotes.md` for the reasoning.

Current ingest results:

| Archive | Source records | Converted | Rejected | Rejection reasons |
|---|---:|---:|---:|---|
| `ar_custom.zip` | 533 | 528 | 5 | Polygons with fewer than 3 vertices |
| `ch_custom.zip` | 537 | 525 | 12 | 4 with fewer than 3 vertices; 8 with no polygons |
| **Total** | **1070** | **1053** | **17** | |

Rejected records are written to `data/annotations/reports/<archive>_invalid.json`, with the
file name, error type and message for each.

---

## The SolarAnnotation schema

`solarsight.models.annotations.SolarAnnotation` is the contract that every downstream
stage (rasterization, training, evaluation) relies on. The models are strict: unknown
fields are rejected, NaN and infinity are not allowed, and timestamps must include a time
zone.

```jsonc
{
  "schema_version": "1.0",
  "source": {
    "repository": "scss-net",
    "archive": "ar_custom.zip",
    "original_file": "ar_custom/2012_01_03__00_00_12_34__SDO_AIA_AIA_171.txt"
  },
  "observation": {
    "timestamp": "2012-01-03T00:00:12.340000Z",   // timezone-aware, UTC
    "observatory": "SDO",
    "instrument": "AIA",
    "wavelength_angstrom": 171
  },
  "image_geometry": {
    "width": 4096,
    "height": 4096,
    "solar_radius_pixels": 1625.8715275062357
  },
  "coordinate_system": {
    "type": "image_pixel",
    "origin": "upper_left",                          // upper_left | lower_left | unknown
    "indexing": "unknown",                           // zero_based | one_based | unknown
    "convention_validation_status": "sample_validated"
  },
  "feature_type": "active_region",                   // active_region | coronal_hole
  "polygons": [
    { "source_id": 0, "vertices": [[2024.4561, 2315.031], [2092.8407, 2512.1392], "..."] }
  ]
}
```

**Coordinate conventions.** An upper-left origin was confirmed by overlaying sample
annotations on Helioviewer imagery in the exploration notebook, so it is recorded as
`sample_validated`. Whether pixels are indexed from 0 or 1 isn't known yet, so `indexing`
is `"unknown"`. Code that rasterizes masks should read these fields rather than assume a
convention.

---

## Usage

### Convert SCSS-Net archives to SolarSight JSON

Run the script from the repository root; it uses relative paths.

```bash
uv run python scripts/convert_scss_net.py
```

It writes one JSON file per valid observation to `data/annotations/{ar,ch}/` and a
rejection report to `data/annotations/reports/`, then prints converted and rejected counts
for each archive.

### Use the ingest API directly

```python
from solarsight.data.scss_net_ingest import IngestionIssue, iter_scss_net_annotations

issues: list[IngestionIssue] = []

for annotation in iter_scss_net_annotations(
    "data/sources/scss-net/data/ch_custom.zip",
    on_invalid="skip",   # or "raise" (default) to stop at the first invalid record
    issues=issues,       # required when on_invalid="skip"
):
    print(annotation.observation.timestamp, len(annotation.polygons))

print(f"{len(issues)} records rejected")
```

### Load and re-validate converted annotations

```python
from pathlib import Path

from solarsight.models.annotations import SolarAnnotation

for feature_dir in ("ar", "ch"):
    files = sorted(Path("data/annotations", feature_dir).glob("*.json"))
    annotations = [
        SolarAnnotation.model_validate_json(p.read_text(encoding="utf-8")) for p in files
    ]
    print(f"{feature_dir.upper()}: {len(annotations)} records validated")
```

### Explore annotations against real imagery

```bash
uv run --extra dev jupyter lab notebooks/explore_scss_net.ipynb
```

The notebook picks a random annotation and requests the matching 1024 × 1024 AIA image from
Helioviewer, which needs internet access. It then overlays the scaled polygons on the image
and converts the record into the `SolarAnnotation` format.

### Train and evaluate

```bash
uv run python scripts/train.py --name unet_7ch_scratch      # configs/data.yaml + train.yaml
uv run python scripts/compare_runs.py                        # runs/*/metrics.json side by side
```

---

## Configuration

| File | Key settings |
|---|---|
| `configs/preprocess.yaml` | 1024 px cache, 7 EUV channels, QC thresholds, aiapy table, month-block splits with a 7-day buffer |
| `configs/data.yaml` | 512 px training input, 15 channels (7 EUV + geometry + 7 availability planes), CH + AR outputs with masked loss, channel dropout, augmentation |
| `configs/model_unet.yaml` | U-Net, ResNet-34 encoder, 15 input channels, 2 output classes, raw logits (checked by `models.unet.load_model_config`) |
| `configs/train.yaml` | seed 42, batch 16, LR 1e-3 (halved after 12 flat epochs), weight decay 1e-4, bf16 mixed precision, `torch.compile`, channels-last; up to 400 epochs, normally ended by a 30-epoch plateau rule |
| `configs/data_filament.yaml`, `configs/train_filament*.yaml` | the filament (MAGFiLO) model, selected on boundary-tolerant F1 |

---

## Modeling approach

1. **Image retrieval (done).** For each annotation, Helioviewer JP2 frames for all 7 AIA
   EUV channels at the annotation time (`scripts/fetch_scss_net_images.py`).
2. **Preprocessing (done, `scripts/preprocess_scss_net.py`).**
   - Register every frame from its own header (some 2012 frames are level 1.0) to a
     1024 px grid: disk centred, north up, fixed radius 400 px.
   - Polygons use an upper-left origin with no flip (validated on all 1,053 labels) and
     are stored in disk-normalised coordinates, rasterised at load time.
   - Intensity, relative per image: invert Helioviewer's byte scaling to DN/s (checked
     frame by frame against the header mean), quantile-map level-1.0 files onto level 1.5,
     take log10 of brightness relative to the frame's on-disk median, clip to consistent
     per-channel limits, z-score with training statistics. Applied at load time as a
     per-frame lookup table. aiapy degradation factors are kept as metadata only.
   - Labels: per-polygon checks and a label-offset estimate (correction off by default).
   - QC flags (header, QUALITY bits, MISSVALS, sha256, inversion ratio, brightness
     outliers, saturation) and contact sheets in `outputs/qc/`. QUALITY bits follow the
     JSOC keyword document (AIA02840 Rev. K, Appendix 3); instrument-level problems
     (missing pixels, ISS loop open, calibration images, ...) are excluded automatically.
   - Flagged frames are reviewed in `streamlit run app/frame_review.py` (accept/reject,
     saved to `data/qc_review/`); `python scripts/preprocess_scss_net.py --apply-review`
     applies decisions and exclusion rules to the cache without rebuilding it.
   - Annotations rejected at ingest are never used.
3. **Splits (done).** Two-month validation and test blocks per year, rotated across
   seasons, with a 7-day buffer.
4. **Model.** U-Net on 7 EUV channels + a geometry channel + 7 availability planes, with
   channel dropout, and one output per feature (coronal hole, active region). The loss
   (`training.losses.bce_dice_loss`) is masked for features a sample has no label for.
5. **Evaluation and visualization.** Compute IoU and Dice against the held-out
   annotations, map uncertainty, and build the feature atlas.

---

## Development

```bash
uv sync --extra dev

uv run pytest              # run tests (testpaths=tests, pythonpath=src)
uv run pytest --cov=solarsight
uv run ruff check .        # lint: pycodestyle, pyflakes, isort, pyupgrade; line length 100
uv run mypy src
```

The project log in `notes/GeneralNotes.md` records design decisions, with dates. Add to it
when you make a choice that affects the data or the model.

---

## Roadmap

- [x] Explore SCSS-Net and validate annotation overlays on AIA imagery
- [x] Define the `SolarAnnotation` data contract
- [x] Ingest and validate all SCSS-Net AR and CH annotations (1053 records)
- [ ] Unit tests for the SCSS-Net ingest pipeline (`tests/test_scss_net_ingest.py` is empty)
- [x] AIA image download and caching for each annotation
- [x] Polygon → mask rasterization with solar-disk masking
- [x] Dataset manifests and temporal train/validation/test splits
- [x] Config-driven model, dataset and training loop (TensorBoard tracking)
- [x] Coronal-hole segmentation baseline and evaluation
- [x] Active-region segmentation
- [x] Filament segmentation (MAGFiLO labels)
- [ ] Visualizations: solar portraits, feature maps, uncertainty maps
- [ ] Interactive solar atlas and Streamlit inference app

---

## Acknowledgements and data credits

- **SCSS-Net**: Mackovjak, Š., Harman, M., Maslej-Krešňáková, V., & Butka, P. (2021).
  *SCSS-Net: solar corona structures segmentation by deep learning.* Monthly Notices of
  the Royal Astronomical Society, 508(3), 3111–3124.
  <https://doi.org/10.1093/mnras/stab2536>
- **SDO/AIA**: data courtesy of NASA/SDO and the AIA science team.
- **Helioviewer**: imagery retrieved through the [Helioviewer.org](https://helioviewer.org) API.
- Built with [SunPy](https://sunpy.org), [Astropy](https://www.astropy.org),
  [PyTorch](https://pytorch.org) and
  [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).

---

## License

SolarSight's code is released under the MIT License, as declared in `pyproject.toml`.

The SCSS-Net submodule is distributed under **GPL-3.0** by its authors. The JSON
annotations generated from it in `data/annotations/` are derived from that dataset. They
are not committed to this repository. Check the upstream license before you redistribute
them.
