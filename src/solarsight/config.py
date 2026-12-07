"""Typed loading of the YAML files in configs/."""

from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from solarsight.preprocessing.splits import SplitConfig

ModelT = TypeVar("ModelT", bound=BaseModel)
SelectionMetric = Literal["iou", "relaxed_f1"]
RegionLoss = Literal["dice", "tolerant_dice", "cldice"]
LossWeighting = Literal["pixels", "outputs"]


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PreprocessPaths(_Config):
    annotations: Path
    frame_store: Path
    manifest: Path
    rejected_reports: Path
    degradation_table: Path
    output_root: Path
    splits_dir: Path
    qc_dir: Path


class QCConfig(_Config):
    expected_size: int = 4096
    center_tolerance_px: float = 50.0
    radius_range: tuple[float, float] = (1550.0, 1650.0)
    cdelt_range: tuple[float, float] = (0.598, 0.602)
    expected_quality_bits: list[int] = [30]
    # QUALITY bits that make a frame unavailable. Empty until the bits seen in the
    # data are looked up (LMSAL SDOD0019) and the flagged frames reviewed.
    exclude_quality_bits: list[int] = []
    # Frames (frame-store relative paths) excluded by hand.
    exclude_frames: list[str] = []
    # Decisions from the frame review app (app/frame_review.py); rejected frames are excluded.
    review_file: Path | None = None
    # Flags that make a frame unavailable. unknown_byte_scaling: a Helioviewer file made with
    # a jp2gen setup whose byte scaling isn't known (intensity.frame_scaling).
    exclude_flags: list[str] = [
        "header_size", "header_center", "header_radius", "sha256_mismatch", "missing_pixels",
        "unknown_byte_scaling",
    ]
    rolling_window_days: float = 27.0
    outlier_z: float = 4.0
    saturation_flag_fraction: float = 0.005
    # A frame is flagged when its inversion ratio differs from the median of its
    # (channel, level) group by more than this fraction.
    inversion_tolerance: float = 0.10


class LabelQCConfig(_Config):
    contrast_max_radius: float = 0.95
    coronal_hole_max_contrast: float = 0.9
    active_region_min_contrast: float = 1.1
    max_vertex_radius: float = 1.3
    # Added to every vertex in the annotated frame's pixels (x, y) before registration.
    # Leave at zero until the offset estimate in the QC report has been reviewed.
    global_offset_px: tuple[float, float] = (0.0, 0.0)
    offset_search_px: int = 16  # canonical pixels at cache resolution


class IntensityConfig(_Config):
    # Window where level-1.0 and level-1.5 frames are interleaved; used to fit the
    # per-channel quantile map from level 1.0 onto level 1.5.
    harmonization_start: str = "2012-04-01"
    harmonization_end: str = "2012-09-01"
    floor_percentile: float = 99.0
    ceil_percentile: float = 1.0
    # Clip limits are relaxed until at most this fraction of on-disk pixels is clipped.
    max_clip_fraction: float = 0.01
    # A channel is harmonised only if its level-1.0 and level-1.5 quantiles (5-95 %)
    # differ by more than this many bytes.
    harmonization_min_shift_bytes: float = 3.0
    calibration_version: int = 10  # aiapy table version (degradation metadata only)


class PreprocessConfig(_Config):
    name: str = Field(min_length=1)
    paths: PreprocessPaths
    cache_size: int = Field(default=1024, gt=0)
    wavelengths: list[int]
    merge_window_seconds: float = 60.0
    qc: QCConfig = QCConfig()
    labels: LabelQCConfig = LabelQCConfig()
    intensity: IntensityConfig = IntensityConfig()
    splits: SplitConfig


class AugmentationConfig(_Config):
    flip_horizontal: float = 0.5
    flip_vertical: float = 0.5
    rotation_degrees: float = 10.0
    radius_scale_jitter: float = 0.02
    channel_offset: float = 0.1  # z-score units


class ExtraCache(_Config):
    """A further cache trained on together with ``DataConfig.cache`` (combined training)."""

    cache: Path
    # This cache's label features -> the model outputs they train. A feature not listed trains
    # the output of the same name, sharing it with the other caches' labels for that feature;
    # e.g. {coronal_hole: coronal_hole_nssc} gives this cache's CH labels an output of its own.
    rename: dict[str, str] = {}


class DataConfig(_Config):
    cache: Path
    # Caches whose samples join every split of ``cache`` (one model trained on several label
    # sets at once). They must normalise inputs exactly as ``cache`` does (checked when the
    # dataset is built). ``features`` names the model outputs; a sample trains only the
    # outputs its cache has labels for, and validation weights every cache equally
    # (evaluate.balanced_metric).
    extra_caches: list[ExtraCache] = []
    image_size: int = Field(default=512, gt=0)
    features: list[str] = ["coronal_hole", "active_region"]
    input_max_radius: float = 1.1
    fill_value: float = 0.0
    loss_max_radius: float = 1.0
    geometry_channel: bool = True
    availability_planes: bool = True
    # Restrict the input to these channels (others are always treated as missing), e.g.
    # [193] for an SCSS-Net-style single-channel baseline. None: all channels.
    use_wavelengths: list[int] | None = None
    channel_dropout: float = Field(default=0.3, ge=0, lt=1)
    exclude_flagged_labels: bool = False
    # Features labelled by several annotators (label_votes.json in the cache): "mean" -> soft
    # target = fraction of annotators marking the pixel;
    # "majority" -> 1 where at least half do; "union" -> any annotator (labels.json).
    # Features without votes always use labels.json.
    annotator_votes: Literal["mean", "majority", "union"] = "mean"
    # Features whose annotators were told to ignore the limb: loss and metrics are restricted
    # to pixels within this heliographic longitude of the central meridian (degrees), e.g.
    # {feature: 70}.
    label_max_cmd_deg: dict[str, float] = {}
    augmentation: AugmentationConfig = AugmentationConfig()


def load_config(path: str | Path, model: type[ModelT]) -> ModelT:
    with open(path, encoding="utf-8") as file:
        return model.model_validate(yaml.safe_load(file))


class TrainConfig(_Config):
    seed: int = 42
    # Upper bound only: training normally ends through the plateau rule below.
    max_epochs: int = Field(default=400, gt=0)
    batch_size: int = Field(default=16, gt=0)
    # Gradients from this many batches are averaged before each optimizer step, so the
    # effective batch is batch_size x grad_accum_steps (BatchNorm still sees batch_size).
    grad_accum_steps: int = Field(default=1, gt=0)
    # Clip the global gradient norm to this before each optimizer step (None: no clipping).
    # Guards against loss spikes from a few large-gradient batches (Pascanu et al. 2013).
    grad_clip_norm: float | None = Field(default=None, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    warmup_epochs: int = Field(default=3, ge=0)
    num_workers: int = Field(default=4, ge=0)
    # Batches each data worker prepares ahead (PyTorch default 2). Every prefetched batch sits
    # in shared memory: at 1024 px a batch of 16 is ~1.1 GB, so 8 workers x 2 = ~18 GB of RAM.
    prefetch_factor: int = Field(default=2, gt=0)
    mixed_precision: bool = True
    # torch.compile the training forward pass (GPU only). Validation, image logging and
    # checkpoints use the uncompiled module, which shares the same weights.
    compile_model: bool = True
    # Keep the model and its inputs in channels-last memory layout (faster convolutions on
    # tensor-core GPUs; compiled ResNet-34 U-Net on an RTX A6000: -12% step time at 1024 px,
    # -30% at 512 px). Off by default so runs trained before this option evaluate exactly as
    # they did; configs/train*.yaml turn it on.
    channels_last: bool = False
    # The validation mean IoU is smoothed with a rolling mean over this many epochs
    # before the learning-rate and stopping rules look at it.
    smooth_epochs: int = Field(default=5, gt=0)
    # Learning rate x lr_factor when the smoothed score hasn't improved for lr_patience epochs.
    lr_patience: int = Field(default=12, gt=0)
    lr_factor: float = Field(default=0.5, gt=0, lt=1)
    min_lr: float = Field(default=1e-6, ge=0)
    # Stop when the best smoothed score of the last stop_window epochs is not at least
    # stop_min_delta better than the best before that window.
    stop_window: int = Field(default=30, gt=0)
    stop_min_delta: float = Field(default=0.002, ge=0)
    # Where run directories are created (runs/<name>/).
    runs_dir: Path = Path("runs")
    # Log prediction overlays for fixed validation samples every N epochs.
    image_every: int = Field(default=5, gt=0)
    image_samples: int = Field(default=6, gt=0)
    # Thresholds evaluated on the probability maps; the best per feature on
    # validation is also reported on test, next to 0.5.
    thresholds: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # Boundary-tolerant metrics: a predicted pixel within this many pixels (at the training
    # image size) of a labelled one counts as correct, and vice versa. None: not computed.
    relaxed_tolerance_px: int | None = Field(default=None, ge=1)
    # Validation score for checkpoint selection, the plateau rules and threshold choice:
    # mean over features of the per-image IoU, or of the per-image tolerant F1 (needs
    # relaxed_tolerance_px). A mapping {feature: metric} scores each output by its own metric
    # (unlisted features: iou), for a model with outputs judged differently, e.g. tolerant F1
    # for a thin feature and IoU for coronal holes.
    selection_metric: SelectionMetric | dict[str, SelectionMetric] = "iou"
    # Loss = BCE + a region term (solarsight.training.losses.segmentation_loss). How a
    # multi-output model's outputs share it: "pixels" weighs each output by its share of the
    # labels (in SCSS+NSSC training, the NSSC output carries most of the loss); "outputs"
    # weighs them equally.
    loss_weighting: LossWeighting = "pixels"
    # Region term per output (unlisted outputs: dice, the DML1 Dice loss). tolerant_dice:
    # Dice in which predicted and labelled pixels within loss_tolerance_px of each other
    # overlap; cldice: (1 - cldice_weight) x Dice + cldice_weight x clDice (Shit et al. 2021),
    # with cldice_iterations soft erosions (at least the widest structure's half-width in
    # pixels).
    region_loss: dict[str, RegionLoss] = {}
    loss_tolerance_px: int = Field(default=1, ge=1)
    cldice_iterations: int = Field(default=5, ge=1)
    cldice_weight: float = Field(default=0.5, gt=0, le=1)

    @model_validator(mode="after")
    def relaxed_needs_tolerance(self):
        metrics = (self.selection_metric.values() if isinstance(self.selection_metric, dict)
                   else [self.selection_metric])
        if "relaxed_f1" in metrics and self.relaxed_tolerance_px is None:
            raise ValueError("selection_metric relaxed_f1 needs relaxed_tolerance_px")
        return self

    def selection_keys(self, features: list[str]) -> dict[str, str]:
        """The selection metric of each feature."""
        if isinstance(self.selection_metric, str):
            return {feature: self.selection_metric for feature in features}
        return {feature: self.selection_metric.get(feature, "iou") for feature in features}

    @property
    def selection_name(self) -> str:
        """The validation score's name in logs and history.csv (val_mean_<name>): the metric,
        or "score" when it is set per feature."""
        return self.selection_metric if isinstance(self.selection_metric, str) else "score"
    # Channel subsets for the test-time ablation (others are treated as missing).
    ablation_subsets: dict[str, list[int]] = {
        "all": [94, 131, 171, 193, 211, 304, 335],
        "193_only": [193],
        "171_only": [171],
        "211_only": [211],
        "171_193_211": [171, 193, 211],
        "without_94_335": [131, 171, 193, 211, 304],
    }


class NsscCacheConfig(_Config):
    """A cache of NSSC coronal-hole masks on the daily-sweep AIA frames, in the
    training-cache layout (preprocessing.nssc_cache)."""

    name: str = Field(min_length=1)
    masks: Path  # NSSC "Situation Awareness Dataset/CH/CH_npy" (AIAYYYYMMDD_HHMM_0193.npy)
    frames_cache: Path  # daily cache whose frames the masks are put on (images hard-linked)
    train_cache: Path  # the frames cache's normalisation must equal this cache's
    output_root: Path
    splits_dir: Path
    splits: SplitConfig
    max_gap_hours: float = Field(default=12.0, gt=0)  # mask time to frame time


class TrackingConfig(_Config):
    """Rules for following coronal holes from day to day (solarsight.tracking; the reasoning
    and the measurements behind each default are in notes/ProjectReport.md, coronal-hole
    tracking)."""

    # What a hole is (tracking.objects)
    min_area_msh: float = Field(default=500.0, ge=0)  # area at mu >= core_mu
    core_mu: float = Field(default=0.3, gt=0, lt=1)
    polar_lat: float = Field(default=70.0, gt=0, le=90)  # a region reaching this is polar
    cap_lat: float = Field(default=60.0, gt=0, le=90)  # poleward of this joins the cap
    # Matching (tracking.grid: Carrington cells)
    grid_step_deg: float = Field(default=0.5, gt=0)
    rotation: Literal["carrington", "howard"] = "carrington"
    covisible_mu: float = Field(default=0.2, ge=0, lt=1)  # cells compared: mu above on both days
    link_fraction: float = Field(default=0.2, gt=0, le=1)  # shared / smaller co-visible area
    link_min_msh: float = Field(default=50.0, ge=0)
    # Missed days
    faint_probability: float = Field(default=0.35, gt=0, lt=1)
    faint_fraction: float = Field(default=0.5, gt=0, le=1)
    well_in_view: float = Field(default=0.7, gt=0, le=1)  # share of the outline at core_mu
    max_misses: int = Field(default=2, ge=1)  # well-in-view misses that end a track
    max_unseen: int = Field(default=5, ge=1)  # observed days without it (faint included)
    max_gap_days: int = Field(default=7, ge=1)  # a longer data gap ends every hole track
    max_merge_days: int = Field(default=5, ge=1)  # merged longer: the smaller ones end
    rejoin_days: int = Field(default=3, ge=0)  # a split piece rejoining sooner: not a hole
    cap_absent_days: int = Field(default=54, ge=1)  # pole-facing days without a cap
    # Birth and death
    rotated_in_fraction: float = Field(default=0.5, gt=0, le=1)  # of the outline at mu < 0.2
    emerged_fraction: float = Field(default=0.7, gt=0, le=1)  # of the outline in view at core_mu
    abrupt_ratio: float = Field(default=3.0, gt=1)  # last area over the track's smallest
    transient_observations: int = Field(default=3, ge=1)
    # Day quality (channels used out of 7)
    min_channels: int = Field(default=4, ge=1)  # fewer, or no 193 Å: degraded
    usable_channels: int = Field(default=2, ge=1)  # fewer: the day is skipped
