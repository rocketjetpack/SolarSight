"""PyTorch dataset over the preprocessed SCSS-Net cache.

Each item is a dict:

- image      (C + 1 + C, H, W) float32, by default 15 channels:
             * 7 normalised EUV channels (fixed order 94, 131, 171, 193, 211, 304,
               335): log10 of brightness relative to the frame's on-disk median,
               clipped to consistent per-channel limits and z-scored with
               training-set statistics;
             * the geometry channel mu = cos(angle from disk centre), 0 off-disk;
             * 7 availability planes, 1 where the channel is present (after QC and
               channel dropout), 0 where it is missing or dropped.
             Pixels beyond ``input_max_radius`` and missing or dropped channels
             hold ``fill_value``.
- target     (F, H, W) float32: one mask per feature (coronal_hole, active_region,
             filament). For features with several annotators (label_votes.json), the
             fraction of annotators marking each pixel by default (``annotator_votes``).
- loss_mask  (F, H, W) float32: 1 where the loss applies. A feature without a
             label in this sample is masked out entirely; pixels beyond
             ``loss_max_radius`` (e.g. off-limb parts of AR polygons) and pixels
             labelled as both CH and AR are masked out. For features in
             ``label_max_cmd_deg`` (labels that leave out the limb), pixels farther than
             that from the central meridian are masked out too (B0 from the sample time).
- available  (C,) bool: channels present after QC and channel dropout.
- sample_id  str

With ``DataConfig.extra_caches``, ``build_dataset`` returns a ``CombinedDataset``: the samples
of every cache, each target channel being a model output (``DataConfig.features``) filled from
whichever of the sample's cache features trains it (``ExtraCache.rename``); outputs its cache
doesn't label are masked out of the loss like any missing label.

Normalisation is a per-frame 256-entry lookup table built from constants stored
in the cache, so changing it never requires re-running the preprocessing.
"""

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset

from solarsight.config import DataConfig
from solarsight.preprocessing.geometry import (
    canonical_center,
    central_meridian_distance,
    mu_grid,
    radius_grid,
)
from solarsight.preprocessing.intensity import (
    ChannelNorm,
    HelioviewerScaling,
    build_lut,
    scaling_from_columns,
)
from solarsight.preprocessing.labels import rasterize

# NumPy asks the kernel for transparent huge pages (madvise) for every array over 4 MB. With
# little free memory (the page cache holds the training caches) each such request can stall in
# kernel memory compaction: on 2026-12-03, during two training runs, a sample took 353 ms
# (302 ms of it in the kernel) against 62 ms without the request, and epochs ran 3-5x slower
# until memory freed up. Huge pages gave no speed-up when nothing stalled (62-77 ms either
# way), so they are turned off for every process that loads samples, and so for the DataLoader
# workers forked from it. Same as NUMPY_MADVISE_HUGEPAGE=0.
np._core.multiarray._set_madvise_hugepage(False)

# Metadata that fixes what the model's input values mean: caches combined in one dataset, or a
# model scored on another cache, must agree on all of it.
INPUT_CONSTANTS = ("normalization", "harmonization", "wavelengths", "cache_size",
                   "canonical_radius_fraction")


def input_constants(metadata: dict) -> dict:
    """The input-defining part of a cache's preprocess_config.json."""
    return {key: metadata.get(key) for key in INPUT_CONSTANTS}


class CacheReader:
    """Read access to a cache directory written by preprocessing.cache.build_cache."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.metadata = json.loads((self.cache_dir / "preprocess_config.json").read_text())
        if self.metadata.get("cache_format_version", 1) < 2:
            raise ValueError(f"{self.cache_dir}: cache format < 2; rebuild the cache")
        self.wavelengths: list[int] = self.metadata["wavelengths"]
        self.cache_size: int = self.metadata["cache_size"]
        self.norms = {
            int(w): ChannelNorm(**n) for w, n in self.metadata["normalization"].items()
        }
        self.harmonization = {
            int(w): m for w, m in self.metadata.get("harmonization", {}).items()
        }
        self.samples = pd.read_parquet(self.cache_dir / "samples.parquet")
        self.labels: dict[str, dict[str, list]] = json.loads(
            (self.cache_dir / "labels.json").read_text()
        )
        # Per-annotator polygons for multiply annotated features (labels.json holds their
        # union): {sample_id: {feature: [[polygon, ...] per annotator]}}.
        votes = self.cache_dir / "label_votes.json"
        self.votes: dict[str, dict[str, list]] = (
            json.loads(votes.read_text()) if votes.exists() else {}
        )
        self.luts = self._build_luts()
        self._images = None

    def lut(self, wavelength: int, level: float, median_byte: float,
            scaling: HelioviewerScaling | None = None) -> np.ndarray:
        """Normalisation table for one frame: byte -> model value. ``scaling``: the frame's
        own byte scaling (early Helioviewer files), None for the channel's standard one; the
        level-1.0 harmonisation maps standard bytes only."""
        harmonization = None
        if scaling is None and level == 1.0 and self.harmonization.get(wavelength) is not None:
            harmonization = np.asarray(self.harmonization[wavelength])
        return build_lut(wavelength, median_byte, self.norms[wavelength], harmonization,
                         scaling)

    @staticmethod
    def scaling(row, wavelength: int) -> HelioviewerScaling | None:
        """A sample row's byte scaling for one channel (None: standard, also for caches built
        before per-frame scalings, which have no scale_* columns)."""
        def get(name):
            return getattr(row, f"{name}_{wavelength}", None)
        return scaling_from_columns(get("scale_kind"), get("scale_low"), get("scale_high"))

    def _build_luts(self) -> np.ndarray:
        luts = np.zeros((len(self.samples), len(self.wavelengths), 256), dtype=np.float32)
        for row in self.samples.itertuples():
            for c, wavelength in enumerate(self.wavelengths):
                median = getattr(row, f"median_byte_{wavelength}")
                if np.isfinite(median):
                    level = getattr(row, f"level_{wavelength}")
                    luts[row.sample_index, c] = self.lut(wavelength, level, median,
                                                         self.scaling(row, wavelength))
        return luts

    @property
    def images(self) -> np.ndarray:
        # Opened lazily so each DataLoader worker gets its own memory map.
        if self._images is None:
            self._images = np.load(self.cache_dir / "images.npy", mmap_mode="r")
        return self._images

    def available(self, sample_index: int) -> np.ndarray:
        row = self.samples.iloc[sample_index]
        return np.array([bool(row[f"available_{w}"]) for w in self.wavelengths])

    def calibrated(self, sample_index: int) -> np.ndarray:
        """(C, S, S) float32 normalised channels at cache resolution."""
        raw = np.asarray(self.images[sample_index])
        lut = self.luts[sample_index]
        # cv2.LUT: same values as lut[c][raw[c]], ~1.7x faster on 1024^2 bytes
        return np.stack([cv2.LUT(raw[c], lut[c]) for c in range(raw.shape[0])])


@lru_cache(maxsize=256)
def _within_cmd(size: int, b0_deg: float, max_deg: float) -> np.ndarray:
    """Pixels within ``max_deg`` of the central meridian (cached: B0 is rounded to 0.1 deg by
    the caller, which moves the boundary by under 0.1 px; at most ~150 masks per size)."""
    mask = central_meridian_distance(size, b0_deg) <= max_deg
    mask.setflags(write=False)
    return mask


def _augmentation_matrix(rng: np.random.Generator, config: DataConfig) -> tuple[np.ndarray, float]:
    """2x2 matrix in disk-normalised coordinates and its isotropic scale."""
    aug = config.augmentation
    theta = np.deg2rad(rng.uniform(-aug.rotation_degrees, aug.rotation_degrees))
    scale = 1.0 + rng.uniform(-aug.radius_scale_jitter, aug.radius_scale_jitter)
    m = scale * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    if rng.random() < aug.flip_horizontal:
        m = m @ np.diag([-1.0, 1.0])
    if rng.random() < aug.flip_vertical:
        m = m @ np.diag([1.0, -1.0])
    return m, scale


class ScssNetDataset(Dataset):
    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        config: DataConfig,
        *,
        train: bool = False,
        seed: int | None = None,
        label_map: dict[str, str | None] | None = None,
    ):
        """``label_map``: model output (``config.features``) -> the cache feature whose labels
        fill it, or None where this cache has none (masked out). Default: same names."""
        self.reader = CacheReader(cache_dir)
        self.config = config
        self.train = train
        self.seed = seed
        samples = self.reader.samples
        self.indices = samples.index[samples["split"] == split].to_numpy()
        if len(self.indices) == 0:
            raise ValueError(f"No samples in split {split!r}")
        self.label_map = (
            {f: f for f in config.features} if label_map is None else dict(label_map))
        if set(self.label_map) != set(config.features):
            raise ValueError(f"label_map {self.label_map} doesn't cover {config.features}")
        for source in self.label_map.values():
            if source is not None and f"has_{source}" not in samples.columns:
                raise ValueError(f"Unknown feature {source!r}")
        self.b0_deg = None
        if any(f in config.label_max_cmd_deg for f in config.features):
            from astropy.time import Time
            from sunpy.coordinates import sun

            # one vectorised call (a per-sample loop took ~5 ms per sample)
            times = pd.to_datetime(samples["time"], utc=True).dt.tz_convert(None)
            self.b0_deg = np.asarray(
                sun.B0(Time(times.to_numpy(), scale="utc")).to_value("deg"), dtype=np.float64
            ).reshape(-1)

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def name(self) -> str:
        return self.reader.cache_dir.name

    @property
    def wavelengths(self) -> list[int]:
        return self.reader.wavelengths

    @property
    def sample_ids(self) -> list[str]:
        """Sample ids in dataset order."""
        return self.reader.samples["sample_id"].to_numpy()[self.indices].tolist()

    @property
    def sources(self) -> dict[str, list[str]]:
        """{cache name: its sample ids}; one entry here, one per cache in a CombinedDataset."""
        return {self.name: self.sample_ids}

    def _rng(self, index: int) -> np.random.Generator:
        if self.seed is not None and not self.train:
            return np.random.default_rng((self.seed, index))
        return np.random.default_rng(int(torch.randint(0, 2**62, (1,)).item()))

    def __getitem__(self, index: int) -> dict:
        cfg = self.config
        reader = self.reader
        sample_index = int(self.indices[index])
        row = reader.samples.iloc[sample_index]
        size = cfg.image_size
        rng = self._rng(index)

        image = reader.calibrated(sample_index)  # (C, S, S)
        if image.shape[-1] != size:
            image = cv2.resize(
                image.transpose(1, 2, 0), (size, size), interpolation=cv2.INTER_AREA
            )
            image = image.reshape(size, size, -1).transpose(2, 0, 1)
        image = np.ascontiguousarray(image, dtype=np.float32)
        n_channels = image.shape[0]

        available = reader.available(sample_index)
        if cfg.use_wavelengths is not None:
            available = available & np.isin(reader.wavelengths, cfg.use_wavelengths)
        if self.train and cfg.channel_dropout > 0 and available.sum() > 1:
            keep = available & (rng.random(n_channels) >= cfg.channel_dropout)
            if not keep.any():
                keep[rng.choice(np.flatnonzero(available))] = True
            available = keep

        # Geometric augmentation in disk-normalised coordinates, applied identically
        # to the image (pixel affine about the disk centre) and to the polygons.
        matrix, scale, affine = np.eye(2), 1.0, None
        if self.train:
            matrix, scale = _augmentation_matrix(rng, cfg)
            c0 = canonical_center(size)
            affine = np.hstack([matrix, (np.array([c0, c0]) - matrix @ [c0, c0])[:, None]])
            image = np.stack(
                [
                    cv2.warpAffine(
                        channel, affine, (size, size), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=cfg.fill_value,
                    )
                    for channel in image
                ]
            )
        r = radius_grid(size) / scale

        if self.train and cfg.augmentation.channel_offset > 0:
            offsets = rng.uniform(
                -cfg.augmentation.channel_offset, cfg.augmentation.channel_offset, n_channels
            )
            image = image + offsets[:, None, None].astype(np.float32)

        image[:, r > cfg.input_max_radius] = cfg.fill_value
        image[~available] = cfg.fill_value

        channels = [image]
        if cfg.geometry_channel:
            if scale == 1.0:  # no scale augmentation: the cached grid, same values
                mu = mu_grid(size)
            else:
                mu = np.sqrt(np.clip(1.0 - r.astype(np.float64) ** 2, 0.0, None)).astype(
                    np.float32)
            channels.append(mu[None])
        if cfg.availability_planes:
            planes = np.broadcast_to(
                available.astype(np.float32)[:, None, None], (n_channels, size, size)
            )
            channels.append(planes)
        image = np.concatenate(channels)

        # Targets and loss mask.
        polygons = reader.labels.get(row["sample_id"], {})
        n_features = len(cfg.features)
        target = np.zeros((n_features, size, size), dtype=np.float32)
        loss_mask = np.zeros((n_features, size, size), dtype=np.float32)
        on_disk = r <= cfg.loss_max_radius
        for f, feature in enumerate(cfg.features):
            source = self.label_map[feature]  # this cache's name for the output's labels
            if source is None or not row[f"has_{source}"]:
                continue
            if cfg.exclude_flagged_labels and row[f"flags_{source}"]:
                continue
            def warp(polygon_list):
                return [[tuple(matrix @ np.asarray(v)) for v in polygon]
                        for polygon in polygon_list]

            annotators = reader.votes.get(row["sample_id"], {}).get(source)
            if annotators and cfg.annotator_votes != "union":
                votes = np.mean([rasterize(warp(a), size) for a in annotators], axis=0)
                target[f] = votes if cfg.annotator_votes == "mean" else votes >= 0.5
            else:
                target[f] = rasterize(warp(polygons.get(source, [])), size)
            loss_mask[f] = on_disk
            if feature in cfg.label_max_cmd_deg:
                within = _within_cmd(size, round(float(self.b0_deg[sample_index]), 1),
                                     float(cfg.label_max_cmd_deg[feature])).astype(np.float32)
                if affine is not None:  # the same warp as the image and the polygons
                    within = cv2.warpAffine(within, affine, (size, size),
                                            flags=cv2.INTER_NEAREST, borderValue=0.0)
                loss_mask[f] *= within
        labelled = loss_mask.any(axis=(1, 2))
        if labelled.sum() > 1:
            overlap = (target[labelled] > 0).sum(axis=0) > 1
            loss_mask[:, overlap] = 0.0

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "target": torch.from_numpy(target),
            "loss_mask": torch.from_numpy(loss_mask),
            "available": torch.from_numpy(available),
            "sample_id": row["sample_id"],
        }


def limit_opencv_threads() -> None:
    """Run OpenCV single-threaded in this process, and so in DataLoader workers forked from it.

    Call in the main process before creating DataLoaders over this dataset. Each worker is a
    process of its own, so OpenCV's default (a thread per core inside every worker: 8 x 32 on
    a 32-core machine) only makes the threads compete: loader throughput was 90 samples/s with
    the default and 104 with one thread (2026-11-29, 8 workers, NSSC cache).

    Not a ``worker_init_fn``: ``cv2.setNumThreads`` never returns in a worker forked after the
    parent has used OpenCV's thread pool (it hung a training run's final evaluation). Set once
    in the parent, forked workers inherit the setting and never call it themselves.
    """
    cv2.setNumThreads(1)


class CombinedDataset(ConcatDataset):
    """The samples of several caches as one dataset (``DataConfig.extra_caches``).

    Items are those of the parts, in order (main cache first). ``sources`` maps each cache to
    its sample ids, so metrics can be split and weighted by cache."""

    def __init__(self, parts: list[ScssNetDataset]):
        super().__init__(parts)
        self.parts = parts
        self.config = parts[0].config
        first = input_constants(parts[0].reader.metadata)
        for part in parts[1:]:
            if input_constants(part.reader.metadata) != first:
                raise ValueError(f"{part.reader.cache_dir} normalises inputs differently from "
                                 f"{parts[0].reader.cache_dir}; they can't be combined")
        names = [p.name for p in parts]
        if len(set(names)) != len(names):
            raise ValueError(f"caches with the same directory name: {names}")
        ids = [i for p in parts for i in p.sample_ids]
        if len(set(ids)) != len(ids):  # metrics are keyed by sample id
            raise ValueError("sample ids repeat across the combined caches")

    @property
    def wavelengths(self) -> list[int]:
        return self.parts[0].wavelengths

    @property
    def sample_ids(self) -> list[str]:
        return [i for p in self.parts for i in p.sample_ids]

    @property
    def sources(self) -> dict[str, list[str]]:
        return {p.name: p.sample_ids for p in self.parts}


def label_maps(config: DataConfig) -> list[tuple[Path, dict[str, str | None]]]:
    """(cache, output -> cache feature or None) for the main cache and each extra cache.

    Every output must be filled by at least one cache, and by at most one feature per cache."""
    caches = [(Path(config.cache), {})] + [(Path(e.cache), e.rename)
                                          for e in config.extra_caches]
    result, filled = [], set()
    for cache, rename in caches:
        columns = pd.read_parquet(cache / "samples.parquet").columns
        features = [c.removeprefix("has_") for c in columns if c.startswith("has_")]
        unknown = set(rename) - set(features)
        if unknown:
            raise ValueError(f"{cache}: rename names features it doesn't have: {unknown}")
        outputs: dict[str, str] = {}
        for feature in features:
            output = rename.get(feature, feature)
            if output in outputs:
                raise ValueError(f"{cache}: {outputs[output]!r} and {feature!r} both train "
                                 f"output {output!r}")
            outputs[output] = feature
        result.append((cache, {f: outputs.get(f) for f in config.features}))
        filled |= set(outputs)
    missing = [f for f in config.features if f not in filled]
    if missing:
        raise ValueError(f"Unknown feature {missing[0]!r}: no cache labels it")
    return result


def build_dataset(
    config: DataConfig, split: str, *, train: bool = False
) -> ScssNetDataset | CombinedDataset:
    """Dataset for ``split`` of the cache named in ``config.cache``, joined by the samples of
    ``config.extra_caches`` when there are any."""
    if not config.extra_caches:
        return ScssNetDataset(config.cache, split, config, train=train)
    return CombinedDataset([
        ScssNetDataset(cache, split, config, train=train, label_map=label_map)
        for cache, label_map in label_maps(config)
    ])
