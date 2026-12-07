"""Coronal holes for any date and time since May 2010, in a few lines.

    import solarsight

    result = solarsight.detect("2024-12-19 12:00")  # fetch the AIA images, run the model
    print(result)                                    # holes, areas, overlap of the outlines
    result.holes()                                   # one row per hole: lat, lon, area
    result.plot()

``detect`` is three steps, each usable on its own:

    model = solarsight.load_model()                  # the trained network
    obs = solarsight.fetch("2024-12-19 12:00")       # 7 AIA EUV images from Helioviewer
    result = model.predict(obs)                      # a Detection

**Same inputs as in training.** The code that built the training cache also registers each
frame onto the canonical grid and quality-checks it
(``preprocessing.daily_cache.register_sample_frames``). The model file ships the lookup
tables the model was trained with, and frames are normalised with those. The network then
sees them as it did in evaluation (``analysis.diagnostics.predict``). A channel with no
usable frame goes in as missing, which the model was trained to handle.

**Two conventions.** The model outlines coronal holes in two labelling conventions:
- ``coronal_hole``: as SCSS-Net's labellers drew them;
- ``coronal_hole_nssc``: as NSSC's forecasters do.

Its outlines are predictions, not observations.

**Grid.** Probabilities and masks are ``image_size`` px squares (512), with north up and the
disk centred at ``(size - 1) / 2``. The solar radius is ``400 / 1024`` of the width.

**Files.** Everything goes under ``$SOLARSIGHT_HOME`` (default ``~/.cache/solarsight``):
- ``models/`` holds model files;
- ``frames/`` holds the downloaded images. They take about 10 MB per time, and a stored
  image is never fetched again.

To keep the images elsewhere, set ``$SOLARSIGHT_FRAMES`` or pass ``store=``, e.g. a
checkout's ``data/raw/helioviewer``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

WAVELENGTHS = (94, 131, 171, 193, 211, 304, 335)  # AIA EUV channels, Å
DISPLAY_WAVELENGTH = 193
DEFAULT_TOLERANCE = timedelta(hours=1)
MU_MIN = 0.1  # foreshortening correction capped at 1 / MU_MIN (about 84° from disk centre)
CHUNK = 32  # observations per temporary cache in Model.predict
BUNDLE_FORMAT, BUNDLE_VERSION = "solarsight-model", 1
LABELS = {
    "coronal_hole": "SCSS-Net convention",
    "coronal_hole_nssc": "NSSC convention",
    "active_region": "active regions (SCSS-Net convention)",
}
COLORS = ("#338ced", "#e76624")  # blue, orange: CVD-safe on dark (dataviz palette, dark steps)
STYLES = ("solid", "dashed")


@dataclass(frozen=True)
class ModelCard:
    """A published model: its file name, where to download it and its SHA-256."""

    file: str
    description: str
    url: str | None = None
    sha256: str | None = None


MODELS = {
    "coronal-holes": ModelCard(
        file="solarsight-coronal-holes-v1.pt",
        description="U-Net (ResNet-34 encoder) on the 7 AIA EUV channels at 512 px; coronal "
                    "holes in the SCSS-Net and NSSC conventions (training run "
                    "scss_nssc_heads_s42)",
        url=None,  # not published yet: see load_model
        sha256="7d992b5e134bc8bd6ed9077087c76f85d86b0541538d60a78f375dd20bda9c30",
    ),
}
DEFAULT_MODEL = "coronal-holes"


def home() -> Path:
    """Where SolarSight keeps models and frames: ``$SOLARSIGHT_HOME``, else
    ``$XDG_CACHE_HOME/solarsight``, else ``~/.cache/solarsight``."""
    if env := os.environ.get("SOLARSIGHT_HOME"):
        return Path(env).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME")
    return (Path(cache) if cache else Path.home() / ".cache") / "solarsight"


def frames_dir() -> Path:
    """The default frame store: ``$SOLARSIGHT_FRAMES``, else ``home() / "frames"``."""
    env = os.environ.get("SOLARSIGHT_FRAMES")
    return Path(env).expanduser() if env else home() / "frames"


def _utc(time) -> pd.Timestamp:
    """Any time pandas can parse, as a UTC timestamp (naive times are taken as UTC)."""
    t = pd.Timestamp(time)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _is_time(value) -> bool:
    return isinstance(value, str | datetime | pd.Timestamp | np.datetime64)


# --- fetching -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """The AIA frames nearest one requested time, in a frame store
    (``data.frame_store.FrameStore``)."""

    requested: pd.Timestamp
    store: Path
    frames: dict[int, str]  # wavelength -> path relative to the store
    times: dict[int, pd.Timestamp]  # wavelength -> the frame's DATE-OBS
    missing: dict[int, str] = field(default_factory=dict)  # wavelength -> why it has none

    @property
    def paths(self) -> dict[int, Path]:
        return {w: self.store / f for w, f in self.frames.items()}

    def __repr__(self) -> str:
        n = len(self.frames) + len(self.missing)
        text = f"Observation({self.requested:%Y-%m-%d %H:%M} UT: {len(self.frames)}/{n} channels"
        if self.times:
            offsets = [abs(t - self.requested) for t in self.times.values()]
            text += f", frames within {_duration(max(offsets))}"
        if self.missing:
            text += f"; missing {', '.join(f'{w} Å' for w in sorted(self.missing))}"
        return text + ")"


def _duration(d: pd.Timedelta) -> str:
    s = d.total_seconds()
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min"


def _stem_time(stem: str) -> pd.Timestamp:
    """DATE-OBS from a frame-store stem, e.g. 2012_05_14__23_59_55_84__SDO_AIA_AIA_193."""
    t = datetime.strptime(stem[:20], "%Y_%m_%d__%H_%M_%S")
    return pd.Timestamp(t, tz="UTC") + pd.Timedelta(milliseconds=10 * int(stem[21:23]))


def nearest_stored(store: str | Path, wavelength: int, time,
                   tolerance: timedelta = DEFAULT_TOLERANCE) -> tuple[str, pd.Timestamp] | None:
    """The stored frame of ``wavelength`` nearest ``time`` within ``tolerance``, as (path
    relative to the store, DATE-OBS); None if there is none. Lists only the store's month
    directories that the window touches."""
    root, time = Path(store), _utc(time)
    tolerance = pd.Timedelta(tolerance)
    months = pd.period_range((time - tolerance).tz_convert(None),
                             (time + tolerance).tz_convert(None), freq="M")
    best = None
    for month in months:
        directory = root / "aia" / str(wavelength) / f"{month.year:04d}" / f"{month.month:02d}"
        if not directory.is_dir():
            continue
        for sidecar in directory.glob("*.json"):  # one sidecar per completely written frame
            try:
                t = _stem_time(sidecar.stem)
            except ValueError:
                continue
            offset = abs(t - time)
            if offset <= tolerance and (best is None or offset < best[0]):
                best = (offset, sidecar.with_suffix(".jp2"), t)
    if best is None:
        return None
    return best[1].relative_to(root).as_posix(), best[2]


def fetch(time, *, store: str | Path | None = None, tolerance: timedelta = DEFAULT_TOLERANCE,
          offline: bool = False, wavelengths: Iterable[int] = WAVELENGTHS) -> Observation:
    """The frame nearest ``time`` in each AIA EUV channel, from Helioviewer.

    ``time``: anything pandas parses ("2024-12-19 12:00", a datetime); naive times are UTC.
    Frames go to ``store`` (default ``frames_dir()``). A frame already there is reused, not
    downloaded again. ``tolerance``: the furthest a frame may be from ``time``. A channel
    without a frame in that window is listed in ``Observation.missing``. ``offline``: use
    only frames already in the store (no network).

    Raises LookupError when no channel has a frame.
    """
    requested = _utc(time)
    root = Path(store).expanduser() if store is not None else frames_dir()
    tolerance = pd.Timedelta(tolerance).to_pytimedelta()
    frames, times, missing = {}, {}, {}
    if offline:
        for w in wavelengths:
            found = nearest_stored(root, w, requested, tolerance)
            if found is None:
                missing[w] = f"no frame stored within {tolerance}"
            else:
                frames[w], times[w] = found
    else:
        from solarsight.data.daily_frames import fetch_one
        from solarsight.data.frame_store import FrameStore
        from solarsight.data.helioviewer import HelioviewerClient

        frame_store, client = FrameStore(root), HelioviewerClient()
        for w in wavelengths:
            record, _, _ = fetch_one(requested.to_pydatetime(), w, client, frame_store,
                                     tolerance)
            if record.status == "stored":
                frames[w], times[w] = record.frame, _utc(record.date_obs)
            else:
                missing[w] = record.error_message or str(record.error_type)
    if not frames:
        reasons = "; ".join(f"{w} Å: {why}" for w, why in missing.items())
        raise LookupError(f"no AIA frame within {tolerance} of {requested} ({reasons})")
    return Observation(requested, root, frames, times, missing)


# --- the model ----------------------------------------------------------------------------


def yaml_value(path: Path, key: str):
    """One top-level value of a YAML file (None if absent)."""
    import yaml

    return (yaml.safe_load(path.read_text()) or {}).get(key)


def _device(device: str | None) -> str:
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _portable_preprocess(meta: dict) -> dict:
    """A training cache's preprocess_config.json made independent of the repository: the frame
    review's rejections (``qc.review_file``) are folded into ``qc.exclude_frames``."""
    meta = json.loads(json.dumps(meta))
    qc = meta["config"]["qc"]
    review = qc.get("review_file")
    if review:
        from solarsight.preprocessing.review import load_reviews, rejected_frames

        if not Path(review).exists():
            warnings.warn(f"frame review {review} not found: its rejected frames are not "
                          "excluded", stacklevel=3)
        rejected = rejected_frames(load_reviews(review))
        qc["exclude_frames"] = sorted(set(qc.get("exclude_frames") or []) | rejected)
        qc["review_file"] = None
    return meta


def _preprocess_config(meta: dict, store: Path):
    """The training PreprocessConfig, pointed at ``store``."""
    from solarsight.config import PreprocessConfig

    config = PreprocessConfig.model_validate(meta["config"])
    return config.model_copy(update={
        "paths": config.paths.model_copy(update={"frame_store": Path(store)}),
        "qc": config.qc.model_copy(update={"review_file": None}),
    })


class Model:
    """A trained network plus everything needed to read new images the way it was trained:
    the input settings (``data_config``), the training cache's normalisation and QC rules
    (``preprocess``), its outputs (``features``) and their thresholds."""

    def __init__(self, network, *, name: str, features: list[str], thresholds: dict[str, float],
                 data_config, preprocess: dict, model_config: dict,
                 labels: dict[str, str] | None = None, source: dict | None = None,
                 device: str | None = None, channels_last: bool = True):
        """``model_config``: build_model's arguments (in_channels, classes, encoder_name).
        ``source``: provenance (training run, epoch, git revision)."""
        import torch

        self.name, self.features = name, list(features)
        self.model_config = {k: model_config[k] for k in ("in_channels", "classes",
                                                          "encoder_name")}
        self.source = dict(source or {})
        self.thresholds = {f: float(thresholds[f]) for f in self.features}
        self.labels = {f: (labels or {}).get(f, LABELS.get(f, f)) for f in self.features}
        self.data_config, self.preprocess = data_config, preprocess
        self.device = _device(device)
        self.network = network.to(self.device).eval()
        self.channels_last = channels_last
        if channels_last:  # the layout the network was trained and scored in
            self.network.to(memory_format=torch.channels_last)

    def __repr__(self) -> str:
        return f"Model({self.name!r}: {', '.join(self.features)}; {self.device})"

    @classmethod
    def from_file(cls, path: str | Path, device: str | None = None) -> Model:
        """A model file written by ``Model.save``."""
        import torch

        from solarsight.config import DataConfig
        from solarsight.models.unet import build_model

        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if bundle.get("format") != BUNDLE_FORMAT:
            raise ValueError(f"{path} is not a SolarSight model file")
        if bundle.get("format_version", 0) > BUNDLE_VERSION:
            raise ValueError(f"{path} needs a newer solarsight")
        mc = bundle["model_config"]
        network = build_model(in_channels=mc["in_channels"], classes=mc["classes"],
                              encoder_name=mc["encoder_name"], encoder_weights=None)
        network.load_state_dict(bundle["state_dict"])
        return cls(network, name=bundle["name"], features=bundle["features"],
                   thresholds=bundle["thresholds"],
                   data_config=DataConfig.model_validate(bundle["data_config"]),
                   preprocess=bundle["preprocess"], model_config=mc,
                   labels=bundle.get("labels"), source=bundle.get("source"), device=device,
                   channels_last=bundle.get("channels_last", True))

    @classmethod
    def from_run(cls, run_dir: str | Path, device: str | None = None,
                 checkpoint: str = "best.pt") -> Model:
        """A training run directory (config.yaml, checkpoint, metrics.json). Its training
        cache's preprocess_config.json must exist (paths as in the run's config)."""
        from solarsight.analysis.diagnostics import load_run

        run = load_run(run_dir, device="cpu", checkpoint=checkpoint)
        meta = json.loads((Path(run.data_config.cache) / "preprocess_config.json").read_text())
        source = {"run": run.name, "epoch": run.epoch, "checkpoint": checkpoint,
                  "git_revision": yaml_value(Path(run_dir) / "config.yaml", "git_revision"),
                  "training_cache": str(run.data_config.cache),
                  "training_cache_created_at": meta.get("created_at")}
        return cls(run.model, name=run.name, features=run.data_config.features,
                   thresholds=run.thresholds, data_config=run.data_config,
                   preprocess=_portable_preprocess(meta), model_config=run.model_config,
                   source=source, device=device, channels_last=run.train_config.channels_last)

    def save(self, path: str | Path) -> str:
        """Write a self-contained model file (loads with ``torch.load(weights_only=True)``);
        returns its SHA-256."""
        import torch

        state = {k: v.detach().cpu().contiguous() for k, v in self.network.state_dict().items()}
        bundle = {
            "format": BUNDLE_FORMAT, "format_version": BUNDLE_VERSION, "name": self.name,
            "features": self.features, "labels": self.labels, "thresholds": self.thresholds,
            "model_config": self.model_config,
            "data_config": self.data_config.model_dump(mode="json"),
            "preprocess": self.preprocess, "channels_last": self.channels_last,
            "source": self.source, "state_dict": state,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        torch.save(bundle, tmp)
        tmp.rename(path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def predict(self, observations: Observation | Iterable[Observation], *,
                batch_size: int = 8, workers: int = 1) -> Detection | list[Detection]:
        """The model's outlines for one observation (a Detection) or several (a list, same
        order). ``workers``: processes registering frames (1: in this process)."""
        single = isinstance(observations, Observation)
        batch = [observations] if single else list(observations)
        out = []
        for start in range(0, len(batch), CHUNK):
            out += self._predict(batch[start:start + CHUNK], batch_size, workers)
        return out[0] if single else out

    def _predict(self, batch: list[Observation], batch_size: int,
                 workers: int) -> list[Detection]:
        from solarsight.analysis.diagnostics import predict
        from solarsight.data.dataset import ScssNetDataset
        from solarsight.preprocessing.daily_cache import SPLIT

        if not batch:
            return []
        if len({o.store for o in batch}) > 1:
            raise ValueError("observations from several frame stores: predict each store's "
                             "separately")
        detections = []
        with tempfile.TemporaryDirectory(prefix="solarsight-", ignore_cleanup_errors=True) as tmp:
            cache, frames = _build_cache(batch, self.preprocess, Path(tmp), workers)
            # the dataset needs one feature the cache has label columns for (none are filled);
            # the network's outputs keep the model's feature names (as daily_inference.py)
            known = [f for f in self.features if f in ("coronal_hole", "active_region")]
            dataset = ScssNetDataset(cache, SPLIT, self.data_config.model_copy(
                update={"features": known or ["coronal_hole"], "label_max_cmd_deg": {}}))
            reader = dataset.reader
            wavelengths = reader.wavelengths
            excluded = {(int(r.sample_index), int(r.wavelength)): r.excluded
                        for r in frames.itertuples()}
            for item in predict(self.network, dataset, self.device, batch_size=batch_size,
                                num_workers=0):
                i = item["position"]
                obs, row = batch[i], reader.samples.iloc[i]
                channels = {}
                for c, w in enumerate(wavelengths):
                    if w in obs.missing:
                        channels[w] = f"missing: {obs.missing[w]}"
                    elif w not in obs.frames:
                        channels[w] = "missing"
                    elif excluded.get((i, w)):
                        channels[w] = f"excluded: {excluded[(i, w)]}"
                    else:
                        channels[w] = "used" if item["available"][c] else "unavailable"
                image = None
                if channels.get(DISPLAY_WAVELENGTH) == "used":
                    image = np.array(reader.images[i, wavelengths.index(DISPLAY_WAVELENGTH)])
                detections.append(Detection(
                    requested=obs.requested, time=_utc(row["time"]),
                    probabilities=item["probabilities"].astype(np.float32),
                    features=tuple(self.features), thresholds=dict(self.thresholds),
                    labels=dict(self.labels), image=image, channels=channels,
                    model=self.name))
            del dataset, reader  # close the memory map before the directory goes
        return detections


def _build_cache(batch: list[Observation], meta: dict, out: Path,
                 workers: int) -> tuple[Path, pd.DataFrame]:
    """A cache of ``batch`` in the training format (see preprocessing.daily_cache): frames
    registered and checked by the training worker and QC, normalisation from ``meta``."""
    from solarsight.preprocessing.daily_cache import (
        SPLIT,
        daily_sample_table,
        register_sample_frames,
    )

    config = _preprocess_config(meta, batch[0].store)
    wavelengths = list(meta["wavelengths"])
    out.mkdir(parents=True, exist_ok=True)
    per_sample = [{w: f for w, f in o.frames.items() if w in wavelengths} for o in batch]
    for o, frames in zip(batch, per_sample, strict=True):
        if not frames:
            raise ValueError(f"{o} has none of the model's channels {wavelengths}")
    # The inversion check is skipped unless the model's QC excludes on its flag. Its
    # full-resolution decode is 85% of the time, and it compares a frame with the median of
    # its batch, which is often one frame here.
    check = "inversion_outlier" in config.qc.exclude_flags
    frames, _ = register_sample_frames(per_sample, wavelengths, out / "images.npy", config,
                                       split=SPLIT, workers=workers, check_inversion=check)
    samples = [{"requested": o.requested.to_pydatetime(), "frames": f}
               for o, f in zip(batch, per_sample, strict=True)]
    table = daily_sample_table(samples, frames, wavelengths)
    table["sample_id"] = [f"obs_{i:05d}" for i in range(len(table))]
    table.to_parquet(out / "samples.parquet", index=False)
    (out / "labels.json").write_text("{}")
    (out / "preprocess_config.json").write_text(json.dumps({**meta, "kind": "inference"}))
    return out, frames


def _model_file(card: ModelCard) -> Path:
    path = home() / "models" / card.file
    if path.exists():
        return path
    if card.url is None:
        raise FileNotFoundError(
            f"{card.file} is not published yet. Put it at {path} (in a SolarSight checkout: "
            "`python scripts/export_model.py`), or pass load_model a model file or run "
            "directory.")
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    torch.hub.download_url_to_file(card.url, str(tmp), hash_prefix=card.sha256, progress=True)
    tmp.rename(path)
    return path


def load_model(model: str | Path = DEFAULT_MODEL, *, device: str | None = None) -> Model:
    """A trained model: a name in ``MODELS`` (downloaded to ``home() / "models"`` once), a
    model file (``Model.save``) or a training run directory (``runs/<name>``). ``device``:
    "cuda", "cpu", ...; default CUDA when available."""
    if isinstance(model, str) and model in MODELS:
        return Model.from_file(_model_file(MODELS[model]), device)
    path = Path(model).expanduser()
    if path.is_dir():
        return Model.from_run(path, device)
    if path.is_file():
        return Model.from_file(path, device)
    raise ValueError(f"unknown model {model!r}: a name in {sorted(MODELS)}, a model file or a "
                     "run directory")


def detect(times, *, model: Model | str | Path | None = None, store: str | Path | None = None,
           tolerance: timedelta = DEFAULT_TOLERANCE, offline: bool = False,
           batch_size: int = 8, workers: int = 1) -> Detection | list[Detection]:
    """Fetch the AIA images nearest ``times`` and run the model: a Detection for one time, a
    list for several (times with no frames are skipped with a warning). ``model``: a Model or
    what ``load_model`` takes (default ``DEFAULT_MODEL``). See ``fetch`` for the rest."""
    if not isinstance(model, Model):
        model = load_model(model or DEFAULT_MODEL)
    if _is_time(times):
        obs = fetch(times, store=store, tolerance=tolerance, offline=offline)
        return model.predict(obs, batch_size=batch_size, workers=workers)
    observations = []
    for t in times:
        try:
            observations.append(fetch(t, store=store, tolerance=tolerance, offline=offline))
        except LookupError as exc:
            warnings.warn(f"skipped {t}: {exc}", stacklevel=2)
    return model.predict(observations, batch_size=batch_size, workers=workers)


# --- results ------------------------------------------------------------------------------


@dataclass(eq=False)
class Detection:
    """The model's coronal-hole outlines for one observation (predictions, not observations).

    ``probabilities``: (features, size, size) float32 on the canonical grid (module doc).
    ``image``: the AIA 193 Å frame as Helioviewer bytes on the canonical grid at cache size
    (1024 px), or None when 193 Å wasn't used. ``channels``: per wavelength, "used" or why not.
    ``time``: median DATE-OBS of the frames used.
    """

    requested: pd.Timestamp
    time: pd.Timestamp
    probabilities: np.ndarray
    features: tuple[str, ...]
    thresholds: dict[str, float]
    labels: dict[str, str]
    image: np.ndarray | None
    channels: dict[int, str]
    model: str

    @property
    def size(self) -> int:
        return self.probabilities.shape[-1]

    @cached_property
    def masks(self) -> dict[str, np.ndarray]:
        """Per feature: probability at or above its threshold, on the disk."""
        from solarsight.preprocessing.geometry import disk_mask

        disk = disk_mask(self.size)
        return {f: (self.probabilities[k] >= self.thresholds[f]) & disk
                for k, f in enumerate(self.features)}

    @property
    def overlap(self) -> float:
        """Intersection over union of the first two features' masks (the two conventions);
        NaN when neither has a hole, or the model has one output."""
        if len(self.features) < 2:
            return float("nan")
        a, b = (self.masks[f] for f in self.features[:2])
        union = (a | b).sum()
        return float((a & b).sum() / union) if union else float("nan")

    @cached_property
    def b0_deg(self) -> float:
        """Heliographic latitude of disk centre at ``time``."""
        from sunpy.coordinates import sun

        return float(sun.B0(self.time.tz_convert(None).to_pydatetime()).to_value("deg"))

    @cached_property
    def pixel_area(self) -> np.ndarray:
        """Area of the solar surface under each pixel, in millionths of the solar hemisphere
        (MSH): projected area / max(mu, MU_MIN); zero off the disk."""
        from solarsight.preprocessing.geometry import canonical_radius, disk_mask, mu_grid

        side = 1 / canonical_radius(self.size)  # solar radii
        area = side**2 / np.maximum(mu_grid(self.size), MU_MIN) * 1e6 / (2 * np.pi)
        return np.where(disk_mask(self.size), area, 0.0)

    def holes(self, min_area: float = 1000.0) -> pd.DataFrame:
        """One row per predicted hole (8-connected region of a mask), largest first. Columns:
        - feature and its label;
        - centroid ``lat`` and ``lon`` (from the central meridian), and ``carrington_lon``, in
          degrees, area-weighted;
        - ``area_msh``: foreshortening-corrected area (``pixel_area``);
        - ``mean_probability``, and the centroid ``x``, ``y`` in grid px.

        Holes under ``min_area`` MSH are left out."""
        import cv2
        from sunpy.coordinates import sun

        from solarsight.preprocessing.geometry import disk_coordinates, to_heliographic

        lat, lon = (np.degrees(np.nan_to_num(a)).ravel() for a in
                    to_heliographic(*disk_coordinates(self.size), self.b0_deg))
        l0 = float(sun.L0(self.time.tz_convert(None).to_pydatetime()).to_value("deg"))
        yy, xx = (a.ravel() for a in np.mgrid[0:self.size, 0:self.size])
        weight = self.pixel_area.ravel()
        rows = []
        for k, feature in enumerate(self.features):
            n, labels = cv2.connectedComponents(self.masks[feature].astype(np.uint8),
                                                connectivity=8)
            labels = labels.ravel()
            area = np.bincount(labels, weights=weight, minlength=n)

            def mean(values, labels=labels, area=area, n=n):
                return np.bincount(labels, weights=weight * values, minlength=n) / np.maximum(
                    area, 1e-12)

            prob = self.probabilities[k].ravel()
            columns = {"lat": mean(lat), "lon": mean(lon), "x": mean(xx), "y": mean(yy),
                       "mean_probability": mean(prob)}
            for j in range(1, n):
                if area[j] >= min_area:
                    rows.append({
                        "feature": feature, "label": self.labels[feature],
                        "lat": columns["lat"][j], "lon": columns["lon"][j],
                        "carrington_lon": (l0 + columns["lon"][j]) % 360,
                        "area_msh": area[j], "mean_probability": columns["mean_probability"][j],
                        "x": columns["x"][j], "y": columns["y"][j],
                    })
        table = pd.DataFrame(rows, columns=["feature", "label", "lat", "lon", "carrington_lon",
                                            "area_msh", "mean_probability", "x", "y"])
        return (table.sort_values(["feature", "area_msh"], ascending=[True, False])
                .reset_index(drop=True))

    def summary(self, min_area: float = 1000.0) -> pd.DataFrame:
        """Per feature: holes of at least ``min_area`` MSH, total area (MSH, all of the mask)
        and the fraction of the disk's projected area inside the mask."""
        from solarsight.preprocessing.geometry import disk_mask

        holes = self.holes(min_area)
        disk = disk_mask(self.size).sum()
        rows = [{"feature": f, "label": self.labels[f],
                 "holes": int((holes["feature"] == f).sum()),
                 "area_msh": float(self.pixel_area[self.masks[f]].sum()),
                 "disk_fraction": float(self.masks[f].sum() / disk),
                 "threshold": self.thresholds[f]} for f in self.features]
        return pd.DataFrame(rows).set_index("feature")

    def __repr__(self) -> str:
        used = sum(v == "used" for v in self.channels.values())
        parts = [f"{self.time:%Y-%m-%d %H:%M:%S} UT, {used}/{len(self.channels)} channels"]
        for f, row in self.summary().iterrows():
            holes = f"{row['holes']} hole" + ("" if row["holes"] == 1 else "s")
            parts.append(f"{row['label']}: {holes}, {row['area_msh']:,.0f} MSH")
        if len(self.features) >= 2:
            parts.append(f"overlap {self.overlap:.2f}")
        return f"Detection({'; '.join(parts)})"

    def plot(self, ax=None):
        """The AIA 193 Å frame with each feature's outline (blue solid, orange dashed);
        returns the matplotlib Axes."""
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 7))
        s = self.size
        if self.image is not None:
            ax.imshow(self.image, cmap="gray", vmin=0, vmax=255, extent=(0, s, s, 0),
                      interpolation="antialiased")
        else:
            ax.imshow(np.zeros((s, s)), cmap="gray", vmin=0, vmax=1, extent=(0, s, s, 0))
            ax.text(s / 2, s / 2, "no usable 193 Å frame", color="#e6e6e6", ha="center")
        centres = np.arange(s) + 0.5
        handles = []
        for k, feature in enumerate(self.features):
            color, style = COLORS[k % len(COLORS)], STYLES[k % len(STYLES)]
            if self.masks[feature].any():
                ax.contour(centres, centres, self.masks[feature].astype(np.float32), levels=[0.5],
                           colors=[color], linewidths=1.6, linestyles=[style])
            handles.append(Line2D([], [], color=color, linestyle=style, linewidth=1.6,
                                  label=self.labels[feature]))
        legend = ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=9,
                           labelcolor="#e6e6e6", facecolor="#191919", edgecolor="none")
        legend.get_frame().set_alpha(0.8)
        ax.set_xlim(0, s)
        ax.set_ylim(s, 0)
        ax.set_axis_off()
        ax.set_title(f"{self.time:%Y-%m-%d %H:%M} UT · coronal holes (model predictions)",
                     fontsize=11)
        return ax

    def save(self, path: str | Path) -> Path:
        """Write probabilities (float16), masks, the 193 Å image and metadata to an .npz."""
        path = Path(path).with_suffix(".npz")
        meta = {"requested": str(self.requested), "time": str(self.time), "model": self.model,
                "features": list(self.features), "labels": self.labels,
                "thresholds": self.thresholds, "channels": {str(w): v for w, v in
                                                            self.channels.items()},
                "note": "model predictions, not observations"}
        arrays = {"probabilities": self.probabilities.astype(np.float16),
                  "masks": np.stack([self.masks[f] for f in self.features]),
                  "metadata": np.array(json.dumps(meta))}
        if self.image is not None:
            arrays["image_193"] = self.image
        np.savez_compressed(path, **arrays)
        return path


__all__ = ["DEFAULT_MODEL", "MODELS", "Detection", "Model", "ModelCard", "Observation",
           "detect", "fetch", "frames_dir", "home", "load_model", "nearest_stored"]
