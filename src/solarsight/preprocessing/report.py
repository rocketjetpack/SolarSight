"""QC figures for a preprocessed cache.

Writes to ``qc_dir``:

- drift.png                  per-channel on-disk median vs time, raw bytes and calibrated
- limb_fit.png / limb_fit.parquet
                             fitted limb centre and radius of registered frames
                             (registration check, split by processing level)
- samples_XX.png             random samples, all channels, label outlines
- flagged_XX.png             every flagged frame with its flags
- level1_registration.png    level-1.0 frames: raw decode vs registered
"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from solarsight.data.dataset import CacheReader  # noqa: E402
from solarsight.data.frame_store import FrameStore  # noqa: E402
from solarsight.preprocessing.decode import decode_jp2  # noqa: E402
from solarsight.preprocessing.geometry import (  # noqa: E402
    canonical_center,
    canonical_radius,
)
from solarsight.preprocessing.labels import rasterize  # noqa: E402

FEATURE_COLORS = {"coronal_hole": (0.2, 0.9, 1.0), "active_region": (1.0, 0.3, 0.9)}


def limb_fit(image: np.ndarray, n_rays: int = 180) -> tuple[float, float, float] | None:
    """Fit a circle to the limb of a registered frame.

    Along rays from the canonical centre, the limb is taken as the steepest
    intensity drop between 0.9 and 1.15 R; a least-squares circle is fitted
    to those points. Returns (cx, cy, radius) in pixels, or None.
    """
    size = image.shape[0]
    c0, radius = canonical_center(size), canonical_radius(size)
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.0)
    radii = np.linspace(0.9 * radius, 1.15 * radius, 200)
    points = []
    for angle in np.linspace(0, 2 * np.pi, n_rays, endpoint=False):
        xs = c0 + radii * np.cos(angle)
        ys = c0 + radii * np.sin(angle)
        profile = cv2.remap(
            smooth, xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR
        )[0]
        gradient = np.gradient(profile)
        k = int(np.argmin(gradient))
        if 0 < k < len(radii) - 1 and gradient[k] < 0:
            points.append((xs[k], ys[k]))
    if len(points) < n_rays // 2:
        return None
    p = np.asarray(points)
    # Algebraic circle fit (x^2 + y^2 + D x + E y + F = 0), refitted after rejecting
    # rays whose limb is distorted (e.g. by active regions or prominences).
    for _ in range(3):
        a = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
        b = -(p[:, 0] ** 2 + p[:, 1] ** 2)
        (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
        cx, cy = -d / 2, -e / 2
        r = np.sqrt(cx**2 + cy**2 - f)
        residual = np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r)
        mad = np.median(residual)
        keep = residual <= max(3.0 * 1.4826 * mad, 0.5)
        if keep.all() or keep.sum() < n_rays // 3:
            break
        p = p[keep]
    return float(cx), float(cy), float(r)


def _contours(mask: np.ndarray) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c[:, 0, :] for c in contours]


def plot_drift(
    reader: CacheReader, frames: pd.DataFrame, histograms: np.ndarray, path: Path
) -> None:
    """Raw on-disk median bytes vs normalised 5th/50th/95th percentiles, over time.

    The normalised percentiles should be flat: relative normalisation removes
    degradation, and level harmonisation removes the level-1.0/1.5 differences.
    """
    from solarsight.preprocessing.intensity import histogram_quantile

    wavelengths = reader.wavelengths
    fig, axes = plt.subplots(len(wavelengths), 2, figsize=(12, 2.0 * len(wavelengths)), sharex=True)
    levels = {1.0: "tab:red", 1.5: "tab:blue"}
    for row_axes, wavelength in zip(axes, wavelengths, strict=True):
        sel = (frames["wavelength"] == wavelength).to_numpy()
        f = frames[sel]
        hists = histograms[sel]
        for level, color in levels.items():
            m = (f["lvl_num"] == level).to_numpy()
            row_axes[0].plot(f["date_obs"][m], f["disk_median"][m], ".", ms=2, color=color,
                             label=f"level {level}")
        values = []
        for (_, row), hist in zip(f.iterrows(), hists, strict=True):
            lut = reader.lut(wavelength, row["lvl_num"], row["disk_median"])
            values.append([np.interp(histogram_quantile(hist, q), np.arange(256), lut)
                           for q in (0.05, 0.5, 0.95)])
        values = np.asarray(values)
        for k, (q, color) in enumerate(zip(("p05", "p50", "p95"), ("0.5", "k", "tab:orange"))):
            row_axes[1].plot(f["date_obs"], values[:, k], ".", ms=2, color=color, label=q)
        row_axes[0].set_ylabel(f"{wavelength} Å")
    axes[0, 0].set_title("On-disk median, Helioviewer bytes (red: level 1.0)")
    axes[0, 1].set_title("Normalised on-disk percentiles (z-score units)")
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_label_offset(report: dict, path: Path) -> None:
    """Mean contrast-vs-shift surfaces per feature with the estimated offset."""
    entries = [(k, v) for k, v in report["by_feature"].items() if v]
    if report.get("all"):
        entries.append(("all", report["all"]))
    if not entries:
        return
    fig, axes = plt.subplots(1, len(entries), figsize=(4.2 * len(entries), 4))
    axes = np.atleast_1d(axes)
    scale = report["canonical_to_frame_px"]
    for ax, (name, entry) in zip(axes, entries, strict=True):
        surface = np.asarray(entry["mean_surface"])
        s = surface.shape[0] // 2
        extent = np.array([-s - 0.5, s + 0.5]) * scale
        ax.imshow(surface, origin="upper", cmap="viridis",
                  extent=[extent[0], extent[1], extent[1], extent[0]])
        ax.plot(entry["dx_frame_px"], entry["dy_frame_px"], "r+", ms=12)
        ax.plot(0, 0, "w.", ms=6)
        ax.set_title(
            f"{name} (n={entry['frames']})\n"
            f"dx {entry['dx_frame_px']:+.1f} [{entry['dx_ci_frame_px'][0]:+.1f}, "
            f"{entry['dx_ci_frame_px'][1]:+.1f}]  dy {entry['dy_frame_px']:+.1f} "
            f"[{entry['dy_ci_frame_px'][0]:+.1f}, {entry['dy_ci_frame_px'][1]:+.1f}]",
            fontsize=8,
        )
        ax.set_xlabel("label shift x (4096-frame px)")
        ax.set_ylabel("label shift y (px, down = south)")
    fig.suptitle("Contrast gain vs label shift (red +: estimate; white: no shift)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_limb_fits(reader: CacheReader, frames: pd.DataFrame) -> pd.DataFrame:
    images = reader.images
    rows = []
    for row in frames.itertuples():
        fit = limb_fit(np.asarray(images[row.sample_index, row.channel_index]))
        if fit is None:
            continue
        rows.append(
            {
                "frame": row.frame,
                "wavelength": row.wavelength,
                "lvl_num": row.lvl_num,
                "cx": fit[0],
                "cy": fit[1],
                "radius": fit[2],
            }
        )
    return pd.DataFrame(rows)


def plot_limb_fits(fits: pd.DataFrame, size: int, path: Path) -> None:
    c0, radius = canonical_center(size), canonical_radius(size)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for level, group in fits.groupby("lvl_num"):
        axes[0].hist(group["cx"] - c0, bins=60, alpha=0.6, label=f"level {level}")
        axes[1].hist(group["cy"] - c0, bins=60, alpha=0.6, label=f"level {level}")
    for wavelength, group in fits.groupby("wavelength"):
        axes[2].hist(group["radius"] / radius, bins=60, alpha=0.5, label=f"{wavelength}")
    axes[0].set_title("Fitted limb centre x - canonical (px)")
    axes[1].set_title("Fitted limb centre y - canonical (px)")
    axes[2].set_title("Fitted limb radius / canonical")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_samples(reader: CacheReader, sample_indices: list[int], path: Path) -> None:
    wavelengths = reader.wavelengths
    thumb = 256
    n_rows, n_cols = len(sample_indices), len(wavelengths)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.0 * n_cols, 2.1 * n_rows))
    axes = np.atleast_2d(axes)
    for r, s in enumerate(sample_indices):
        row = reader.samples.iloc[s]
        image = reader.calibrated(s)
        masks = {
            feature: rasterize(polys, thumb)
            for feature, polys in reader.labels.get(row["sample_id"], {}).items()
        }
        for c, wavelength in enumerate(wavelengths):
            ax = axes[r, c]
            ax.imshow(cv2.resize(image[c], (thumb, thumb), interpolation=cv2.INTER_AREA),
                      cmap="gray", vmin=-3, vmax=3)
            for feature, mask in masks.items():
                for contour in _contours(mask):
                    ax.plot(contour[:, 0], contour[:, 1], lw=0.6, color=FEATURE_COLORS[feature])
            if not row[f"available_{wavelength}"]:
                ax.set_facecolor("red")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{wavelength} Å", fontsize=8)
        axes[r, 0].set_ylabel(f"{row['sample_id'][:10]}\n{row['split']}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_flagged(reader: CacheReader, flagged: pd.DataFrame, path: Path) -> None:
    n = len(flagged)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, row in zip(axes, flagged.itertuples(), strict=False):
        image = np.asarray(reader.images[row.sample_index, row.channel_index])
        ax.imshow(cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA), cmap="gray")
        ax.set_title(f"{row.wavelength} {str(row.date_obs)[:16]}\n{row.flags}", fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_level1(reader: CacheReader, frames: pd.DataFrame, store: FrameStore, path: Path) -> None:
    """Raw level-1.0 decodes vs registered, both with the canonical limb circle drawn."""
    picks = frames.sort_values("crpix1", key=lambda s: -(s - 2048.5).abs()).head(6)
    fig, axes = plt.subplots(2, len(picks), figsize=(2.6 * len(picks), 5.4))
    axes = np.atleast_2d(axes)
    for k, row in enumerate(picks.itertuples()):
        raw = decode_jp2(store.root / row.frame, reduce=2)
        registered = np.asarray(reader.images[row.sample_index, row.channel_index])
        for r, (image, title) in enumerate(((raw, "raw"), (registered, "registered"))):
            ax = axes[r, k]
            size = image.shape[0]
            ax.imshow(image, cmap="gray")
            # The canonical radius is what an uncorrected frame is assumed to have.
            circle = plt.Circle(
                (canonical_center(size), canonical_center(size)),
                canonical_radius(size) if r else row.r_sun / 4,
                fill=False, color="yellow", lw=0.5,
            )
            ax.add_patch(circle)
            ax.set_xlim(0, size)
            ax.set_ylim(size, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{title} {row.wavelength} {str(row.date_obs)[:10]}", fontsize=7)
    fig.suptitle("Level 1.0 frames, most off-centre first (circle: centred limb)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_qc_report(cache_dir: str | Path, qc_dir: str | Path, *, seed: int = 0) -> None:
    import json

    cache_dir, qc_dir = Path(cache_dir), Path(qc_dir)
    qc_dir.mkdir(parents=True, exist_ok=True)
    reader = CacheReader(cache_dir)
    frames = pd.read_parquet(cache_dir / "frames.parquet")
    histograms = np.load(cache_dir / "frames_hist.npy")
    report = json.loads((cache_dir / "report.json").read_text())
    store = FrameStore(reader.metadata["config"]["paths"]["frame_store"])

    plot_drift(reader, frames, histograms, qc_dir / "drift.png")
    if report.get("label_offset"):
        plot_label_offset(report["label_offset"], qc_dir / "label_offset.png")

    fits = run_limb_fits(reader, frames)
    fits.to_parquet(qc_dir / "limb_fit.parquet", index=False)
    plot_limb_fits(fits, reader.cache_size, qc_dir / "limb_fit.png")

    rng = np.random.default_rng(seed)
    n = min(50, len(reader.samples))
    picks = sorted(rng.choice(len(reader.samples), size=n, replace=False).tolist())
    for page, start in enumerate(range(0, n, 10)):
        plot_samples(reader, picks[start : start + 10], qc_dir / f"samples_{page:02d}.png")

    flagged = frames[frames["flags"] != ""]
    for page, start in enumerate(range(0, len(flagged), 36)):
        plot_flagged(reader, flagged.iloc[start : start + 36], qc_dir / f"flagged_{page:02d}.png")

    level1 = frames[frames["lvl_num"] == 1.0]
    if len(level1):
        plot_level1(reader, level1, store, qc_dir / "level1_registration.png")
