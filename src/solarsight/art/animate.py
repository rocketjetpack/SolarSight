"""Moving images: timelines that respect real time, easing, accumulation, encoding.

Requires the ``art`` extra for encoding (``uv sync --extra art``): ffmpeg comes from the
``imageio-ffmpeg`` wheel, since none is on the PATH.

SolarSight's archive is about one frame a day with gaps of up to 9 days, and the Sun
rotates ~13 degrees between frames. So:

- ``timeline`` maps real observation times onto output frames and says what to do in
  gaps (hold the last frame, show blank, or crossfade). Gaps are data; a gap policy
  belongs in the ledger.
- Crossfading consecutive days ghosts, because every feature has moved. Prefer hard
  cuts at a steady rhythm, accumulation, or derotation (not provided here).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EASINGS = ("linear", "smoothstep", "in_out_sine", "in_out_cubic")


def ease(t, kind: str = "in_out_sine"):
    """Easing on [0, 1] -> [0, 1] (array or scalar)."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    if kind == "linear":
        return t
    if kind == "smoothstep":
        return t * t * (3 - 2 * t)
    if kind == "in_out_sine":
        return 0.5 - 0.5 * np.cos(np.pi * t)
    if kind == "in_out_cubic":
        return np.where(t < 0.5, 4 * t**3, 1 - (-2 * t + 2) ** 3 / 2)
    raise ValueError(f"kind must be one of {EASINGS}")


def loop_phases(n_frames: int) -> np.ndarray:
    """Phases in [0, 1) for a seamless loop: the frame after the last is the first."""
    return np.arange(n_frames) / n_frames


@dataclass(frozen=True)
class Beat:
    """One output frame: show item ``a`` blended toward item ``b`` by ``t`` (or blank)."""

    a: int | None  # index into the input sequence; None = blank (a gap)
    b: int | None
    t: float  # 0 shows a, 1 shows b
    time: np.datetime64 | None = None


def timeline(
    times: Sequence, *, fps: float, seconds_per_day: float, gap: str = "hold",
    transition: float = 0.0, max_gap_days: float | None = None,
) -> list[Beat]:
    """Output frames for observations at ``times``, paced by real time.

    One day of solar time lasts ``seconds_per_day`` of screen time, so a 3-day gap lasts
    three times as long as a 1-day step: the rhythm is the archive's rhythm.

    ``gap`` policy between observations:
      - ``"hold"``: keep showing the last observation (default).
      - ``"blank"``: show nothing after ``max_gap_days`` (default 1.5) without data.
      - ``"cut"``: like hold, named for clarity when ``transition`` = 0.

    ``transition`` (seconds) crossfades into each new observation. Keep it 0 for daily
    solar frames unless the concept wants ghosting.
    """
    if gap not in ("hold", "blank", "cut"):
        raise ValueError("gap must be 'hold', 'blank' or 'cut'")
    if len(times) == 0:
        return []
    import pandas as pd

    t = pd.to_datetime(list(times), utc=True).tz_convert(None).values.astype("datetime64[s]")
    if np.any(np.diff(t).astype(np.int64) < 0):
        raise ValueError("times must be in order")
    days = (t - t[0]).astype(np.int64) / 86400.0
    total = days[-1] + 1.0
    n_frames = max(1, int(round(total * seconds_per_day * fps)))
    max_gap = 1.5 if max_gap_days is None else max_gap_days
    trans_days = transition / seconds_per_day
    beats = []
    for k in range(n_frames):
        d = k / (seconds_per_day * fps)
        i = int(np.searchsorted(days, d, side="right") - 1)
        stamp = t[0] + np.timedelta64(int(d * 86400), "s")
        if gap == "blank" and d - days[i] > max_gap:
            beats.append(Beat(None, None, 0.0, stamp))
            continue
        since = d - days[i]
        if trans_days > 0 and i > 0 and since < trans_days:
            beats.append(Beat(i - 1, i, float(ease(since / trans_days, "smoothstep")), stamp))
        else:
            beats.append(Beat(i, i, 0.0, stamp))
    return beats


def render_beat(beat: Beat, frames: Sequence[np.ndarray] | callable, blank: np.ndarray):
    """The image for one beat; ``frames`` is a sequence or a function index -> image."""
    get = frames if callable(frames) else frames.__getitem__
    if beat.a is None:
        return blank
    a = get(beat.a)
    if beat.b is None or beat.b == beat.a or beat.t <= 0:
        return a
    return (1 - beat.t) * a + beat.t * get(beat.b)


def accumulate(frames: Iterable[np.ndarray], mode: str = "max",
               decay: float = 0.95) -> Iterator[np.ndarray]:
    """Running accumulation, one output per input (a solargraph building up).

    ``max``: running maximum. ``mean``: running mean. ``decay``: each frame added onto
    the previous total times ``decay`` (trails), then normalised by the geometric sum.
    """
    acc = None
    norm = 0.0
    for n, f in enumerate(frames, start=1):
        f = np.asarray(f, dtype=np.float32)
        if acc is None:
            acc = f.copy()
            norm = 1.0
        elif mode == "max":
            np.maximum(acc, f, out=acc)
        elif mode == "mean":
            acc += (f - acc) / n
        elif mode == "decay":
            acc = acc * decay + f
            norm = norm * decay + 1.0
        else:
            raise ValueError("mode must be 'max', 'mean' or 'decay'")
        yield acc / norm if mode == "decay" else acc.copy()


def slit_scan(frames: Iterable[np.ndarray], index: int, axis: int = 1) -> np.ndarray:
    """Stack one column (axis=1) or row (axis=0) from every frame: time becomes space.

    Returns (H, n_frames[, 3]) for columns or (n_frames, W[, 3]) for rows.
    """
    cuts = [np.take(np.asarray(f), index, axis=axis) for f in frames]
    return np.stack(cuts, axis=1 if axis == 1 else 0)


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise RuntimeError("no ffmpeg: run `uv sync --extra art` (imageio-ffmpeg)") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


CODECS = {
    # H.264 for sharing: needs even dimensions and 4:2:0 chroma.
    "h264": (["-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"], ".mp4"),
    # ProRes 422 HQ, 10-bit: an editing/archival master.
    "prores": (["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"], ".mov"),
    # VP9 for the web.
    "vp9": (["-c:v", "libvpx-vp9", "-b:v", "0", "-pix_fmt", "yuv420p"], ".webm"),
}


class FrameWriter:
    """Write frames as PNGs into a directory, then encode them with ffmpeg.

    >>> writer = FrameWriter(run.path("frames"), fps=24)
    >>> for beat in beats: writer.add(render_beat(beat, frames, blank))
    >>> writer.encode(run.path("loop.mp4"), codec="h264", crf=16)
    """

    def __init__(self, directory: str | Path, fps: float = 24.0, dither_seed: int = 0):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.count = 0
        self.seed = dither_seed

    def add(self, image: np.ndarray) -> Path:
        from solarsight.art.export import save_png

        path = self.dir / f"frame_{self.count:05d}.png"
        # Vary the dither seed per frame so grain moves like film grain, not a fixed screen.
        save_png(path, image, seed=self.seed + self.count)
        self.count += 1
        return path

    def remove_frames(self) -> None:
        """Delete the PNG frames (dithered 1024 px frames are ~2 MB each). Encode first."""
        for path in self.dir.glob("frame_*.png"):
            path.unlink()
        self.count = 0

    def encode(self, out: str | Path, codec: str = "h264", crf: int = 18,
               extra: Sequence[str] = ()) -> Path:
        if self.count == 0:
            raise ValueError("no frames written")
        if codec not in CODECS:
            raise ValueError(f"codec must be one of {sorted(CODECS)}")
        args, suffix = CODECS[codec]
        out = Path(out)
        if out.suffix != suffix:
            out = out.with_suffix(suffix)
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(self.fps),
               "-i", str(self.dir / "frame_%05d.png"), *args]
        if codec in ("h264", "vp9"):
            cmd += ["-crf", str(crf)]
        cmd += [*extra, str(out)]
        subprocess.run(cmd, check=True)
        return out
