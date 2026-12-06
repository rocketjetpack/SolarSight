# Animation and film

Load at stages 4, 5 and 7 for moving images. Needs the `art` extra for encoding
(`uv sync --extra art --extra dev`; ffmpeg comes from imageio-ffmpeg).

## First, what this archive can and can't do

- **Cadence.** About one frame per day (00:00 or 23:59 UT), with gaps of 2–9 days
  (`solarsight.md`). This is not a movie archive. A smooth NASA-style rotation movie
  needs 12-second or hourly data, which means new downloads, a decision to make with the
  user.
- **Rotation.** The Sun turns about 13° between frames, so every feature jumps.
  **Crossfading consecutive days ghosts**: two half-transparent Suns, features doubled.
  Avoid it unless ghosting is the concept.
- **What daily data is good at:** rhythm, persistence, accumulation, change over weeks and
  years, and the solar cycle. Design for those.

## Forms that suit daily data

- **The steady beat.** Hard cuts, one frame per day at a fixed duration. With
  `animate.timeline(gap="hold")`, the archive's own gaps become longer holds, so the
  rhythm *is* the data (Ross's daily rule, Galileo's sequence).
- **Gaps shown as gaps.** `timeline(gap="blank", max_gap_days=1.5)` shows nothing on days
  with no observation. That is honest and graphic, like cloudy days in *Solar Burn*.
- **Accumulation.** `animate.accumulate(frames, "max")` builds a solargraph over the
  film; `"decay"` leaves trails. Rotation turns into streaks: the Sun's spin made visible.
- **Fixed-position windows.** Crop a band of latitude, or the central meridian strip.
  Features enter, cross and leave; the frame stays still.
- **Slit-scan as film.** Grow a time–distance image column by column (`animate.slit_scan`
  on frames so far), so the still assembles over time.
- **Model over time.** The U-Net's probability for one feature, day by day: watch where it
  hesitates.
- **Cycling wavelengths** of one date (Rinsler & Walsh's *SUN*). The same moment seen at
  seven temperatures; no rotation problem at all.
- **Camera moves over one high-resolution frame.** Pan or zoom across a 4096 px frame
  (*Powers of Ten*, scaled down). Use easing (`animate.ease`) and integer-pixel crops
  resized with "area".

## Recipe: daily beat with honest gaps

```python
import numpy as np
from solarsight.art import animate, color, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio

archive = SolarArchive()
ids = archive.sample_ids(wavelength=193)[:40]
times = [archive.row(i)["time"] for i in ids]
beats = animate.timeline(times, fps=24, seconds_per_day=0.2, gap="blank", max_gap_days=1.5)
ramp = color.ramp(["#05030a", (0.55, 0.08, 60), "#f6ecd6"], 1024)

def render(i):  # one archive frame -> RGB, with fixed tone limits across the series
    f = archive.frame(ids[i], 193, size=1024)
    return color.apply_ramp(tone.percentile_clip(f.data, limits=(-0.7, 1.2)).image, ramp)

cache = {}
get = lambda i: cache.setdefault(i, render(i))
with Studio("daily-beat").run("193-blank-gaps", params={"spd": 0.2}) as run:
    for i in ids: run.data(i, wavelength=193, unit="relative_log")
    run.ledger.record("timeline", kind="selection", gap="blank", seconds_per_day=0.2)
    writer = animate.FrameWriter(run.path("frames"), fps=24)
    blank = np.zeros((1024, 1024, 3), np.float32)
    for b in beats:
        writer.add(animate.render_beat(b, get, blank))
    writer.encode(run.path("daily.mp4"), codec="h264", crf=16)
    writer.encode(run.path("daily_master.mov"), codec="prores")
    sheet_frames = [get(k) for k in range(0, len(ids), 4)]   # review as stills
    writer.remove_frames()                                    # PNG frames are ~2 MB each
```

## Pacing and loops

- **Seconds per solar day** is the main pacing decision. At 0.1 s, a month passes in 3 s
  and reads as flicker or rhythm. At 1 s, each day is a picture.
- **Loops.** `animate.loop_phases(n)` gives phases that wrap seamlessly. A daily sequence
  loops only if its first and last frames are similar. The 27-day rotation is a natural
  loop length.
- **Hold the first and last frames** a beat longer. A film needs an entry and an exit.
- **Fixed tone limits across frames.** Use `percentile_clip(limits=...)` with the same
  limits for every frame, or brightness pumps. `relative_log` keeps 2012–2015 consistent.

## Encoding

- `FrameWriter` saves dithered PNG frames. The dither seed changes per frame, so grain
  moves like film grain instead of sitting still as a screen pattern.
- **H.264** (`codec="h264"`, `.mp4`, yuv420p): for sharing. crf 14–18 for art; dimensions
  are padded to even.
- **ProRes 422 HQ** (`codec="prores"`, `.mov`, 10-bit): the master to keep.
- **VP9** (`codec="vp9"`, `.webm`): for the web.
- **Size.** 1024 frames from the cache are fast. 2048 or 4096 frames are native decodes,
  under 1 s each; budget minutes, not hours.
- **Long or 4K films** skip the PNG round trip: render frames in worker processes, dither each
  with `export.quantize(img, 8, seed=k, noise="rpdf")` (seed = frame number, so the grain
  moves), and pipe them straight into H.264 with `animate.RawEncoder(out, width, height,
  fps=...)`. Open the process pool *inside* the encoder's `with` (forked workers inherit its
  pipe; ffmpeg finishes only once they have exited), and take frames from
  `animate.ordered_map(pool, render, ks, ahead=2 * workers)` rather than `pool.map`, which
  queues every finished frame in memory when the workers outpace the encoder.
  `animate.transcode(film, out)` makes the 1080p copy. `art/rotation/film.py` is the worked
  example.

## Reviewing a film

You can't watch it, so review it as stills:
- **Contact sheet** of every Nth frame (`review.contact_sheet`), labelled with dates.
- **1:1 crops** of two or three single frames (`review.review_set`), for banding and
  flicker sources.
- **Frame-difference check.** `np.abs(f[k+1] - f[k]).mean()` per step shows pumping
  brightness or unintended jumps as spikes.
- **A slit-scan of the film itself.** One column through time shows the rhythm at a
  glance.
- Ask the user to watch it. Motion, flicker and pacing are only fully judged in playback.
