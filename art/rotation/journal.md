# Journal: Rotation

Runs in `outputs/art/rotation/<run-id>`.

## 2026-11-23: pilot, 28 Mar - 2 Apr 2015 (5 days, 1024 px, 30 fps)

Request: a year of 171 A at film speed, one rotation per minute, smooth motion, with the
features the models detect (from all channels) outlined.

- Data: JSOC AIA synoptic 171 A, 2-min cadence (3,271 files, 4.1 GB; `scripts/fetch_aia_synoptic.py`).
  One 10.8 h gap (1 Apr 05:28-16:14 UT); 4 short (4-8 min). A few frames carry QUALITY bits the
  training cache excludes (16, 21); dropped with the same rule. Header: DN per 0.6" pixel,
  EXPTIME 2.0 s, RSUN_OBS/2.4" = 400.6 px, the canonical 400 px radius.
- Window chosen from the daily predictions (on-disk areas): a large northern coronal hole,
  the southern polar hole, five active regions, several filaments. Stored prediction maps
  are raw network output off the disk (78-90% "detected" there); masked beyond 1.0 R_sun.
- Outlines: signed distance fields of each daily prediction (2048 px), rotated (Howard,
  synodic) to each film time, blended between days; drawn as a 1.6 px anti-aliased stroke over a
  4 px dark halo. At 1:1 the lines are smooth and sub-pixel, and the halo keeps them legible on
  bright loops.
- `tones`: the first tone (lo 0.9, hi 3.5 dex, gamma 0.9) was a flat orange disk. c2 (1.3, 3.3,
  1.4) gives dark coronal holes and bright loops with the corona fading by ~1.25 R; c5 (1.1,
  3.2, 1.3) keeps more corona. Using c2.
- `palettes`: cool (cyan holes, magenta active regions, mint filaments) separates the classes;
  pale (near-white) is quieter but holes and active regions are hard to tell apart.
- Films (330 frames, 11 s). Flicker measured on the disk as the mean |second difference| in
  time (steady rotation contributes little; loop flicker and texture shimmer do): nearest
  12.25 grey levels, shutter (all ~11 frames per film frame) 9.09, shutter4 9.31. At 1:1,
  nearest shows active-region loops brightening and dimming frame to frame; the shutters are
  steady. Fine 171 texture moving 1.4 px per frame aliases into shimmer; the shutter's 1.4 px
  motion blur is the temporal anti-aliasing. shutter4 keeps nearly all of the gain at about a
  third of the data.
- Gap fill, two bugs found and fixed: inverse-time weights crossfaded abruptly mid-gap; a 6 h
  per-side limit meant one neighbour only for most of a 10.8 h gap (frozen corona, then a jump
  over 3 frames). Now linear in time between the nearest frames on each side (each within
  12 h); on the disk each neighbour counts only where it saw the point (no limb seam). Through
  the gap the disk change is at most 6.3 levels per frame, below observed frames' ~7.
- Render: 330 frames in ~3 min on 16 processes (shutter4 reads 4 files per frame).

## 2026-11-23: key, and one film per feature in the channel its labels were drawn on

Feedback: "pretty great"; asked for a key, and the same film in the right filtergram per
feature. The labels' own channels: SCSS-Net coronal holes on 193 A, active regions on 171 A
(README); MAGFiLO filaments on GONG H-alpha. No AIA channel is H-alpha; 304 A is where those
filaments show as dark channels (GeneralNotes, MAGFiLO entry), so filaments go on 304 A.
- Versions: all-171, ch-193, ar-171, fil-304. Outline colours stay the same in every film.
- Key, bottom left: channel ("SDO/AIA 171 Å"), a line sample per feature drawn with the same
  stroke and halo as on the disk, and "outlines: model predictions". Pillow's default font has
  no Å (rendered a box); Fira Sans (installed), DejaVu Sans as fallback.
- 193/304 fetched as the shutter4 subset only (frames nearest the four sample times per film
  frame). Fetcher bug fixed: an empty hour listing made the time column object dtype.
- Tones: 193 A (1.35, 3.4, 1.5): its corona is bright to 1.2 R (median 1.78 dex), so lower
  black points fill the frame with bronze haze; coronal-hole outlines sit on the dark regions.
  304 A (1.0, 2.9, 1.4): at 1:1 the filament outlines enclose faint dark channels (broader and
  softer than H-alpha, as expected).
- Feedback: the pink active-region outline does not stand out on 171. Confirmed at 1:1 (pink
  sits in the same warm hues as the loops). Compared pink, violet, lavender, blue-violet, white:
  violet #a77bff (the complement of 171's gold, distinct from the cyan) reads best; blue-violet
  is too close to the coronal holes' cyan, white vanishes in the white-hot cores. Halo darkened
  0.45 -> 0.7 for all outlines.
- Films re-rendered with violet (`20261123-190127-pilot-film`): all-171, ar-171, ch-193,
  fil-304. Jitter (mean |second difference| on the disk): 8.6, 6.7, 4.6, 5.5 grey levels
  (193 and 304 have smoother texture than 171's loops). Gap: largest change per frame below
  each film's ordinary frame-to-frame change; off-limb crossfade gradual. At 1:1 violet reads
  on the loops. Known artifact: where an active region touches the limb its outline closes
  along the limb and the two lines merge into a thick hook; fade lines earlier near the limb
  (e.g. 0.97-0.99 R) or open contours there.
- `triptych.py`: ar-171 | ch-193 | fil-304 side by side, 3072 x 1024, one clock (checks the
  three films have the same frame count), each panel with its own key, no gutter. Seam check:
  193's corona reaches its panel edges (up to 35/255 at the seams) against pure black from the
  171 and 304 panels, a faint vertical step. Seams now fade to black over 48 px either side
  (cosine), a presentation `addition`.
- Date/time stamp (request): film time to the minute, UT, centred at the top, in the key's
  font (Fira Sans 19 px) with a soft dark shadow. Digits sit in equal-width cells, so the
  centred text does not shift as they change (the minutes change every frame: 21.8 min per
  frame). The time is the centre of the frame's 21.8 min window. The triptych moved into
  `pilot.py film triptych`: rendered from the data per frame (no re-encode of the single
  films), one stamp over all three panels, seams faded as before; `triptych.py` removed.

## 2026-11-23: double speed, bigger date

- Feedback: the date/time at the top gets lost (the triptych is seen scaled down). Now Fira
  Sans Medium 34 px (was Regular 19), stronger shadow; date bright, time in the key's dimmer
  grey (its digits change every frame and read as a blur in motion; legible when paused).
  Reads at half scale.
- Clock is now set on the command line (`fps=`, `rot=` seconds per rotation); outputs are
  named with it (`triptych-shutter4-60fps-30s.mp4`).
- 2x tests on the pilot window, no new data: 60 fps / 30 s per rotation (21.8 min per frame,
  as before: the same smoothness, twice the frames) and 30 fps / 30 s (43.6 min per frame,
  ~2.8 px per frame at disk centre; four frames averaged across 43.6 min, so the blur matches
  the motion). The unfinished 1x single films with the small stamp were stopped.
- Results: `20261123-194047-pilot-film-60fps-30s` (329 frames, 5.5 s) and
  `20261123-195026-pilot-film-30fps-30s` (164 frames, 5.5 s). Jitter per frame (mean |second
  difference| on the disk, 171/193/304): 60 fps 6.4/4.5/5.1 (the same as 1x at 30 fps);
  30 fps 10.3/7.7/8.6 (~1.6x: twice the motion and twice the evolution per frame, partly
  blurred by the 43.6 min average). At 1:1 the 30 fps frames are as clean as the 60 fps ones;
  the difference is between frames. At 2x the daily outline morph is visible: an active
  region's outline reshapes over a few frames as one day's prediction blends into the next.
- 2x results liked. Next: "a significantly longer render of more recent days as seen by the
  models". Chosen (user): cycle 25 maximum, 2024-01-01 to 2026-01-01, triptych, 30 fps, 30 s
  per rotation: 24,100 frames, 13.4 min, ~330 GB fetched.

## 2026-11-23: the long render (2024-2025), pipeline

- Model check for recent years (daily sweep, median on-disk area by year): active regions
  peak at the two maxima (6.9% 2014, 7.2% 2024), ~0 at the 2019 minimum; coronal holes grow in
  declining phases (9.7% 2016, 7.6% 2025); filaments follow activity. By eye on 2024-05-09,
  2025-09-14, 2026-11-09: active-region outlines on the May 2024 superstorm complex, coronal
  holes on dark 193 regions, filament arcs on dark 304 channels. Channels ~99-100% available.
- Degradation: the current aiapy correction table from JSOC is the same V10 (last epoch
  2020-06-01 to 2030, flat): officially no correction after mid-2020. Matched; tone curves set
  from the 2024-25 stacks themselves, by the pilot's rules relative to the disk percentiles.
- Refactor: `solarsight.data.aia_synoptic` (listing, nearest, download, read; tests),
  `frames.py` (composition, gaps), `look.py` (tone, outlines, key, stamp, seams); pilot.py on
  them, pixel-identical to before except the new limb fade (0.96-0.99 R, was 0.985-0.998:
  removes the active-region hook at the limb).
- `stack.py`: month by month, fetch only the four files per channel each film frame needs (and
  13 h either side, for gap neighbours), compose, store float16 log10 DN/s stacks
  (data/processed/rotation/30fps-30s/<wl>/<YYYY-MM>.npy + parquet index), delete the raw.
  ~6 GB of stacks per month for the three channels; ~14 GB raw at a time.
- `film.py`: renders from the stacks and cached outline fields (fields/<sample_id>.npy, 24 MB
  each), workers dither to 8 bits and frames pipe to ffmpeg (no PNG frames), one H.264 segment
  per month (resumable), joined by stream copy. Pilot month: May 2024.
- May 2024 stacked (after a fix: 2024 headers give T_OBS without a trailing Z, so it parsed
  tz-naive; `aia_synoptic.utc` now always returns UTC, tested): 1,023 frames per channel, 16
  filled, 0 failed; 12,590 files; compose 50 s. Download ~12-15 MB/s with 8 connections.
- Feedback: the 3:1 strip is awkward to display. Long film now 16:9, 3840 x 2160 (+1080p
  copy): panels at 1280 px (data upsampled 1.25x, cubic, in log intensity; outlines and text at
  final size), each panel's edges faded (EDGE 60 px), captions under each Sun (line sample,
  feature, channel), footer line; date above.
- Feedback: ideas for the bands. Proposed a two-year timeline from the models' own daily areas,
  a rotation counter, title/closing cards, event notes (need checking at source), honesty
  markers. User liked the timeline; mock at `outputs/art/rotation/mockups/timeline-2024-05-10-*`:
  three strips (panel order, outline colours), daily share of the visible disk (faint fill) and
  27-day mean (line), zero-based, scaled to each strip's 99th-percentile day; past bright,
  future dim, playhead and current-value dots; years marked. First mock had dark fringes along
  the fill (resizing a transparent layer); now drawn opaque on black. Daily areas:
  data/processed/rotation/areas_daily.parquet (2024: active regions 7.4%, coronal holes 3.2%;
  2025: 5.9%, 7.6% median).
- Full stack started (2024-01..2025-12, 12 connections).
- Timeline label moved above the graph (feedback). Then feedback: the strips' y-axes don't
  correspond; filaments (1-3% of the disk) looked as large as active regions (7-13%). Right:
  each strip was on its own scale, and the label saying so did not stop the misreading. Now one
  chart, one scale (0-18% of the visible disk; 99.5% of days below 16.5%), faint daily lines,
  bold 27-day means, gridlines labelled 5/10/15%. Filaments now sit low. The shared scale
  shows the cycle turning: coronal holes' 27-day share first passes active regions on
  2025-01-24 (quarterly means: AR 8.1% / CH 3.3% in 2024 Q2; 5.3% / 9.8% in 2025 Q2).
  `mock_frame.py` renders any stacked moment as a 16:9 frame.
- Top-band alternatives (user: dig deep). Proposed: the models' butterfly diagram (mission
  long, film span bracketed), the unrolled Sun (central-meridian strips), a 27-day recurrence
  chart (Bartels), a GOES X-ray seismograph, two time scales, a machine log (advised against),
  nothing. Mocked 1 and 2 (`bands.py`, `mock_frame.py --band=`), frame 2024-05-10:
  - butterfly: from art/cycles profiles (0.5 deg, area-weighted, within 70 deg of the central
    meridian), gaps filled along time, 27-day mean. A square-root scale lifted the models'
    scattered small marks (coronal holes ~4% of mid-latitudes typically) into a cyan haze;
    now linear, one shared scale, full at 35% of a latitude's area (belts p95 21%, polar holes
    to 100%, filaments p95 3%: faint, honestly). Reads: cycle 24 and 25 belts, the empty
    minimum, polar holes holding the minimum and vanishing near maxima, the southern polar
    hole returning in 2025. Weak: ~110 px tall at 1080p, the wings' drift subtle; vertical
    striping near the poles (the yearly tilt); nearly static in the film (the playhead crosses
    a ~200 px bracket in 13 min); overlaps piece C.
  - unrolled: sine-latitude (equal area), true proportions, 130 days (newest at left, as in
    Carrington maps), 171 A with the three outlines. Mock from the daily sweep + daily
    predictions; the film would use the 43.6-min stacks (no daily seams). At 1:1 rich: active
    regions as bright knots in violet, coronal holes cyan, filaments mint; at 1080p cyan and
    mint are hard to tell apart in the strip. Busy beside three Suns. For the film's first
    130 days it would either need Sep-Dec 2023 (~55 GB) or start empty and fill.
- Feedback: the unrolled strip in AIA's 171 colour is jarring. Tried 171 grey, 193 grey and
  outlines-only (`unrolled-styles-*`); chosen: 193 A in neutral grey (#d9d5cc at 62%):
  coronal holes dark inside cyan, active regions bright inside violet, filament channels dark
  threads; outline colours separable at 1080p (they were not on gold).
- In the film: a "tape" built once (film.py `build_tape`): one column per 1/px_day day (26.5 px
  per day at 4K), the 193 A stack frame nearest each column's time, shifted by Howard rotation
  for the difference; outlines from the outline fields (carried between daily runs) via the
  same `ol.distance`, then stroked in tape space; month labels on a matching label tape. Each
  frame reads a window with sub-pixel interpolation: the strip scrolls right with the disks'
  rotation (~24 px/s at 4K) and starts empty, filling from the left. Test on May alone: tape in
  5 s, a 4K frame in 3.2 s on one core; no daily seams (the mock's came from daily frames).
  `--tape-start` gives a test segment the full film's history; it is in the segment digest.
- Tone: highlight shoulder adopted (knee 0.8, exponential roll-off: flare cores keep loops).
  Local contrast: MGN blended directly lifted the black background into coloured squares,
  amplified far-corona noise and turned 193 coronal holes mid-brown (their darkness is the
  panel's content): rejected. A zero-mean detail term (MGN's local arctan z-score, finest scale
  dropped) weighted by sqrt(x)(1-x) and faded off the limb keeps the background black and holes
  dark; kept as an option (`--detail`), to be judged in motion (May tests both ways).
- Bug: film.py's degradation table covered only the film's dates; the strip's history and the
  tone sample read back to January (KeyError). Fixed (range from the earliest date read).
- `fetch4096.py` (request: 4096 px frames to downsample later): Helioviewer's static JP2 tree
  (/jp2/AIA/YYYY/MM/DD/<wl>/, ~2,430 files a day per channel, every file 1.08 MB); files
  nearest each film frame's N sample times; per-month manifests (resumable); disk guard.
  2024-25, three channels: N=1 ~78 GB, N=2 ~156 GB, N=4 ~312 GB. Checked on 2024-05-10 12:00:
  bytes inverted to DN/s and averaged to 1024 agree with the synoptic DN/s (median log10 ratio
  -0.004 / -0.000 / -0.002; 5-95% within +-0.07, +-0.05, +-0.13 dex for 171/193/304); clipped
  on the disk: byte 255 0.09% (171), byte 0 0.4% (193, 304). Sharpness at the 1280 px panel:
  4096 averaged down vs 1024 upsampled, 1:1 crops nearly identical, a marginal gain on fine
  threads. Worth it for larger renders (a single-Sun 4K disk ~2000 px), not for the triptych.
- May 2024 tests (`film-may-2024`, `film-may-2024-detail`), 4K + 1080p, 34 s. Render 358 s
  plain vs 850 s with detail (full film ~2.3 h vs ~5.6 h). Detail: crisper loops and network
  at 1:1, but frame-to-frame jitter (mean |second difference| on the disks, 1080p, 300 frames)
  rises ~50%: 171 10.0 -> 15.4, 193 6.2 -> 9.7, 304 7.2 -> 9.1 (shimmer).
- Downloads (request: 200-300 MB/s): cluster guidance caps bulk downloads at 1-2 Gbps, so the
  limiter is set to 200 MB/s. JSOC does not go near it: 8 connections ~15 MB/s, 12 ~23 MB/s,
  64 ~30-36 MB/s while downloading (per-client ceiling; no 429/503 seen). Restarted at 32
  connections (about the same speed, half the load on JSOC). ~2.3 h for the remaining months.
- Stacks complete (2024-01 to 2025-12, three channels): 24,121 frames each, frame indices
  continuous across months; filled across gaps 277 (171, 193) and 282 (304) frames (~1.2%), none
  missing; 0 failed files; 304 GB fetched, 142 GB of stacks kept, raw deleted. Throughput with
  32 connections 17-29 MB/s. Stopped here, no rendering (user: render only when asked).

## 2026-11-24: presentation styles (`mock_styles.py`, 2024-05-10 11:55 UT)

Field (survey): cinematic single-Sun timelapses (Doran, NASA) own spectacle; wavelengths as
small multiples or cycled in time (Rinsler & Walsh's *SUN*); Semiconductor keep the
instrument visible; the machine's perception is the open niche. Mocked:
- 1 triptych (the film's own frame): reads as an explanation; Suns at 1280 px.
- 2 one Sun, full height (2000 px panel), channel cycling: cinematic. The 1024 px stack
  upsampled ~2x is visibly soft at 1:1 next to the 4096 px JP2 averaged down (clear gain:
  fine loops resolved). The 171 -> 193 cross-fade at 50% mixes the two palettes into a muddy
  bronze; a cut at a rotation boundary or a dip through dark may read better.
- 4a the triptych as the models see it (grey channel + probability glow): the glows read as
  flat filled shapes (the models are near-certain inside regions); what they add is the
  sub-threshold marks: e.g. the long southern filament arc and faint coronal-hole patches,
  visible as glow but not outlined (below 0.433 / 0.40).
- 4b the Sun | the models' view (confidence as light on black): the strongest graphic of the
  three, but diagram-like; a gentler mapping and bloom would make it read as light.
- Storage (user: Ceph for bulk data, never home): `solarsight.data.shards` (zip shards, stored
  members, SHA-256 manifest, atomic, resumable, process-safe reads; tests), `scripts/
  archive_data.py` (copy | pack | verify), the 4096 fetcher writing shards (`--store`). Real
  tests: 725 synoptic FITS packed and verified in 6 s, members byte-identical; one month of 171
  4096 JP2s (1,019 files, 1.1 GB) fetched into one shard, verified, decoded at 2048 px,
  staging removed. JP2 decode and synoptic read now accept bytes.

## 2026-11-24: the cycle 25 film

- Full render (plain, no detail): `outputs/art/rotation/20261124-035155-film-cycle25/`,
  24,121 frames, 13.4 min, ~2.3 h on 24 workers. One defect: 2025-12-24 08:54-11:49 UT the 171
  and 193 disks are black for 5 frames, and the unrolled band carries a thin dark stripe after
  it (NaN cast to 8 bits).
- Cause: 34 JSOC synoptic files (17 each in 171 and 193, 09:00-11:54 UT) are all NaN, yet their
  headers read QUALITY 0, PERCENTD 100, MISSVALS 0, science mode. The QUALITY check passed them
  and the shutter mean spread the NaN. 304 was clean; Helioviewer's 4096 JP2s for those hours
  are full size. No other month had a NaN (any would have warned).
- Fix: `aia_synoptic.read` rejects files with any non-finite pixel (test added); December
  re-stacked for 171/193: the other 1,018 frames bit-identical, frames 772-774 now filled,
  771 and 775 observed from their 2 and 1 good files.
- Re-render: the tone sample (48 evenly spaced observed frames) shifted with the 3 fewer
  observed frames, which changed the segment key and would have re-rendered everything.
  `film.py --tones-from <run.json>` now reuses a run's tones (recorded, not part of the key);
  23 segments reused, December re-rendered (366 s). Final:
  `outputs/art/rotation/20261124-064540-film-cycle25/` (4K 4.7 GB, 1080p 1.0 GB).
- 4096 download finished: 72 shards, 72,310 JP2s, 77.6 GB on Ceph, 190 min at ~9 MB/s; 327
  near-empty files (29-73 KB) rejected by the size check and 53 frame times with no file:
  those frames are absent from the shards (a next-nearest fallback would recover most).

## 2026-11-24: jerks in the triptych; the 4K single-Sun test

- User: "points where the sun jerks around over less than a second". Measured in the film
  itself (each panel's frame-to-frame phase-correlation shift at 960 px, minus the local steady
  rotation): two kinds, all three panels together.
  - Quarterly, a few hours mid-day UT: 2024-01-10, 04-10, 07-24, 10-02; 2025-01-15, 07-23,
    10-01. The 304 limb fit puts the disk 12-24 px (1024 scale) off its header centre; the
    synoptic level-1.5 files are mis-registered while QUALITY is clean, the shutter average
    doubles the limb (n=3 of differently offset files), and the gap fills either side inherit
    part of the offset. Worst film jump: 2024-01-10 21:06, ~14 px at 4K in one frame.
  - Daily, one frame, ~2 px at 4K, 06:40-08:50 UT on runs of days in late January and late
    July / early August (both years): the same weeks and hours as the near-empty 4096 JP2s
    (e.g. 07:19 UT daily, 2024-01-17..31). Cause not identified.
  - The 304 limb fit (steepest outward drop on 720 rays, robust circle fit) is clean on the
    quiet disk (median 0.24 px) and finds the quarterly events; 171/193 limbs are too soft
    (+-2-4 px). It is too noisy for the 2 px daily twitches.
- 4K single-Sun test (`single.py`, style 2): 171 A + active-region outlines, 2024-05-01..15,
  Helioviewer 4096 JP2s from the shard store decoded at 2048, the triptych's tones. 462 frames,
  444 observed, 18 filled (14 QUALITY-excluded, 4 missing); 15.4 s; encoded in 175 s.
  No jerks (frame-to-frame shift 1.1-1.3 px at 960, steady). 1:1 crops: loop structure the
  1024 stacks cannot show.

## 2026-11-24: the short film (`reel.py`)

- User: title; the raw data going into a model and what it does; ~15 s triptych; ~30 s single
  Sun sweeping the three channels and their outlines.
- One clock and one day: the model section shows runs/unet_7ch_scratch on daily_2024_05_08
  (fp32, CPU; matches the stored bf16 predictions to 0.014), which is also the triptych's first
  frame (k 4224); the single Sun continues from k 4674 to 5573 (2024-05-22 .. 06-18), 171 ->
  193 -> 304 A, 10 s each, through 0.4 s dips to black (the cross-fade was muddy in the mocks).
  The window avoids the quarterly pointing events; one ~1 px twitch (2024-05-09 01:01) remains.
- Model section beats: seven channel tiles in AIA colours drain to grey ("numbers, not
  colours"); they stack into the 15-plane input; the U's stages appear with this day's six most
  varied maps each (nearest-neighbour enlarged so the 16 and 32 px stages show their blocks;
  display gamma 0.6, the maps are sparse); outputs masked beyond 1.0 R (the raw output off the
  disk is meaningless) over a faint disk; outlined at 0.40; then each map, resampled to its
  panel, moves into the triptych, the filament ensemble's map joins, the Suns fade in.
- Single Sun: circular vignette 1.12-1.27 R (the 193 and 304 corona reached the 2000 px panel's
  edges and showed its square); the triptych's 171 panel grows into it over 1 s.
- Refactors: `hires.Hires` (from single.py), `outlines.probability` (from mock_styles.py).
- v2 (user: the model section too fast; unsure about the unrolled strip): the model section
  played on a stretched timeline, beat by beat (WARP_OLD -> WARP_NEW: channels 7 s, stacking
  4.5 s, encoder 9 s, decoder 5 s, outputs 6 s, into the triptych 6 s; 37.5 s in all); the
  strip off (`film.py --no-band`, recorded only when off so the cycle25 segment key holds;
  `reel.py --band` restores it). 92.5 s: `outputs/art/rotation/20261124-173238-reel-reel/`.
- User: v2 is the keeper.
- v3 (user: nothing in the film about the GONG data behind the filament model): a 15 s
  filament beat between the outputs and the move into the triptych. The U fades, the CH/AR
  outputs hold; a MAGFiLO training image (2015_03_25__01_55_54_gong_U: Udaipur, three
  annotators, a long hooked filament clear in both) shows the GONG H-alpha JPEG masked to the
  disk (the archive JPEGs carry NSO's text, logo and a limb circle at ~0.99 R; stretch 1-99.97
  pct, which keeps plage unclipped), each annotator's outlines drawn on in turn; a copy of the
  outlines travels onto the paired AIA 304 frame (magfilo_v1, 11 s apart; the stored
  polygons, corrected onto AIA), then dims so the dark ribbons show; the ensemble's stored
  map for 8 May 2024 (1024 px, CMD fade as in the film) joins the outputs as a third tile and
  all three move into their panels together (the old in-place fade-in and its caption are
  gone). Captions say the network sees EUV only and learned from people's outlines on GONG.
  Credits add MAGFiLO (Ahmadzadeh et al. 2024) and GONG/NISP. 107.5 s.
