# SolarSight live

A container that runs SolarSight every hour and serves a page for scrubbing back through its
detections.
- **Every hour, at 15 minutes past,** it fetches the AIA frames from Helioviewer and runs the
  model on a CPU. It tracks coronal holes into a SQLite catalogue in `/data`. The frames go to
  a temporary directory and are deleted after each run; no image is kept.
- **The page** shows the catalogue frame by frame over Helioviewer's images, which the visitor's
  browser loads from Helioviewer directly. Each run stores its Helioviewer image IDs and the
  header values needed to place the outlines on those images.
- **The detections are model predictions,** not observations, and the page says so.

## Before the first build

1. **Push the code.** The image installs SolarSight from GitHub, so the commit you build must
   contain `solarsight.tracking` and `solarsight.service`.
2. **Publish the model.** Create the GitHub release `model-v1` and attach
   `solarsight-coronal-holes-v1.pt` (98 MB, SHA-256 `7d992b5e…bda9c30`; make it with
   `python scripts/export_model.py`). On first start the container downloads it into `/data`
   and checks the SHA-256 against `solarsight.inference.MODELS`.
3. **Copy in the seed.** Put the seed catalogue at `deploy/seed/solarsight-seed.sqlite`. Build
   it with `python scripts/build_site_db.py`: 49 MB, the daily archive from 2010-06 to
   2026-11. On first start the container copies it into the volume. Without a seed, the
   catalogue starts empty at the current hour.

The repository must be public: the build and the model download don't log in to GitHub.

## Run

```bash
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml logs -f        # each pass logs its runs
```

The page is at `http://<host>:8000/` and the API at `/api/status`, `/api/timeline`,
`/api/runs`, `/api/runs/{id}` and `/api/tracks/{id}` (documentation at `/api/docs`). For HTTPS,
put the container behind a reverse proxy.

### Without Docker Compose

If the host's Docker has no Compose plugin, run the same container with plain Docker, from the
repository root:

```bash
docker build -t solarsight-live deploy/
docker run -d --name solarsight --restart unless-stopped -p 8000:8000 \
  -v solarsight-data:/data -v "$PWD/deploy/seed":/seed:ro solarsight-live
docker logs -f solarsight
```

To keep the catalogue in a host directory instead of a volume, mount that directory at `/data`
(`-v "$PWD/data":/data`). With rootless Docker, also pass `--user 0:0`. In rootless Docker the
container's root is your own user on the host, so the files stay yours. The image's default
user maps to a subordinate ID, which can't write to a directory you own.

### Slides at /slides

The site also serves a talk's slides at `/slides/` when a folder with an `index.html` is
mounted at `/slides` (or named by `SOLARSIGHT_SLIDES`). The folder is read-only to the
container and needs no rebuild to change: replace its files and reload the page.

```bash
docker run ... -v "$PWD/slides":/slides:ro ... solarsight-live
```

With Podman on an SELinux host (Fedora, RHEL, Rocky, Alma), add `,Z` to each bind mount
(`/data:Z`, `/seed:ro,Z`, `/slides:ro,Z`), or the container can't read them. Everything in
the folder is public once served, speaker notes included if the page carries them.

## Catching up

Each pass starts from the newest time the catalogue has tried, whether that try worked or not.
- **More than 36 hours behind:** it steps one day at a time at 00:00 UT, the archive's cadence.
  Tracks open in the seed then continue instead of ending in a data gap. The seed ends on
  2026-11-21, so the first passes backfill from there.
- **Within 36 hours:** it steps hourly.
- **Per pass:** at most `SOLARSIGHT_LIMIT` frames, 12 by default.

Each outcome is recorded:
- **No frame on Helioviewer:** the hour is recorded as `no_data` and skipped.
- **Model or tracking error:** recorded as `error`; that pass stops, and the next one moves on.
- **Network failure:** nothing is recorded, so the next pass tries the same hour again.

## Update

The image installs the ref given at build time (`SOLARSIGHT_REF`, default `main`). A rebuild
picks up new commits:

```bash
docker compose -f deploy/compose.yaml build && docker compose -f deploy/compose.yaml up -d
```

A new version can change the tracking parameters. The catalogue records their hash and refuses
to continue under different ones; in that case rebuild the seed.

## Before going live: an hourly replay

The archive was tracked once a day. Hourly frames may flicker: holes split and rejoin, or merge
and separate, from one hour to the next. Measure this on a copy of the seed before relying on
the live catalogue:

```bash
docker compose -f deploy/compose.yaml run --rm solarsight sh -c \
  'cp /seed/solarsight-seed.sqlite /tmp/replay.sqlite &&
   solarsight-service replay --db /tmp/replay.sqlite --until 2026-11-28'
```

This tracks every hour from the seed's last day (2026-11-21) to `--until`, about 170 frames,
and prints births, deaths, merges, separations and splits per day. It puts them next to the
same rates over the archive's previous 90 days.

## Checking the image alignment

The page draws the outlines in each Helioviewer frame's own pixel geometry, read from its
header. Two checks in a browser:
1. **Any recent frame:** turn on *Limb*. The dotted circle should sit on the solar limb.
2. **2018-04-21:** a few days in April 2018 were taken with the spacecraft rolled 180°, so the
   raw image is upside down. The holes should lie inside their outlines. If they sit
   point-mirrored instead, Helioviewer renders rolled frames north-up, and the matrix (in
   `solarsight.tracking.outlines.disk_to_frame`) needs the roll left out.

## Settings

| Variable | Default | |
|---|---|---|
| `SOLARSIGHT_DB` | `/data/solarsight.sqlite` | the catalogue |
| `SOLARSIGHT_SEED` | `/seed/solarsight-seed.sqlite` | copied to `SOLARSIGHT_DB` if that doesn't exist |
| `SOLARSIGHT_HOME` | `/data` | where the model file is cached |
| `SOLARSIGHT_LIMIT` | `12` | most frames per hourly pass |
| `SOLARSIGHT_SLIDES` | `/slides` | a folder with an `index.html`, served at `/slides/` if it exists |
| `SOLARSIGHT_MODEL` | `coronal-holes` | a name in `MODELS`, or a model file path |
| `OMP_NUM_THREADS` | all cores | the model's CPU threads |
| `PORT` | `8000` | |
