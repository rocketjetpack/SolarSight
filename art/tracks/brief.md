# Tracks (Skein, Drift)

*Piece slug:* `tracks`. *Started:* 2026-11-21. Concept from the user: run the model on
every day, track each region's centroid across the disk, draw the paths, fade them with a
30-day half-life, over a faint Darkest Pass.

## Observations

1. The model finds 7,483 regions on 868 dates (4,857 active regions, 2,626 coronal holes)
   above SPoCA's minimum areas.
2. Tracking by differential rotation gives 640 active-region tracks and 408 coronal-hole
   tracks of 3+ points. A typical track crosses in about 5 observations: the archive's
   1.7-day mean cadence.
3. Area-weighted mean |latitude| of active regions falls from 18.6° (2012 H1) to 13.4°
   (2015 H1), with 14.4° in 2015 H2. Spörer drift of about 5°.
4. The northern share of active regions drops to 35–37% in 2013 H2–2014 H1: the southern
   hemisphere peaked later in cycle 24.
5. With straight chords between observations, trails cut across the disk. Arcs along each
   latitude circle follow the sphere and bow with B0 through the year.
6. A 30-day half-life with fixed width is busy. Thinning old segments keeps it legible.
7. In the still, screen-blended threads at high opacity wash to white and hide the date
   colour. At 0.24 opacity the ochre (2012) outer edges and blue (2015) inner edges of
   both belts read.

## Decisions

- **Mode:** documentary for positions (model detections, spherical centroids,
  Carrington-frame tracking). Interpretive additions are declared: arcs between
  observations, the growing head, head dots and the date label.
- **The tracks are the model's predictions,** not the SCSS-Net labels.
- **Film:** 2048 px, 2 frames per day, 30-day half-life, rolling 193 Å darkest pass as a dim
  backdrop, active regions warm and coronal holes cool, width ∝ √area.
- **Still:** all tracks at 4096 px. Active regions screened in monthly layers coloured by
  date (ochre → blue); coronal holes faint neutral; dim four-year minimum behind.
