# Cycles: pieces from sixteen years of the Sun

*Piece family slug:* `cycles`. *Started:* 2026-11-22. *Scale:* quick sketches of several
concepts (the user's choice: "try out all of them"), then one or two taken to full pieces.

## The material

The daily sweep (`data/processed/daily_v1`): one frame per channel near 00:00 UT on 6,037
days, 2 June 2010 to 21 November 2026 (5,948 cached samples; 5,919 with a usable 193 Å frame).
The model `unet_7ch_scratch`'s coronal-hole and active-region predictions for every day, and
a filament model trained on MAGFiLO (predictions not yet run over the sweep).

What the longer record adds to the 2012-2015 pieces (from the daily-sweep validation and the
Wings piece):
1. It spans cycle 24's rise, maximum (~2014) and decline, the 2019-2020 minimum, and cycle
   25's rise and maximum (~2024-2025).
2. About 215 Carrington rotations: anything long-lived returns to the disk many times.
3. Active regions per day fall from 6.3 (2014) to 0.4 (2019); their mean latitude rises from
   13.6 deg (2014) to 24.4 deg (2020) as the new cycle starts high.
4. The share of coronal-hole area above 50 deg latitude rises from 34% (2014) to 77% (2020):
   polar holes dominate at minimum.
5. Model detections redraw Maunder's butterfly (Wings).
6. Missing days are real and dated (675 failed frames across channels); 2010 starts in June.
7. Bartels found 27-day recurrences in geomagnetic activity from invisible "M-regions";
   after Skylab they were identified with coronal holes (Krieger et al. 1973; Sheeley, Harvey
   & Feldman 1976). [verified, see sources in the conversation record]
8. Polar-crown filaments "rush to the poles" before each polar field reversal, ~0.4-0.7 deg
   per rotation (Xu et al. 2018; Cliver 2014). [verified]

## Concepts (one sentence each)

| | Concept | Modes |
|---|---|---|
| A | **Bartels Wheel**: see the Sun's recurring weather by laying each rotation as one turn of a spiral (time outward), each day's central-meridian strip at its Carrington longitude | Rule-writer + Witness |
| B | **Two Cycles**: see sixteen years breathe by laying every day's central-meridian latitude profile side by side | Witness + Reducer |
| C | **The magnetic cycle in one frame**: active regions to the equator, filaments to the poles, polar holes regrowing, from the model's detections | Investigator + Machine-perception |
| D | **Seventeen Suns**: the median Sun of each year, in a row | Aggregator |
| E | **Every Day**: 6,037 tiny disks in 27-day rows, gaps blank | Witness |
| F | **Darkness catalogue**: Darkest Pass for every half-rotation, gridded by year | Witness series |
| G | **Model habits atlas**: how often the model called each disk position CH / AR / filament | Machine-perception |
| H | **One point, sixteen years**: the disk centre's brightness each day, in 27-day rows | Reducer |
| I | **Labelled days**: the 868 human-labelled days in colour inside sixteen years of model grey | Investigator |
| J | **Seven temperatures**: B in all seven channels, stacked as a score | Instrumentalist |

Shortlist scores (motivated, true, surprising, holds alone, feasible, not taken; 1-3 each):
A 17, B 16, F 16, C 15. Sketch order: A, B, F, then C once a filament model is chosen; D, E,
H, J fall out of the same extraction and are cheap to add.

## Three-line briefs for the sketches

**A, Bartels Wheel.** *Concept:* the 27-day recurrence Bartels saw in geomagnetic records,
shown at its source. *Mapping:* angle = Carrington longitude (synoptic construction from each
day's central-meridian strip), radius = continuous Carrington rotation number (one spiral
turn per rotation, 2010 inside), position across the turn = latitude (north outward); tone =
193 Å relative_log. *Mode:* documentary; the one declared transform is the reprojection.

**B, Two Cycles.** *Concept:* the cycle as a texture of sixteen years. *Mapping:* x = date
(one column per day, missing days blank), y = latitude (north up), tone = 193 Å relative_log
averaged within +-3 deg of the central meridian. *Mode:* documentary.

**F, Darkness catalogue.** *Concept:* the cycle read through darkness alone. *Mapping:* one
Darkest Pass disk per Carrington half-rotation, in rows by year; tone as Darkest Pass. *Mode:*
documentary series.

**C, Magnetic cycle.** *Concept:* the magnetic cycle's three migrations in one frame.
*Mapping:* x = date, y = latitude; active regions, coronal holes and filaments as three inks
of the model's detections. *Mode:* interpretive (model predictions, named as such).

## Precedents

Bartels' 27-day recurrence diagrams (A); Maunder's butterfly and Hawkins's stripes (B, C);
Ross's *Solar Burn* and Paterson's *History of Darkness* (E, F); Salavon (D); Akten and
Lombardi (C, G).
