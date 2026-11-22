# The Turning

*Piece slug:* `turning`. *Started:* 2026-11-21. *Scale:* full piece (second attempt at the
same request; follows *The Narrows*, `art/passage/`)

## 1. Observations

Shared with `art/passage/brief.md` (18 observations on the network's stages), plus:

19. *The Narrows* reads as a grid of grids; the Sun vanishes mid-film. "Darkest Pass" (the
    pilot study) is stronger because it keeps one recognisable disk and one physical
    operation. The next piece must keep the disk.
20. Every U-Net stage is registered to the same disk, so any region of the Sun can
    truthfully show what any stage holds there.
21. The visible hemisphere spans 180° of longitude; 12 stages × 15° = 180°.
22. The Sun turns ~13.2° a day (synodic). In the daily archive a feature advances about one
    15° band per frame: the rotation can carry each feature past every layer.
23. Activation energy is not a picture of the Sun: bands of energy read as a patchwork and
    features can't be followed across band edges (sketch-loop).
24. Linear read-outs of the network's own final answer, fitted per stage, put every band on
    one scale. Held-out R² by stage: input 0.55, stem 0.78, layer1 0.87, layer2 0.86,
    layer3 0.87, **layer4 0.71**, decoder1 0.73, decoder2 0.90, decoder3 0.96, decoder4
    0.99, decoder5 1.00. The answer is largely present early, dips at the bottleneck, and
    is rebuilt.
25. With read-outs, features are continuous objects across bands: an active-region group
    is smooth at the east limb, blocky across the central meridian, smooth again in the
    west (2015-06-03 → 06-11).
26. Saturated probabilities leave most of the disk a flat mid-tone; a softer curve shows
    the network's faint leanings in the quiet Sun.

## 2. Concepts (this round)

1. **Dial:** 12 stages as 12 clock wedges. Rejected: reads as a pie chart.
2. **Gores:** 12 stages as 12 bands of solar longitude. Chosen geometry.
3. **Gores of energy:** rejected after the loop sketch (observation 23).
4. **Gores of read-outs:** chosen. Every band answers the same question at its own depth.
5. **The Turning:** the gores over three weeks of daily frames; the rotation carries
   features through the network. Chosen form.
6. **Depth core:** one strip of the disk through all stages, stacked. Runner-up for a still.
7. **Agreement field:** per stage, where the layer already agrees with the final answer.
   Folded into 4.

**Spine mode:** Machine-perception. **Counterweight:** Witness (the archive's own daily
cadence, real time, gaps held).

**Precedents:**
- **Charles Ross, *Solar Burn*, and solargraphy:** the Sun's daily motion as the form.
- **Galileo's sunspot sequences:** rotation shown by sequence alone.
- **Memo Akten, *Learning to See*:** the machine's way of seeing as the subject.
- **What it does that they don't:** it couples the Sun's motion to the machine's depth.

**The rule:**

> Divide the visible Sun into twelve bands of longitude, east to west. In band k, show what
> layer k of the network already says about each place: darker for coronal hole, lighter for
> active region, at that layer's own resolution. Show every daily observation in turn, held
> for as long as the real time until the next.

## 3. Fidelity contract

- **Colophon mode:** interpretive. The read-outs are a lens fitted to the network, not the
  network's own activations. Everything else is exact.

| Data | Visual variable | Mapping | Why |
|---|---|---|---|
| Stage | Band of heliographic longitude | Stage k ↔ −90+15k … −75+15k, B0 per frame | Rotation carries features through the stages, one band about one day |
| Read-out of P(CH), P(AR) | Lightness | 0.5 + 0.5·(σ(0.35·z_AR+1.5) − σ(0.35·z_CH+1.5)) | The Sun's own grammar: coronal holes dark, active regions bright |
| Spatial grid of a stage | Pixel blocks | Nearest | Each layer's resolution shown as it is |
| Observation time | Film time | 1 s per solar day, hard cuts | The archive's real cadence; gaps held, not filled |

**Must stay true:** band geometry (real longitude, B0), each layer's grid, the read-outs'
values, the cadence.

**Declared additions:** hairline meridians at band edges.

## 4. Format

Film, 2160 × 2160, 24 fps, about 22 s loop. ProRes 422 HQ master, H.264 at 2160 and 1080.
Stills of three days.

## 5. Data selection

Window 2015-05-24 … 2015-06-13 (20 observations with all 7 channels). It is the densest
three weeks in the archive, and it begins on the contested dark-lane days. Run
`unet_7ch_scratch`. Read-outs fitted on 60 random training-split days, R² checked on 10
others.
