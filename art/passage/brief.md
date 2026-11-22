# The Narrows (working title)

*Piece slug:* `passage`. *Started:* 2026-11-21. *Scale:* full piece

## 1. Observations (Immerse)

From `art/passage/immerse.py` on three curated days (typical 2013-10-15, contested dark
lane 2015-05-28, missing 131 Å 2013-09-11), run `unet_7ch_scratch`:

1. One prediction passes through **18,743,296 activations**. Input 3.9 M → stem 4.2 M →
   1.0 M → 0.52 M → 0.26 M → **131,072 at the bottleneck** → 0.26 M → … → 4.2 M → logits
   0.52 M. The quantity narrows 32× and widens again: an hourglass.
2. In the encoder, resolution halves while channels double: 512²×15 → 256²×64 → 128²×64 →
   64²×128 → 32²×256 → 16²×512. At the bottom the Sun is a 16×16 lattice described 512 ways.
3. At layer4 the disk is gone from individual maps. 512 tiles of 16 px read as a field of
   glyphs; only a faint disk silhouette survives in some.
4. By layer1 (receptive field 59 px), the 64 maps have already sorted the Sun into
   readings: active regions only (bright blobs on black), the coronal hole only (a white
   dagger), the limb only (a ring), quiet-Sun texture.
5. The colour-coded principal components show the coronal hole as its own region already
   at layer1.
6. Off the disk, every channel holds its own constant grey (its response to the fill
   value 0). The background of a mosaic is a patchwork of tones that says nothing about
   the Sun, only about the network's biases.
7. 7 of the 15 input planes are availability flags: flat fields of ones, information about
   information. On the missing-131 day one EUV tile is an empty grey square and its flag
   plane drops to 0.
8. The geometry plane (μ) is a smooth dome: the only geometry the network is given.
9. The last decoder block's 16 maps are near-binary stencils, several almost identical:
   white disks with black holes where the coronal hole and active regions are. Three hold
   only the limb ring. The representation collapses from texture to decision.
10. ReLU sparsity: 68% of stem activations are exactly zero, about half in the late decoder.
    No channel is dead at any stage.
11. Bottleneck energy concentrates on the northern coronal hole (typical day) and on the
    dark lane and the south limb (contested day).
12. The unlabelled dark lane of 2015-05-28 becomes a confident bright diagonal from
    decoder3 onward. The network is sure of something nobody drew.
13. Arcs and ring echoes sit at the limb in the last decoder maps and the logits: the
    network's behaviour where it was never trained.
14. Fine detail returns abruptly at decoder3–4. It arrives through the skip connections,
    not up from the bottleneck (the in-repo explainer measured this).
15. The input textures differ by channel: 304 Å is grainy with a dark limb (chromosphere);
    171 shows loop fans; 193 and 211 hold the coronal hole darkest.
16. Logits are signed (median −1.9 on the typical day); the coronal-hole logit is a
    soft-edged disk of decisions, thresholded at 0.4 probability.
17. Tiled at 1:1 with off-disk greys, a stage looks like a photographer's contact sheet: 64
    exposures of one subject through 64 different processes.
18. Of the 24.5 M parameters, 13.1 M sit in layer4: most of the network's learned knowledge
    lives where the image is smallest.

**Already taken:** `outputs/unet_explainer/` shows each stage's top 16 maps with
explanatory text, receptive fields, attributions and ablations. A didactic panel per stage
is done.

## 2. Concepts

1. **The Narrows.** A film that makes you feel the network compress the Sun into almost
   nothing and rebuild it as a decision, by passing one day through all twelve stages
   under one rule: every activation is one pixel. (Machine-perception, Reducer)
2. **Census.** A print that makes you see the full anatomy of one decision by laying all
   18.7 M activations at 1:1 in a U. (Aggregator)
3. **Typology.** A grid that makes you see how the network divides the Sun into readings,
   by sorting layer1's 64 maps into families, like the Bechers' typologies. (Humanist,
   Aggregator)
4. **Thread.** A film that follows one line of meaning from 171 Å texture to the
   coronal-hole stencil, by chaining the most similar map from stage to stage.
   (Machine-perception)
5. **Aperture.** A film that makes you feel how far the network looks, by opening a window
   on the Sun from 7 to 899 px as one output pixel's receptive field grows. (Scale-shifter)
6. **What absence does.** A piece that makes you see the network handle a missing channel,
   by differencing every stage with and without 131 Å. (Investigator)
7. **Passage of the lane.** A film that makes you see the network come to believe in a
   lane nobody labelled, by following the lane's activation through every stage to the
   annotators' empty outline. (Investigator, Machine-perception)
8. **Hourglass.** A film that makes you see the Sun pixelate into a 16×16 lattice and
   resolve again, by showing only per-stage activation energy. (Reducer)
9. **Depth-scan.** A still that makes you see depth as time, by stacking the same column
   through every stage for consecutive days. (Witness, Rule-writer)
10. **Resting state.** An abstract grid that makes you see the network's biases, using
    only each channel's off-disk grey. The Sun appears as negative space. (Instrumentalist)
11. **Glyphs.** A plotter sheet that makes you see the network's vocabulary for one Sun,
    by hatching the 512 bottleneck tiles. (Rule-writer)

**Cut** to a shortlist with the two questions (is the data load-bearing? would I make
this if no tool made it easy?): 1, 2, 7, 8. Rejected: 3 needs a hand-made labelling to
mean anything. 4 builds a path that doesn't exist in the network. 5 is the explainer's
receptive-field section in motion. 6 is a diagnostic. 9 and 10 are interesting but don't
answer "input through each layer to output". 11 depends on another medium.

| # | Concept | Mode | Motivated | True | Surprising | Holds alone | Feasible | Not taken | Total |
|---|---|---|---|---|---|---|---|---|---|
| 1 | The Narrows | MP + RD | 3 | 3 | 3 | 2 | 3 | 3 | 17 |
| 2 | Census | AG | 3 | 3 | 2 | 3 | 3 | 3 | 17 |
| 7 | Passage of the lane | IV + MP | 2 | 2 | 3 | 2 | 2 | 3 | 14 |
| 8 | Hourglass | RD | 2 | 3 | 2 | 2 | 3 | 2 | 14 |

**Chosen:** 1, *The Narrows*. It is the film the request describes; Census is its natural
still companion if one is wanted later. **Runners-up:** 2, 7. Concept 7's risk is the
*True* criterion: a film that ends on the empty annotation can read as "the model was
right". The chosen piece keeps the contested day as its subject but makes no claim.

**Spine mode:** Machine-perception. **Counterweight:** Reducer. One rule, one-pixel
honesty, monochrome. This checks Machine-perception's failure, latent-space soup.

**Precedents it answers:**
- **Lisa Jevbratt, *1:1*:** one pixel per item, no aggregation. Here, one pixel per
  activation.
- **Knowlton & Harmon; Chris Jordan:** a whole that reads from far away and true units up
  close.
- **Memo Akten, *Learning to See*:** the network sees through what it knows. Here, the
  viewer watches the seeing happen.
- **The Eameses, *Powers of Ten*:** steady travel through scale, here through
  representational scale.
- **What it does that they don't:** it is the anti-Anadol. The latent space is shown
  literally, every number accounted for, no fluid.
- **It is not the in-repo explainer.** It shows every map, not a top 16. It has no text.
  The quantity itself is the subject.

**The rule, in prose:**

> Take one day and run it through the network. At each of the twelve stages, lay out every
> map the network holds side by side, one activation to one pixel, in a near-square grid
> at the centre of a dark frame; brighter is more active. Hold each stage, then pass to
> the next; the canvas is only ever as large as what the network is holding.

## 3. Fidelity contract

- **Colophon mode:** documentary for every hold: pixels are activations, by a stated
  monotonic curve per stage. Transitions are declared resampling.
- **Mapping:** direct; focus extrinsic (the viewer feels compression and decision, not
  values).

| Data | Visual variable | Mapping | Why (motivation) |
|---|---|---|---|
| Activation value | Lightness | Per stage: asinh on ReLU stages (0 = dark), percentile clip on the signed input and logits | Activation as light: firing is brightness |
| Spatial position in a map | Position in its tile | Identity, 1:1, nearest | The network's own grid; coarseness shown as is |
| Channel | Tile in a grid | Similarity order (spectral), serpentine | Neighbours share meaning; structure from the data, not from index order |
| Stage | Time | One hold per stage, fixed beat | The passage is the time axis |
| Activation count | Area on screen | 1 px per activation | The hourglass is the data |

**Must stay true:** every pixel of a hold is one activation. Grid shapes, tile sizes,
sparsity (zeros stay dark) and dead space stay true.

**May be transformed:** the tone curve per stage (stated); channel order (stated, data
driven); gutters between tiles; transitions (resampled, declared).

**Planned repairs or additions:** none. 1-px gutters are layout, recorded as a transform.

**The tensions that matter:**
- **Legibility vs mystery:** no labels or stage names on screen. The colophon carries the
  map.
- **Sublime vs intimate:** the bottleneck must feel small and alone. 131,072 numbers hold
  the whole Sun.

## 4. Format spec

- **Medium:** film. 4K UHD master (3840 × 2160), 24 fps. ProRes 422 HQ master plus H.264.
  A 1080p H.264 copy for sharing; that one is downsampled, so not 1:1.
- **Scale check:** the largest stage, the stem, tiles to 8 × 8 × 256 = 2048 px plus
  gutters. That fits the 2160 px frame height at 1:1. The bottleneck is about 390 px, 18%
  of the height.
- **Length:** 12 holds of about 2.5 s plus 11 transitions of about 1.25 s, about 45 s.
  Logits cut back to input, so the film loops.

## 5. Data selection

- **Day:** 2015-05-28 23:59:54 UT (`2015_05_28__23_59_54_84`), test split. Chosen for the
  unlabelled dark lane that the network detects (observation 12); recorded as a
  `selection` in the ledger.
- **Channels:** all 15 network inputs, as the network sees them (`sources.model_input`).
- **Run:** `runs/unet_7ch_scratch` (best.pt, epoch 99), float32 forward pass.
