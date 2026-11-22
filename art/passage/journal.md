
## 2026-11-21 18:43 UTC — sketches: order, tone, gutter, timeline

- **Run(s):** immerse (20261121-183644), sketch-tiles, sketch-order-gutter, film-sketch.
- **Changed:** from nothing to a full timeline at 1/8 scale.
- **Looked at:** energy and PCA sheets, 1:1 mosaics of all stages, order and gutter sheets,
  1:1 gutter crops, the timeline sheet.
- **Saw:**
  - PCA colouring gives each stage an arbitrary palette: rejected (fails *Motivated*).
  - Index order makes the bottleneck uniform noise. Spectral order on disk correlation
    gives a large-scale gradient (a pale band of strongly active channels at the top),
    which is structure from the data.
  - Per-stage tone keeps sparsity and relative strength; per-channel flattens it.
  - Without gutters, dark tiles merge and the 512-count is lost; 0.16 reads as graph
    paper; 0.08 chosen.
  - Timeline: the hourglass reads; the bottleneck sits small and alone for ~9 s.
  - The input opens with a big pale block: the 7 flat availability planes are the
    brightest calm thing on screen. True to what the network is given; visually heavy.
    Kept under the one-tone-per-stage rule, to judge at 1:1.
- **Scores:** none yet (sketch scale).
- **Next:** full 4K render; review the holds at 1:1 and the encoded film as stills.

## 2026-11-21 18:50 UTC — full render and review

- **Run(s):** film (20261121-184404): 4K ProRes master, 4K H.264, 1080p H.264, 12 holds.
- **Changed:** full-resolution render of the sketched timeline.
- **Looked at:** review sets of six holds (thumb, full, 1:1 crops in the mosaic footprint);
  encoded 4K and 1080p frames against the lossless holds at 1:1.
- **Saw:**
  - The 4K H.264 keeps the bottleneck's 16 px tiles and 1 px gutters almost exactly.
  - The 1080p copy merges them: halving breaks 1:1, as the brief expected.
  - The bottleneck sits as a 390 px square alone in the frame; its pale top band reads at
    thumbnail size.
  - The decoder5 crops are clean: soft stencil edges, limb arcs, no banding.
  - The input hold is the weakest frame: the 7 flat flag planes make a pale half-frame that
    can read as a layout error rather than as "information about information".
  - The dark lane's emergence is visible in decoder3–5, but easy to miss without the
    statement.
- **Scores:** Motivated 3, True 3, Holds alone 2, Two distances 3 (4K only), Surprise 3,
  Economy 3, Craft 2, Point of view 2. The finish line is met. Motion is not yet judged in
  playback.
- **Next:** the user watches the 4K film. Candidate revisions: the input-frame weight, and
  making the lane legible without text.
