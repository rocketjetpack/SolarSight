# Stills: techniques and print

Load at stages 4, 5 and 7 for still images. The recipes assume:

```python
import numpy as np
from solarsight.art import color, export, review, tone
from solarsight.art.sources import SolarArchive
archive = SolarArchive()
```

Techniques here are means, not concepts. Pick the one the concept calls for.

## Tone: getting from data to [0, 1]

| Data | Start with | Then |
|---|---|---|
| `relative_log` (default) | `tone.percentile_clip(x, limits=(lo, hi))` with fixed limits from `solarsight.md` | `tone.gamma(x, g)` to shape: it's x^(1/g), so g > 1 lifts shadows and g < 1 deepens them |
| `dn_per_s` (linear) | `tone.asinh_stretch(x, softening=0.01–0.1, mask=frame.on_disk())` | gamma; or `tone.mgn` for loop detail |
| Model probability | already [0, 1] | gamma to sharpen or soften the decision |

- **Percentiles over the disk.** Compute them over the disk (`mask=frame.on_disk()`),
  otherwise the off-limb floor drags the black point.
- **Fixed limits for a series.** Use the same `limits=` for every image so brightness
  means the same thing everywhere.
- **MGN** (`tone.mgn(frame.data)`, on `dn_per_s`) reveals fine loops and turns the 8-bit
  staircase in coronal holes into visible grain. Scale `sigmas` with resolution; the
  defaults suit 1024–4096 px. Compare `h` from 0.5 to 0.9.
- **Avoid crushing.** Check `(img[disk] <= 0).mean()` and `(img[disk] >= 1).mean()` on the
  disk. A few tenths of a percent is a choice; ten percent is lost data.

## Accumulation (Aggregator, Witness)

```python
ids = archive.sample_ids(wavelength=193)                 # time-ordered
stack = np.stack([archive.frame(i, 193).data for i in ids[:90]])   # (n, 1024, 1024)
mean, median, peak, spread = stack.mean(0), np.median(stack, 0), stack.max(0), stack.std(0)
```

- Mean gives an archetype (Salavon); median removes transients; max gives a solargraph;
  standard deviation shows where the Sun changes.
- **Without derotation, features smear east to west across days.** That smear is honest,
  and it may be the subject: the rotation made visible. For aligned stacks, reproject
  with sunpy (not in `solarsight.art`; promote it when a piece needs it).
- Masks accumulate the same way: `np.mean([archive.label_mask(i, "coronal_hole") for i in
  ids], 0)` gives how often each pixel was labelled a coronal hole.

## Time as space (slit-scan)

```python
col = 511
strip = np.stack([archive.frame(i, 171).data[:, col] for i in ids], axis=1)  # rows x dates
```

- Features crossing the central meridian draw diagonal tracks; gaps show as missing
  columns, so keep them or mark them.
- **Polar unwrap.** One ring per date at about 1.05 R☉:

```python
from skimage.transform import warp_polar
c, R = (1024 - 1) / 2, 0.390625 * 1024
polar = warp_polar(frame.data, center=(c, c), radius=1.28 * R, output_shape=(720, 512))
ring = polar[:, int(512 * 1.05 / 1.28)]   # 720 angles; stack rings over dates
```

## Masks as material

- **Cutout.** `np.where(mask, toned, background)` shows only coronal holes (a darkness
  archive).
- **Outlines from polygons**, the annotator's own line: `frame.to_pixels(p)` for each
  polygon in `archive.labels(sid)`. Draw with anti-aliasing (below).
- **Distance rings** around features, like isobars:

```python
from scipy.ndimage import distance_transform_edt
mask = archive.label_mask(sid, "coronal_hole", 2048)
d = distance_transform_edt(~mask)
rings = (np.floor(d / 12) % 2 == 0) & ~mask & (d < 120)
```

- **Dot fields** (Nancy Graves): Poisson-disk points inside a mask, their density or size
  following intensity.
- **Persistence.** Accumulated masks, as above.

## Model outputs (Machine-perception)

```python
from solarsight.analysis.diagnostics import load_run
from solarsight.art.sources import activations, logit_maps, probability_maps
run = load_run("runs/unet_7ch_scratch", device="cuda")
z = logit_maps(run, sid, size=2048)["coronal_hole"]          # smooth, upsampled before sigmoid
```

- **Off-disk output is meaningless.** `logit_maps` / `probability_maps` mask beyond the
  run's `loss_max_radius` (1.0 R☉) by default; without that, contours loop around the limb
  and the frame edge.
- **Confidence isolines.** `skimage.measure.find_contours(z, np.log(p / (1 - p)))` for p in
  (0.1, 0.5, 0.9) returns (row, col) polylines. Line weight or opacity carries confidence.
- **Probability as haze.** Use the probability as opacity over the image, not a
  thresholded fill.
- **Disagreement.** Draw the annotator's polygon and the model's 0.5 contour on one image,
  in two clearly different line styles.
- **Activations.** `trace = activations(run, sid)`; `trace.encoder[2][0]` is (C, h, w).
  Show them as small multiples of the most varied channels
  (`visualization.activations.top_channels`). Or project to three components:

```python
act = trace.encoder[2][0].float().cpu().numpy(); C, h, w = act.shape
X = act.reshape(C, -1).T; X -= X.mean(0)
_, _, Vt = np.linalg.svd(X, full_matrices=False)
pcs = (X @ Vt[:3].T).reshape(h, w, 3)   # tone each component, then compose
```

## Drawing lines and marks without chart furniture

To draw anti-aliased vector marks on a raster with matplotlib, use a full-bleed axes and
never show the axes:

```python
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
W, H, dpi = 3000, 3000, 300
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
ax.set_xlim(0, W); ax.set_ylim(H, 0)                     # pixel coordinates, y down
ax.imshow(rgb_background, extent=(0, W, H, 0), interpolation="none")
for poly in outlines_px:
    ax.plot(*np.vstack([poly, poly[:1]]).T, lw=0.6, color="#f3e6c8", alpha=0.9)
fig.canvas.draw()
img = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0
plt.close(fig)
```

`linewidth` is in points (1/72 in), so it is a physical width at the print's dpi.
`cv2.polylines(..., lineType=cv2.LINE_AA, shift=4)` is faster for thousands of lines.

## Composition

- **Two reading distances.** Check that the whole reads in `thumb.png` and that the 1:1
  crops reward close looking.
- **Crop into the disk** to remove the "picture of the Sun" icon (Celmins). Or use the
  full disk with generous negative space.
- **Margins** are part of the piece: `export.PrintSpec(..., margin=)` and
  `export.place(img, spec, background=, anchor=(0.5, 0.42))`. An anchor a little above
  centre sits at the optical centre. To review a placed print with a disk mask:

```python
canvas, pl = export.place(rgb, spec, background=paper, anchor=(0.5, 0.42),
                          return_placement=True)
review.review_set(canvas, run.path("review"), mask=pl.embed(frame.on_disk(0.97)))
```
- **Series.** Fixed format, fixed rhythm, a new variable each time (Dear Data, Felton).
- **Additions are ledger entries.** Grain, vignettes and glow are additions. Use them only
  if the concept needs them, and record them.

## Print

- **Size.** `export.PrintSpec(width, height, "in"|"cm", dpi=, margin=)`. Source pixels per
  printed inch: `export.ppi_for(4096, inches)`. 4096 px is about 34.7 cm at 300 ppi and
  69 cm at 150 ppi.
- **Viewing distance.** The eye resolves about 1 arcminute, so the needed ppi is about
  3438 ÷ viewing distance in inches. At 1 m that's ~90 ppi, at 50 cm ~175, at 30 cm ~290.
  Large prints are seen from further away.
- **Masters.** `run.save_tiff16` writes a 16-bit TIFF with an sRGB profile and the colophon
  embedded. Send the TIFF to the printer; use the PNG for screens and review.
- **Shadows.** Matte fine-art papers have a lower maximum density, so near-black (coronal
  holes) blocks up. Keep ramp dark ends at OKLab L ≥ 0.08 for matte, or ask the print lab
  for their paper's ICC profile and soft-proof with `PIL.ImageCms.buildProofTransform`.
- **Dither.** `export.quantize` dithers by default. Leave it on; the source is an 8-bit
  staircase.
- **Upscaling past native.** Use `place(..., interpolation="lanczos")`, and record a
  `transform` in the ledger. Better: design so pixels are honest at the viewing distance.
