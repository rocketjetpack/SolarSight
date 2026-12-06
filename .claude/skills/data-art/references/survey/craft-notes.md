# Craft notes from the research (raw)

Part of the data-art survey (see `../survey.md`). These are the technique findings gathered
during the November 2026 research, kept with their sources. The working references
(`../stills.md`, `../color.md`, `../animation.md`, `../plotter.md`) distil them into recipes.
API names marked **[unverified API]** must be checked against the installed version before
use.

---

## 1. What a Helioviewer JP2 already is
- Helioviewer JP2s are not raw counts. In jp2gen
  ([`hvs_version6_aia.pro`](https://raw.githubusercontent.com/Helioviewer-Project/jp2gen/master/idl/sdo/aia/hvs_version6_aia.pro)),
  AIA data are exposure-normalised, scaled and clipped (e.g. 171 Å square root, 193 Å log10
  20–2,500 DN/s, 211 Å log10 7–1,500 DN/s), stored 8-bit, compressed at ~0.5 bits per pixel
  ([JHelioviewer](https://arxiv.org/pdf/1705.07628)).
- **SolarSight already handles this:** `src/solarsight/preprocessing/intensity.py`
  (`HV_SCALING`, `bytes_to_dn_per_s`) inverts the version-5 scaling, checked frame by frame
  against header means. Bytes 0 and 255 are censored (clipped flares are gone for good).
- Coronal holes, the darkest regions, are where 8-bit steps and JPEG2000 artefacts are worst.
  Either embrace them (Semiconductor) or smooth gently and say so in the ledger.

## 2. Colormaps
- **AIA standard maps are conventions, not perceptual designs.** sunpy credits them to
  `aia_lct.pro` by Karel Schrijver (12 April 2010), assembled from IDL colour table 3 ("Red
  Temperature") and power ramps; e.g. 171 = (IDL red, linear, IDL blue), 193 = (√ ramp,
  linear, quadratic) ([sunpy source](https://raw.githubusercontent.com/sunpy/sunpy/main/sunpy/visualization/colormaps/color_tables.py)).
  No documented design rationale found.
- **Kovesi:** "The most important factor in designing a colour map is to ensure that the
  magnitude of the incremental change in perceptual lightness of the colours is uniform."
  Flat spots "can hide a feature as large as one tenth of the total data range"; they come
  from piecewise-linear paths through RGB ([arXiv 1509.03700](https://arxiv.org/abs/1509.03700);
  `colorcet`).
- **Perceptual sets:** Crameri et al. 2020 ([Nat. Commun.](https://www.nature.com/articles/s41467-020-19160-7),
  `cmcrameri`); cmocean ([Thyng et al. 2016](https://tos.org/oceanography/article/true-colors-of-oceanography-guidelines-for-effective-and-accurate-colormap)).
- **Expressive departures, on purpose:** Semiconductor's black and white, Friedman's
  inversion, Doran's pinks and reds. Check any custom map's lightness curve so expressive
  colour doesn't invent structure.
- **Hobbs on colour** (see `contemporary.md`): weighted palettes (70/20/10), hue jitter at
  fixed saturation/brightness, regional palette switching, the squint test.

## 3. Tone mapping and enhancement
- **asinh** (Lupton et al. 2004): linear near zero, log for bright values
  ([arXiv](https://arxiv.org/abs/astro-ph/0312483)). astropy: `AsinhStretch`,
  `make_lupton_rgb(r, g, b, minimum, stretch, Q)` [unverified API for installed version].
- **MGN** (Morgan & Druckmüller 2014, [Sol. Phys.](https://link.springer.com/article/10.1007/s11207-014-0523-9)):
  local normalisation at several Gaussian scales, arctan(kC) compression, blended with a
  global gamma image. sunkit-image defaults: `sigma=[1.25,2.5,5,10,20,40], k=0.7, gamma=3.2,
  h=0.7`. SolarSight implements this in-house (`solarsight.art.tone.mgn`) because
  sunkit-image 0.7 needs Python ≥3.12.
- **WOW** (Auchère et al. 2023, A&A 670 A66): `sunkit_image.enhance.wow`, needs `watroo`;
  `bilateral=1` reduces halos ([source](https://raw.githubusercontent.com/sunpy/sunkit-image/main/sunkit_image/enhance.py)).
  Deferred.
- **RHEF** (Gilly & Cranmer, arXiv 2511.02798, 2025): radial histogram equalisation; function
  name in sunkit-image unverified. Relevant only for off-limb work.
- **Standard tools:** `skimage.exposure.equalize_adapthist` (CLAHE), `skimage.filters.unsharp_mask`,
  running- and base-difference images for change.
- **Presentation imaging** (Rector et al. 2007 [AJ](https://arxiv.org/abs/astro-ph/0412138),
  2017 [PASP](https://arxiv.org/abs/1703.00490)): chromatic ordering, "the filter that
  corresponds to the lowest-energy light is made red" (for AIA: 211→R, 193→G, 171→B); crop to
  draw attention; remove only "cosmetic defects"; avoid "true color". About 80% of novices
  read red as hot vs 60% of experts.
- **Further reading:** Jayanne English, "Canvas and Cosmos" ([arXiv](https://arxiv.org/abs/1703.04183));
  Kessler on the Hubble sublime ([MUSE](https://muse.jhu.edu/article/546281)).

## 4. Stacking and accumulation
- Per-pixel statistics over a time stack: mean (Salavon), median (removes transients),
  maximum (solargraph, flare trail), standard deviation (where the Sun changes).
- Align before stacking: derotate. [unverified API] recent sunpy:
  `propagate_with_solar_surface` with `reproject_to`.
- **Carrington synoptic maps:** reproject to Carrington coordinates, keep a strip around the
  central meridian (published widths 1.1°–13.3°), concatenate over a rotation
  ([Springer](https://link.springer.com/article/10.1007/s11207-019-1563-y)). CH masks
  accumulated the same way become a persistence map.

## 5. Slit-scan and time as space
- Golan Levin's catalogue ([flong](https://flong.com/archive/texts/lists/slit_scan/index.html)):
  still pictures of time-based events.
- Solar versions: same column or radial cut from every frame, stacked (time–distance plots);
  or unwrap the limb with `skimage.transform.warp_polar`, take a ring at ~1.05 R☉ per frame,
  stack the rings.

## 6. Flow fields and lines
- Hobbs's flow-field method ([tylerxhobbs.com](https://tylerxhobbs.com/words/flow-fields)),
  but with real angle fields from the data:
  - `skimage.feature.structure_tensor`: local orientation follows coronal loops.
  - `skimage.registration.optical_flow_tvl1` between consecutive frames: actual motion
    (beware: daily cadence ≠ motion; rotation dominates).
  - `sunkit_image.trace.occult2`: traced loops as polylines (gallery: `nsm1=3, rmin=30,
    lmin=25`) ([docs](https://docs.sunpy.org/projects/sunkit-image/en/latest/generated/gallery/tracing_loops.html)).
    Deferred with sunkit-image.
  - Gradient of `scipy.ndimage.distance_transform_edt` around mask edges: rings around
    coronal holes like isobars.
  - [unverified] PFSS field lines from HMI magnetograms (needs HMI data, not in SolarSight).
- Line-integral convolution (LIC) in numpy for a woven texture.

## 7. Small multiples and time-lapse
- Small multiples across wavelengths, cycle years, or U-Net layers.
- ffmpeg: H.264, `-crf` ~18, `yuv420p` for compatibility; keep a lossless or ProRes master.
- Pacing: Doran slowed 22 minutes of frames to 44; HALO slows collisions; Ross and the
  solargraphers compress time.

## 8. Print
- Giclée: archival pigment inks on cotton-rag or alpha-cellulose paper; an ICC profile per
  printer/ink/paper; soft-proof
  ([theprintspace](https://www.theprintspace.co.uk/help/knowledge-base/fine-art-print-colour-management/),
  [UDel](https://www1.udel.edu/cookbook/scan-print/iccprinting/icc-printing.html)).
- 4096 px at 300 ppi ≈ 34.7 cm; ≈ 69 cm at 150 ppi.
- Matte papers have lower maximum density; near-black coronal holes block up. Soft-proof and
  lift shadows.
- 16-bit TIFF via `tifffile` (Pillow can't write 16-bit RGB PNG); `PIL.ImageCms` for
  proofing transforms.

## 9. Pen plotter
- Generate geometry in Python, then vpype `linemerge linesimplify reloop linesort`
  ([vpype](https://vpype.readthedocs.io/)). vsketch exists but needs a GUI stack (skipped).
- Natural vector sources here: mask polygons straight from the cache (no raster round-trip),
  `skimage.measure.find_contours` on probability maps, hatching whose density follows
  intensity.
- Plotter artefacts are a feature (Hoff); two or three inks force structure (DesLauriers).

## 10. Suggested uses of U-Net internals (from research, unvalidated)
- Small multiples of channels; PCA of channels mapped to RGB; softmax/sigmoid entropy as
  haze; where model and image disagree as the "signature of the instrument" (Paglen,
  Semiconductor).
