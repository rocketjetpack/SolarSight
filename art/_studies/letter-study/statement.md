# Darkest Pass, 21 August – 3 September 2015

## Statement

Thirteen daily images of the Sun in extreme ultraviolet (193 Å, light from iron at about 1.5 million K), recorded by NASA's Solar Dynamics Observatory from 21 August to 3 September 2015, laid on one disk without correcting for rotation. Each point keeps only the darkest value any of the thirteen recorded there. Half a rotation is the time the Sun takes to carry a feature from one edge of its face to the other, so the corona's dark regions appear as rows of copies stepping west, one a day. Active regions, the brightest things on the disk, vanish. Pale flecks inside the dark stayed brighter than their surroundings every day the darkness passed over them. The SCSS-Net annotators outlined the southern band as a coronal hole on nearly every day they labelled, and the dark ground in the north only on some. This record keeps both and does not decide.

## Mode

Documentary. Every disk pixel is one recorded 193 Å value, the darkest of thirteen at that
position, shown through one stated monotonic tone curve and a two-ink ramp. Nothing is
added. Off-disk is paper: the outer corona is censored in this data. The one declared
distortion is temporal: thirteen days are shown at once, with no derotation.

Hue is mood, not data: a cool iron-black to a warm pale grey (OKLab L 0.11 to 0.92) on a
warmer paper. EUV light has no colour.

## The rule

Take every 193 Å frame from half a solar rotation (13.6 days, the time the Sun takes to
carry something from one edge of its face to the other), one a day as the archive has them,
without turning any of them back. Lay them on one disk. At every point keep only the darkest
value any frame recorded there.

## Ledger summary

- **Selection:** the densest half-rotation windows in the archive tie at 13 frames (four
  windows); this one was chosen among the four by eye, for the most legible stamping. All
  13 available frames in it are used; 30–31 August are missing from the archive.
- **Transform:** native 4096 px JPEG2000 frames, converted to relative_log and registered
  in float; each area-averaged to 2496 px; per-pixel minimum; linear clip at −0.9 (darkest
  ink) and 0.0 (a typical single-day disk pixel; 4.6% of the disk sits at or above it and
  takes the lightest tone); OKLab ramp (monotonic, uniformity 0.41); 1 px anti-aliased limb;
  placed on US letter at 300 dpi; TPDF dither on quantisation.
- **Repair:** none. **Addition:** none.

## Edition and format

US letter portrait, 8.5 × 11 in, 300 dpi (2550 × 3300 px). Disk diameter 6.5 in, centre at
47% of the page height. Print master: 16-bit TIFF with sRGB profile and embedded colophon
(`print.tif`); review copy: 8-bit PNG (`print.png`). Intended for matte paper; the dark end
(L 0.11) is above the L 0.08 matte floor in stills.md. Not soft-proofed against a lab ICC
profile.

Files: `outputs/art/_studies/letter-study/20261121-181040-final/`

## Colophon (as embedded in the files)

```
Darkest Pass, 21 August - 3 September 2015

Mode: documentary

Thirteen daily images of the Sun in extreme ultraviolet (193 Å, light from iron at about 1.5 million K), recorded by NASA's Solar Dynamics Observatory from 21 August to 3 September 2015, laid on one disk without correcting for rotation. Each point keeps only the darkest value any of the thirteen recorded there. Half a rotation is the time the Sun takes to carry a feature from one edge of its face to the other, so the corona's dark regions appear as rows of copies stepping west, one a day. Active regions, the brightest things on the disk, vanish. Pale flecks inside the dark stayed brighter than their surroundings every day the darkness passed over them. The SCSS-Net annotators outlined the southern band as a coronal hole on nearly every day they labelled, and the dark ground in the north only on some. This record keeps both and does not decide.

Data:
  - {"sample_id": "2015_08_21__23_59_53_84", "time": "2015-08-21T23:59:53.840000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.2729436159133911, "censored_high_fraction": 0.00028717517852783203, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_21__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 86.79532546963739, "date_obs": "2015-08-21 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_08_22__23_59_53_84", "time": "2015-08-22T23:59:53.840000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.2735408544540405, "censored_high_fraction": 0.00012695789337158203, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_22__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 88.59261630388391, "date_obs": "2015-08-22 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_08_23__23_59_53_84", "time": "2015-08-23T23:59:53.840000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.27734410762786865, "censored_high_fraction": 0.00011140108108520508, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_23__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 89.28657037492317, "date_obs": "2015-08-23 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_08_24__23_59_53_84", "time": "2015-08-24T23:59:53.840000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.27702146768569946, "censored_high_fraction": 0.00014203786849975586, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_24__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 90.27418300653595, "date_obs": "2015-08-24 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_08_26__00_00_10_34", "time": "2015-08-26T00:00:10.340000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.2822401523590088, "censored_high_fraction": 0.00021350383758544922, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_26__00_00_17_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 92.42846741900256, "date_obs": "2015-08-26 00:00:17.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_08_26__23_59_58_34", "time": "2015-08-26T23:59:58.340000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.2870708107948303, "censored_high_fraction": 0.00014078617095947266, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_27__00_00_17_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 93.98250701590271, "date_obs": "2015-08-27 00:00:17.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_08_27__23_59_53_84", "time": "2015-08-27T23:59:53.840000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.2827377915382385, "censored_high_fraction": 0.00014156103134155273, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_27__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 91.77558077673346, "date_obs": "2015-08-27 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_08_29__00_00_10_34", "time": "2015-08-29T00:00:10.340000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.2746652364730835, "censored_high_fraction": 0.0004488229751586914, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_28__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 92.09649412932032, "date_obs": "2015-08-28 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_08_29__23_59_53_84", "time": "2015-08-29T23:59:53.840000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.27327150106430054, "censored_high_fraction": 0.00022077560424804688, "source": "native_jp2", "frame": "aia/193/2015/08/2015_08_29__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 92.88201712654615, "date_obs": "2015-08-29 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_09_01__00_00_05_84", "time": "2015-09-01T00:00:05.840000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.26641160249710083, "censored_high_fraction": 6.723403930664062e-05, "source": "native_jp2", "frame": "aia/193/2015/09/2015_09_01__00_00_05_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 97.80492076730609, "date_obs": "2015-09-01 00:00:05.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_09_02__00_00_10_34", "time": "2015-09-02T00:00:10.340000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.26771992444992065, "censored_high_fraction": 0.0001004934310913086, "source": "native_jp2", "frame": "aia/193/2015/09/2015_09_01__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 97.05805565097904, "date_obs": "2015-09-01 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_09_02__23_59_58_34", "time": "2015-09-02T23:59:58.340000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.2755737900733948, "censored_high_fraction": 8.26120376586914e-05, "source": "native_jp2", "frame": "aia/193/2015/09/2015_09_03__00_00_05_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 95.53648692282854, "date_obs": "2015-09-03 00:00:05.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}
  - {"sample_id": "2015_09_03__23_59_53_84", "time": "2015-09-03T23:59:53.840000+00:00", "wavelength_angstrom": 193, "unit": "relative_log", "registered": true, "shape": [4096, 4096], "censored_low_fraction": 0.27944886684417725, "censored_high_fraction": 2.9861927032470703e-05, "source": "native_jp2", "frame": "aia/193/2015/09/2015_09_03__23_59_53_84__SDO_AIA_AIA_193.jp2", "frame_store": "data/raw/helioviewer", "native_size": [4096, 4096], "decode_level": 0, "processing_level": 1.5, "median_byte": 93.41258798494025, "date_obs": "2015-09-03 23:59:53.840000+00:00", "registration": "float warp after unit conversion", "interpolation": 1}

What was done to the data:
  - [selection] window: start=2015-08-21 23:59:53.84, days=13.63765, frames=13 (one of four tied densest half-rotations (13 frames) in the archive; chosen among the four by eye for legible stamping)
  - [selection] frames: wavelength=193, sample_ids=['2015_08_21__23_59_53_84', '2015_08_22__23_59_53_84', '2015_08_23__23_59_53_84', '2015_08_24__23_59_53_84', '2015_08_26__00_00_10_34', '2015_08_26__23_59_58_34', '2015_08_27__23_59_53_84', '2015_08_29__00_00_10_34', '2015_08_29__23_59_53_84', '2015_09_01__00_00_05_84', '2015_09_02__00_00_10_34', '2015_09_02__23_59_58_34', '2015_09_03__23_59_53_84'] (every available 193 A frame in the window; none dropped)
  - [transform] native decode + float registration: source=Helioviewer JP2 4096 px, unit=relative_log
  - [transform] area resample: size=2496 (each frame averaged to print resolution before the minimum, so JPEG2000 noise is not selected)
  - [transform] per-pixel minimum over frames: derotation=none (no derotation: features are recorded where they were each day)
  - [transform] percentile_clip: low_value=-0.9, high_value=0.0
  - [note] clip at top: fraction_of_disk=0.04580244433283107 (pixels never darker than a typical single-day disk pixel (relative_log 0) all take the ramp's lightest tone)
  - [transform] ramp: anchors=[(0.11, 0.03, 290), (0.4, 0.03, 300), (0.8, 0.02, 80), '#ece4d4'], space=OKLab, lightness={'lightness_start': 0.10999999918138588, 'lightness_end': 0.9208534757441572, 'monotonic': True, 'max_reversal': 0.0, 'uniformity': 0.4145816677820025, 'max_step_ratio': 1.4799221157120745, 'flat_fraction': 0.0}
  - [transform] off-disk: paper=#f5f0e6, limb=1 px anti-aliased at 1.0 R_sun (outer corona is censored in this data; left as paper)
  - [transform] place: page=US letter portrait 8.5x11 in, 300 dpi, disk_diameter_in=6.5, centre_y_fraction=0.47, origin=(27, 303)
  - [transform] dither + quantise: method=TPDF, export.quantize

Credits:
  - SDO/AIA data courtesy of NASA/SDO and the AIA science team.
  - Images retrieved through the Helioviewer.org API.
  - Feature labels: SCSS-Net (Mackovjak et al. 2021, MNRAS 508, 3111), GPL-3.0.

Run: 20261121-181040-final  git 16761f45d1aa35ff6105a8d75abeb7c9d6c72e84 (dirty)
```
