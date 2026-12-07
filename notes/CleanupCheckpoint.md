# Code cleanup checkpoint

*Written 2026-11-24, when the work was paused. Base commit `1f69e99`; every change below is in
the working tree (`git status` lists them). Delete this file once the work is finished.*

The task: implement the dead-code and optimisation review, in order, and confirm that nothing
breaks. Every change was checked against the original code (`git show 1f69e99:<path>`), on
real data from `data/processed/*` wherever possible.

**State at pause:** the full suite passes (`375 passed`; it was 323 before the work), and
`ruff check src scripts app art tests` is clean (it had 6 issues before). The only unfinished
item is the fetch-plumbing consolidation (§2). It is in a consistent, passing state but hasn't
been reviewed.

## 1. Done and validated

### Performance

| Change | Where | Gain | Validation |
|---|---|---|---|
| Inversion check: mean through a 256-bin histogram; keywords read from the bytes already in memory; `decode_jp2` reused | `preprocessing/frame.py` | 621 → 459 ms per frame in cache builds | 42 real frames, all 7 channels: images and keywords bit-identical, ratio within 3e-16 |
| `channels_last`: a `TrainConfig` flag, default **off** so old runs evaluate as before; **on** in `configs/train*.yaml` | `training/trainer.py`, `analysis/evaluate.py`, `analysis/diagnostics.py`, `models/unet.input_memory_format` | Compiled step on the A6000: −12% at 1024 px, −30% at 512 | Eval metrics move by at most 4e-5 on real runs, same chosen thresholds; 2-epoch smoke run on the real 1024 cache |
| New `history.csv` columns: `train_seconds`, `data_wait_seconds`, `val_seconds`. The writer keeps an existing file's header, so resumed old runs can't shift columns | `training/trainer.py` | Shows what bounds an epoch | Tests, plus the smoke run |
| Per-epoch validation at threshold 0.5 only (the full sweep stays in the final evaluation) | `trainer.py`, `evaluate(thresholds=)` | Metrics step 6× cheaper, peak GPU memory 2.9 → 0.4 GiB | Identical values on two real runs |
| Dataset: vectorised B0, `cv2.LUT`, cached `mu_grid` when there is no scale augmentation | `data/dataset.py` | Filament dataset build 8.7 → 3.8 s; LUT step 32 → 19 ms | Validation and seeded training items bit-identical for 3 run configs |
| `contrast_surface`: float64 FFT on the label's bounding box + margin only | `preprocessing/labels.py` | 304 → 78 ms per label | 264 real labels: max diff 4e-15, same NaN pattern and argmax; brute-force test including the image edge |
| `archive.nearest`: `searchsorted` instead of a targets × files matrix | `data/archive.py` | 509 → 9 ms, no 1.4 GB matrix | 3,000 randomised trials with ties and duplicate times, plus a 77,760-file listing: identical |
| `FrameStore.verify`: fork process pool and one walk (threads don't help: the JP2 decode holds the GIL) | `data/frame_store.py` | 12× on 32 cores (~4.7 h → ~25 min for the whole store) | Scratch store with 7 kinds of injected fault: identical problem list and order, parallel and serial |
| Cache assembly: `frame_columns`, `check_train_cache`, `partial_dir`, `publish` shared by both builders; `groupby` median for daily times | `preprocessing/daily_cache.py`, `filament_cache.py` | Daily sample table 7.3 → 0.26 s | Rebuilt from the real `frames.parquet`: identical to the old code and to `samples.parquet` on disk |

### Dead code removed

- **Modules:** `data/fits_reader.py`, `inference/` (superseded by `analysis.diagnostics.predict`), `data/gong_registration.py` (its `gong_to_canonical` moved to `data/gong.py`, output-identical), `scripts/check_magfilo_alignment.py` and `app/streamlit_app.py`.
- **Symbols:** `Sample.label_for`, `splits.SPLITS`, the `aia_synoptic` re-export of `COLUMNS`, and the unused local in `scss_net_ingest` (re-ingesting both archives reproduces the 1,053 annotations on disk exactly).
- **`build_model_from_config`** became `models.unet.load_model_config`. It keeps the same checks and is now used by `scripts/train.py`.
- **Kept on purpose:**
  - `geometry.disk_mask`: the git-ignored sketches `art/seven-passes`, `art/tracks` and `art/years` import it.
  - `gong.LimbFit.to_pixels`: the round-trip test of `to_disk` uses it.
- **References updated:** links to removed files in the MAGFiLO notebook, `notes/GeneralNotes.md` and the `magfilo.py` docstring now say "in git history at 1f69e99". The README's status table, layout, config table and roadmap now match the code.

### Duplication consolidated (mine)

- **Geometry:** `disk_coordinates`, `to_heliographic`, `to_disk` and `fit_circle` are new in `preprocessing/geometry.py`.
  - `central_meridian_distance` is built on them. It is bit-identical over 3 sizes × 147 B0 values; the filament loss masks depend on it.
  - The scripts `probe_filament_model`, `check_filament_pseudolabels`, `check_disputed_ch_magnetic` and `export_unet_explainer` use them. Each replaced expression was checked identical, and the μ PNG is byte-identical.
  - `label_alignment.transformed` uses `transform_points`.
  - `report.limb_fit` and `gong.limb_fit_details` share only the circle fit: 679/679 real frames identical. The two limb searches stay separate because their windows, ray counts and rejection rules differ.
- **Tolerant F1:** `training.metrics.tolerant_counts` and `tolerant_f1` replace three copies (`filament_cache._agreement` and two scripts). Identical on 345 real multi-annotator samples and 1,000 random cases.
  - `SegmentationMetrics` (`metrics.json`) is deliberately unchanged. It dilates the unmasked maps, while the scripts mask first; on two filament runs the two definitions agree to 4 decimals.

### Art side (done by a helper agent; diff reviewed)

- **Speedups:** `apply_ramp`, outlines/derotate, `reel.line` bounding-box blend, `look.detail` via the new `tone.mgn_local`, in-place canvas copies, a vectorised `optimize_paths`, cached `Frame.radius`, and the header-only `Hires._index` read.
  - Film frame 3.2 → 1.4 s; with `--detail`, 11.2 → 3.55 s.
  - Every render is bit-identical, or within 1 level on about 4e-6 of pixels.
- **Shared code:** `animate.RawEncoder`, `encode_raw`, `transcode` and `ordered_map`, used by film, reel and single; `film.setup()`, so no more argv parsing at import; `extremes.degradation_by_day`; `frames.fill`; `outlines.load_stores`; `look.glow`/`contour`.
- **Deleted:** `art/rotation/{mock_frame,bands,areas,pilot}.py` and the timeline/stamp symbols in `look.py` that only they used.
- **Tests:** art tests went from 77 to 98, including the new `tests/test_art_rotation.py`.
- **Skill doc:** the helper also edited `.claude/skills/data-art/references/animation.md` to describe the new encoder. `.claude/` is untracked, so that edit has no git history.

## 2. In progress: fetch-plumbing consolidation (paused while it was being checked)

A helper agent was consolidating the Helioviewer/MAGFiLO fetch code when the work was paused.

**2026-12-06:** the filament work was removed (history at 640dbc0). So the MAGFiLO/GONG parts
of this section no longer apply: `data/label_frames.py`, `stored_records`, the
`fetch_magfilo*`, `convert_magfilo` and `measure_magfilo_alignment` scripts are gone, and the
`magfilo_gong.jsonl` comparison and the MAGFiLO fetcher checks (items 2, 3(1) and 3(5)) are
moot. Items 1–4 still stand for `fetching.py`, `daily_frames.py`, `scss_net_images.py`,
`download.py`, `fetch_helioviewer_jp2.py` and `fetch_aia_synoptic.py`. In §1, the rows and
notes that name `filament_cache`, `gong`, `label_alignment` or the filament scripts describe
code that no longer exists.

- **New:** `src/solarsight/data/fetching.py` (`load_latest`, `stored_records`, `drop_incomplete_final_line`, `run_lock`, `is_complete`, `fetch_frame`, `run_fetches`, `SweepStats`, `RunAborted`) and `tests/test_fetching.py`.
- **Modified:**
  - `data/daily_frames.py`, `data/label_frames.py`, `data/scss_net_images.py`, and `data/download.py` (`per_thread`).
  - `scripts/fetch_helioviewer_jp2.py`, `fetch_aia_synoptic.py`, `fetch_magfilo.py` (now `build_session` + `atomic_write`), `fetch_magfilo_images.py`, `convert_magfilo.py`, `measure_magfilo_alignment.py`.
  - `tests/test_download.py`.
- **State:** its tests pass (55 in the fetch-related files) and lint is clean. Its last message said its golden comparisons were "all identical", but the final report never arrived. **I haven't reviewed this diff.**

To finish:

1. Review the diff of the files above.
2. Re-run the golden comparisons: load every real manifest (`data/manifests/*.jsonl`, and MAGFiLO's `magfilo_gong.jsonl`) with the original loaders from `git show 1f69e99:<path>` and with the new `load_latest`, then assert the results are equal.
3. Check scope against the brief:
   - (1) one JSONL loader, including the four hand-parsers of `magfilo_gong.jsonl`;
   - (2) one `is_complete`;
   - (3) `scss_net_images` fetching via the shared path, with its exact-match and radius checks;
   - (4) one threaded run loop: confirm the manifest format, field order and resume/abort thresholds are unchanged, and whether `scss_net_images` now runs threaded;
   - (5) shared per-thread sessions; the MAGFiLO fetchers retry and write atomically.

   Public names used by scripts, notebooks or git-ignored art sketches must still work.
4. Full suite and full ruff.

## 3. Not done: proposals that need a decision

- **Validation data loading is about a quarter of a 1024 px epoch.** About 5.4 s of the 6–8 s validation is spent moving ~1 GB float32 batches, and 8 of the 15 input channels are planes with the same pattern every time (μ and availability). Options:
  - Build those planes on the GPU from the availability vector. This changes the dataset contract.
  - Keep the fixed validation set in pinned memory, about 10 GB at 1024.
- **`num_workers`:** 8 of 32 cores. Decide from the new `data_wait_seconds` column on the next real run.
- **Inversion check:** the remaining cost per cache-build frame is the second full-resolution decode, about 340 ms. Decoding at `reduce=1` (ratio shifts of 0.1–2.5%) or skipping the check for the daily cache would change QC values.
- **Ingest has no unit tests:** `tests/test_scss_net_ingest.py` is empty (it has been since it was created).
- ~~**`.gitignore` comment**~~ (fixed 2026-12-06): the comment said `art/cycles/profiles.py` is tracked for `bands.py`'s butterfly band. `bands.py` is gone, but the git-ignored `art/cycles/sketch_cycle.py` reads `profiles.py`'s output, so the file is still needed.
- **`ShardStore` prefix read:** `read(key, max_bytes=)` would let `art/rotation/hires.py` stop opening zip files itself.
- **`animate.RawEncoder` error path:** if ffmpeg itself dies, closing stdin can raise `BrokenPipeError`, which masks the original error.
- **`art/tracks/render.py`** (git-ignored) recomputes every past arc on every frame; left untouched.

## 4. How to check

```bash
.venv/bin/python -m pytest -q                    # 375 passed at the pause
.venv/bin/ruff check src scripts app art tests   # clean at the pause
```

The equivalence scripts from this session lived in the session scratchpad and may be gone.
They all followed one pattern, which is easy to repeat:
1. Load the original code with `git show 1f69e99:<path>`.
2. Run old and new on real inputs (cache images, `labels.json`, `frames.parquet`, real runs in `runs/`).
3. Assert exact equality, or state the tolerance.
