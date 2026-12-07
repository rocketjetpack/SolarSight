"""Fetch the SDO/HMI line-of-sight magnetogram nearest each SCSS-Net frame.

Purpose: magnetic context for the coronal-hole model's disputed detections (the magnetic test
of ProjectReport §12.2, scripts/check_disputed_ch_magnetic.py, in git history at 640dbc0), and a
candidate HMI input. Coronal holes sit on one dominant magnetic polarity;
filament channels lie along polarity inversion lines and are balanced (Lowder et al. 2014,
ApJ 783, 142). The magnetograms say which of the two each dark region is.

Source: hmi.m_45s full-disk FITS (Gauss, 4096 px) from JSOC through the Virtual Solar
Observatory (sunpy Fido; no account needed). Helioviewer also serves HMI magnetograms, but as
8-bit JP2s whose byte scaling is not recorded in their headers, so they are not used.

For every frame of the chosen splits that has a labelled coronal hole: search +-window around
the frame time, fetch the nearest record. Writes <out>/<file>.fits and <out>/manifest.json
(sample_id -> file, T_OBS, gap). Resumable: frames already in the manifest with their file on
disk are skipped. Runs --workers fetches at once (VSO allows a few; keep it small).

    python scripts/fetch_hmi_magnetograms.py
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path

import pandas as pd

from solarsight.io import atomic_write

PURPOSE = ("magnetic test of coronal-hole detections: flux skewness inside each detection "
           "(Lowder et al. 2014) separates unipolar coronal holes from balanced filament channels")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, default=Path("data/processed/scss_net_v2"))
parser.add_argument("--splits", nargs="+", default=["validation", "test"])
parser.add_argument("--out", type=Path, default=Path("data/raw/hmi_m45s"))
parser.add_argument("--window", type=float, default=3.0, help="minutes either side")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--limit", type=int)
args = parser.parse_args()


def fetch(sample_id: str, time: str, out: str, window_min: float) -> dict:
    import sunpy.map
    from sunpy.net import Fido
    from sunpy.net import attrs as a

    t = pd.Timestamp(time)
    w = timedelta(minutes=window_min)
    res = Fido.search(a.Time(t - w, t + w), a.Instrument.hmi, a.Physobs.los_magnetic_field,
                      a.Provider("JSOC"))
    if not len(res) or not len(res[0]):
        return {"sample_id": sample_id, "error": "no record in window"}
    table = res[0]
    starts = pd.to_datetime([str(s) for s in table["Start Time"]], utc=True)
    k = int(abs(starts - t).argmin())
    files = Fido.fetch(table[k:k + 1], path=str(Path(out) / "{file}"), progress=False)
    if not files:
        return {"sample_id": sample_id, "error": f"fetch failed: {files.errors}"}
    m = sunpy.map.Map(files[0])
    obs = pd.Timestamp(m.date.isot, tz="UTC")
    return {"sample_id": sample_id, "sample_time": t.isoformat(), "file": Path(files[0]).name,
            "t_obs": obs.isoformat(), "gap_seconds": round((obs - t).total_seconds(), 1),
            "series": "hmi.m_45s", "content": m.meta.get("content"),
            "bunit": m.meta.get("bunit"), "quality": int(m.meta.get("quality", -1))}


args.out.mkdir(parents=True, exist_ok=True)
manifest_path = args.out / "manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
    "purpose": PURPOSE, "source": "JSOC hmi.m_45s via VSO (sunpy Fido)", "frames": {}}
samples = pd.read_parquet(args.cache / "samples.parquet")
todo = samples[samples.split.isin(args.splits) & samples.has_coronal_hole]
done = {sid for sid, e in manifest["frames"].items() if (args.out / e["file"]).exists()}
todo = todo[~todo.sample_id.isin(done)]
if args.limit:
    todo = todo.head(args.limit)
print(f"{len(todo)} frames to fetch", flush=True)

failures = 0
with ProcessPoolExecutor(args.workers) as pool:
    jobs = [pool.submit(fetch, r.sample_id, str(r.time), str(args.out), args.window)
            for r in todo.itertuples()]
    for n, job in enumerate(as_completed(jobs), 1):
        entry = job.result()
        if "error" in entry:
            failures += 1
            print(f"{entry['sample_id']}: {entry['error']}", flush=True)
            continue
        manifest["frames"][entry["sample_id"]] = entry
        atomic_write(manifest_path, json.dumps(manifest, indent=1).encode())
        print(f"{n}/{len(jobs)} {entry['sample_id']} <- {entry['file']} "
              f"({entry['gap_seconds']:+.0f} s)", flush=True)
print(f"done: {len(manifest['frames'])} frames in manifest, {failures} failures")
