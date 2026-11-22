"""Measure the global GONG -> AIA scale the MAGFiLO polygons need (darkness scan).

For every MAGFiLO observation with AIA 193 and 304 frames (data/manifests/
magfilo_helioviewer.jsonl), the polygons (on GONG-frame coordinates, any recorded alignment
undone) are scaled about disk centre and the scale where they enclose the darkest flattened
AIA pixels is found; curves are summed over observations, with a bootstrap 95% interval.
Two checks run alongside: the same scan on each polygon's own GONG image (must give 1.000),
and a rotation scan on AIA at a fixed scale.

Run from the repository root, after scripts/fetch_magfilo_aia.py:

    python scripts/measure_magfilo_alignment.py

Writes data/annotations/filaments/magfilo_alignment.json, which scripts/convert_magfilo.py
reads to apply the correction, and magfilo_alignment.curves.npz (every observation's scan
curves, for plots).
"""

import argparse
import json
import multiprocessing as mp
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from solarsight.data.frame_store import FrameStore
from solarsight.data.gong import fit_limb, load_gray
from solarsight.data.gong_registration import gong_to_canonical
from solarsight.data.label_alignment import (
    flatten,
    parabolic_minimum,
    rotation_matrix,
    scale_matrix,
    scan,
    summed_minimum,
)
from solarsight.data.label_frames import load_label_manifest
from solarsight.data.magfilo import source_polygons
from solarsight.io import git_dirty, git_revision
from solarsight.models.filaments import FilamentObservation
from solarsight.preprocessing.frame import load_registered_frame

CHANNELS = (193, 304)
SIZE = 1024
SCALES = np.round(np.arange(0.98, 1.04001, 0.0025), 4)
ROTATIONS = np.round(np.arange(-1.5, 1.501, 0.25), 2)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--annotations", type=Path, default=Path("data/annotations/filaments/magfilo"))
parser.add_argument("--manifest", type=Path,
                    default=Path("data/manifests/magfilo_helioviewer.jsonl"))
parser.add_argument("--gong-manifest", type=Path, default=Path("data/manifests/magfilo_gong.jsonl"))
parser.add_argument("--store", type=Path, default=Path("data/raw/helioviewer"))
parser.add_argument("--out", type=Path,
                    default=Path("data/annotations/filaments/magfilo_alignment.json"))
parser.add_argument("--rotation-at-scale", type=float, default=1.01)
parser.add_argument("--workers", type=int, default=24)


def work(task):
    obs_path, frames, jpg, rotation_scale, store_root = task
    obs = FilamentObservation.model_validate_json(Path(obs_path).read_text())
    polys = source_polygons(obs)
    store = FrameStore(store_root)
    gray = load_gray(jpg)
    gong = flatten(gong_to_canonical(gray, fit_limb(gray), SIZE))
    out = {"file": obs.file_name, "filaments": len(polys),
           "gong": scan(gong, polys, [scale_matrix(s) for s in SCALES]).tolist()}
    for w, frame in frames.items():
        aia = flatten(load_registered_frame(store, frame, SIZE).image)
        out[f"scale_{w}"] = scan(aia, polys, [scale_matrix(s) for s in SCALES]).tolist()
        out[f"rotation_{w}"] = scan(aia, polys, [rotation_matrix(a, rotation_scale)
                                                for a in ROTATIONS]).tolist()
    return out


if __name__ == "__main__":
    args = parser.parse_args()
    manifest = load_label_manifest(args.manifest)
    jpgs = {}
    for line in args.gong_manifest.read_text().splitlines():
        r = json.loads(line)
        if r["status"] == "stored":
            jpgs[r["file_name"]] = r["jpg"]
    tasks, skipped = [], 0
    for p in sorted(args.annotations.glob("*.json")):
        obs = FilamentObservation.model_validate_json(p.read_text())
        recs = {w: manifest.get((obs.dataset, obs.file_name, w)) for w in CHANNELS}
        if (not any(i.filaments for i in obs.instances) or obs.file_name not in jpgs
                or any(r is None or r.status != "stored" for r in recs.values())):
            skipped += 1
            continue
        tasks.append((str(p), {w: r.frame for w, r in recs.items()}, jpgs[obs.file_name],
                      args.rotation_at_scale, str(args.store)))
    print(f"{len(tasks)} observations to scan ({skipped} skipped: no filaments or frames)",
          flush=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(work, tasks, chunksize=2)

    keys = [k for k in rows[0] if k not in ("file", "filaments")]
    # observations whose polygons leave the disk at some transform (limb annotations) would
    # bias the sums; drop them
    incomplete = [r["file"] for r in rows if not all(np.isfinite(r[k]).all() for k in keys)]
    rows = [r for r in rows if r["file"] not in set(incomplete)]
    curves = {k: np.array([r[k] for r in rows]) for k in keys}
    channels = {f"AIA {w}": {"scale": summed_minimum(SCALES, curves[f"scale_{w}"]),
                             "rotation_deg": summed_minimum(ROTATIONS, curves[f"rotation_{w}"])}
                for w in CHANNELS}
    # combined: mean of the channel optima, bootstrapped with the same resampled observations
    rng = np.random.default_rng(0)
    n = len(rows)
    combined = float(np.mean([channels[f"AIA {w}"]["scale"]["optimum"] for w in CHANNELS]))
    boots = []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        boots.append(np.mean([parabolic_minimum(SCALES, curves[f"scale_{w}"][idx].sum(0))
                              for w in CHANNELS]))
    gong = summed_minimum(SCALES, curves["gong"])
    report = {
        "dataset": "MAGFiLO",
        "what": "global GONG -> AIA correction for MAGFiLO polygons (about disk centre)",
        "method": "darkness scan (data.label_alignment): polygons scaled about disk centre; "
                  "optimum where they enclose the darkest flattened AIA pixels; curves summed "
                  "over observations; bootstrap 95% interval over observations",
        "applied": {"scale": round(combined / gong["optimum"], 4), "rotation_deg": 0.0,
                    "note": "combined AIA scale divided by the GONG control (removes the "
                            "scan's own small bias, measured where the truth is 1.000); "
                            "rotation measured but not applied (global scale only)"},
        "combined_scale": {"optimum": combined,
                           "ci95": [float(q) for q in np.percentile(boots, [2.5, 97.5])]},
        "channels": channels,
        "gong_control": {"scale": gong,
                         "note": "polygons on their own GONG image; should be 1.000"},
        "rotation_scan_at_scale": args.rotation_at_scale,
        "observations": n, "filaments": int(sum(r["filaments"] for r in rows)),
        "dropped_off_disk": incomplete,
        "scale_grid": SCALES.tolist(), "rotation_grid": ROTATIONS.tolist(),
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": git_revision(), "git_dirty": git_dirty(),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    # per-observation curves, for plots and review (notebooks/magfilo_preprocessing_walkthrough)
    np.savez_compressed(args.out.with_suffix(".curves.npz"), scales=SCALES, rotations=ROTATIONS,
                        files=np.array([r["file"] for r in rows]),
                        filaments=np.array([r["filaments"] for r in rows]),
                        **{k: v for k, v in curves.items()})
    print(json.dumps({k: report[k] for k in ("applied", "combined_scale", "channels",
                                             "gong_control", "observations", "filaments")},
                     indent=2))
