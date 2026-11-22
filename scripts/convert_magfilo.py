"""Convert MAGFiLO to SolarSight FilamentObservation records, one JSON per GONG frame.

Run from the repository root after scripts/fetch_magfilo.py and fetch_magfilo_images.py:

    python scripts/convert_magfilo.py                  # applies the AIA alignment if measured
    python scripts/convert_magfilo.py --no-alignment   # GONG-frame coordinates only

Writes data/annotations/filaments/magfilo/<stem>.json and a report with flag counts and the
inter-annotator agreement (pairwise IoU of each annotator's filament mask on the canonical
1024 px grid, for frames annotated more than once).

If data/annotations/filaments/magfilo_alignment.json exists (scripts/
measure_magfilo_alignment.py), its global GONG -> AIA correction is applied to every polygon
and spine and recorded on each observation (``aia_alignment``).
"""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np

from solarsight.data.magfilo import (
    convert_with_image,
    group_by_file,
    instance_masks,
    load_coco,
    pairwise_iou,
)
from solarsight.models.filaments import AiaAlignment

SRC = Path("data/sources/magfilo")
OUT = Path("data/annotations/filaments/magfilo")
REPORT = Path("data/annotations/filaments/magfilo_report.json")
ALIGNMENT = Path("data/annotations/filaments/magfilo_alignment.json")


def work(args):
    name, entry, rec, meta = args
    try:
        obs = convert_with_image(entry, rec["jpg"], rec.get("hdr"), **meta)
    except Exception as exc:  # recorded, not fatal
        return name, None, f"{type(exc).__name__}: {exc}", []
    (OUT / f"{Path(name).stem}.json").write_text(obs.model_dump_json(indent=1))
    ious = pairwise_iou(instance_masks(obs, 1024)) if len(obs.instances) > 1 else []
    return name, obs.flags, None, ious


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-alignment", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prov = json.loads((SRC / "provenance.json").read_text())
    meta = {"dataset_version": prov["version"], "doi": prov["doi"],
            "license_name": prov["license"]["name"]}
    if ALIGNMENT.exists() and not args.no_alignment:
        measured = json.loads(ALIGNMENT.read_text())
        meta["alignment"] = AiaAlignment(
            scale=measured["applied"]["scale"], rotation_deg=measured["applied"]["rotation_deg"],
            method=measured["method"], measured_on=sorted(measured["channels"]),
            report=str(ALIGNMENT))
        print(f"applying AIA alignment: scale {meta['alignment'].scale}, "
              f"rotation {meta['alignment'].rotation_deg} deg", flush=True)
    files = group_by_file(load_coco(SRC / "magfilo_2024_v1.0.json"))
    recs = {}
    for line in Path("data/manifests/magfilo_gong.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["status"] == "stored":
            recs[r["file_name"]] = r
    tasks = [(n, e, recs[n], meta) for n, e in sorted(files.items()) if n in recs]
    missing = sorted(set(files) - set(recs))
    with mp.get_context("fork").Pool(16) as pool:
        results = pool.map(work, tasks, chunksize=4)
    flags = Counter(f for _, fl, err, _ in results if fl for f in fl)
    errors = {n: err for n, _, err, _ in results if err}
    ious = [v for *_, iv in results for v in iv]
    report = {
        "aia_alignment": meta["alignment"].model_dump() if "alignment" in meta else None,
        "frames_in_source": len(files), "frames_converted": len(results) - len(errors),
        "frames_missing_image": missing, "errors": errors, "flag_counts": dict(flags),
        "annotations": sum(len(e["annotations"][i["id"]]) for e in files.values()
                           for i in e["instances"]),
        "agreement": {
            "pairs": len(ious),
            "iou_median": float(np.median(ious)) if ious else None,
            "iou_quartiles": [float(q) for q in np.percentile(ious, [25, 75])] if ious else None,
            "note": "pairwise IoU of annotator union masks on the 1024 px canonical grid; "
                    "pairs where both annotators drew nothing are skipped",
        },
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "frames_missing_image"}, indent=2))
    print("missing images:", len(missing))
