"""Fetch the GONG H-alpha frames MAGFiLO annotations were drawn on (JPEG) and their headers.

For every unique image in data/sources/magfilo/magfilo_2024_v1.0.json: the GONG JPEG at the
annotation's own URL (the pixels the polygons refer to) and the matching GONG header file
(.hdr, which holds disk centre, radius and orientation keywords). Resumable; one JSON Lines
manifest record per image with sizes and sha256. GONG data: NSO/AURA/NSF.

Run from the repository root:

    python scripts/fetch_magfilo_images.py --limit 3     # trial
    python scripts/fetch_magfilo_images.py               # all 958
"""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

SRC = Path("data/sources/magfilo/magfilo_2024_v1.0.json")
OUT = Path("data/raw/gong/magfilo")
MANIFEST = Path("data/manifests/magfilo_gong.jsonl")
HEADERS = {"User-Agent": "SolarSight/0.1.0"}


def header_url(jpg_url: str) -> str:
    """GONG keeps headers beside JPEGs.

    .../HA/hag/<ym>/<ymd>/<stem>h.jpg  ->  .../HA/hah/<ym>/<ymd>/<stem>h.hdr
    """
    return jpg_url.replace("/HA/hag/", "/HA/hah/").rsplit(".", 1)[0] + ".hdr"


def fetch(session, url: str, target: Path) -> tuple[int, str]:
    r = session.get(url, timeout=(10, 120))
    r.raise_for_status()
    data = r.content
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.part")
    tmp.write_bytes(data)
    tmp.replace(target)
    return len(data), hashlib.sha256(data).hexdigest()


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--limit", type=int)
parser.add_argument("--pause", type=float, default=0.5, help="seconds between images")
args = parser.parse_args()

coco = json.loads(SRC.read_text())
unique = {}
for im in coco["images"]:
    unique.setdefault(im["file_name"], im)
names = sorted(unique)[: args.limit] if args.limit else sorted(unique)
done = set()
if MANIFEST.exists():
    for line in MANIFEST.read_text().splitlines():
        rec = json.loads(line)
        if rec["status"] == "stored":
            done.add(rec["file_name"])
MANIFEST.parent.mkdir(parents=True, exist_ok=True)
session = requests.Session()
session.headers.update(HEADERS)
stored = failed = 0
with open(MANIFEST, "a") as manifest:
    for k, name in enumerate(names):
        if name in done:
            continue
        im = unique[name]
        stem = Path(name).stem
        day = stem[:8]
        jpg = OUT / day[:4] / f"{stem}.jpg"
        hdr = OUT / day[:4] / f"{stem}.hdr"
        rec = {"file_name": name, "date_captured": im["date_captured"], "jpg_url": im["url"],
               "hdr_url": header_url(im["url"]), "recorded_at": datetime.now(UTC).isoformat()}
        try:
            rec["jpg_bytes"], rec["jpg_sha256"] = fetch(session, im["url"], jpg)
            rec["hdr_bytes"], rec["hdr_sha256"] = fetch(session, rec["hdr_url"], hdr)
            rec.update(status="stored", jpg=str(jpg), hdr=str(hdr))
            stored += 1
        except requests.RequestException as exc:
            rec.update(status="failed", error=str(exc)[:300])
            failed += 1
        manifest.write(json.dumps(rec) + "\n")
        manifest.flush()
        if (k + 1) % 50 == 0:
            print(f"[magfilo-gong] {k + 1}/{len(names)} stored {stored} failed {failed}",
                  flush=True)
        time.sleep(args.pause)
print(f"[magfilo-gong] finished: stored {stored}, failed {failed}, "
      f"already present {len(done)}", flush=True)
