"""Fetch the MAGFiLO filament annotations from Harvard Dataverse (doi:10.7910/DVN/J6JNVK).

MAGFiLO: Ahmadzadeh et al. 2024, "A dataset of manually annotated filaments from H-alpha
observations", Scientific Data 11, 1031, doi:10.1038/s41597-024-03876-y. Licence CC BY-NC 4.0
(non-commercial). GONG images are not included; this script fetches only the annotation and
metadata files. Each file is checked against the checksum Dataverse publishes.

Run from the repository root:

    python scripts/fetch_magfilo.py

Writes data/sources/magfilo/<files> and data/sources/magfilo/provenance.json.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import requests

DOI = "doi:10.7910/DVN/J6JNVK"
API = "https://dataverse.harvard.edu/api"
OUT = Path("data/sources/magfilo")
HEADERS = {"User-Agent": "SolarSight/0.1.0"}


def checksum(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm.lower().replace("-", ""))
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


OUT.mkdir(parents=True, exist_ok=True)
meta = requests.get(f"{API}/datasets/:persistentId/", params={"persistentId": DOI},
                    headers=HEADERS, timeout=60)
meta.raise_for_status()
version = meta.json()["data"]["latestVersion"]
records = []
for entry in version["files"]:
    df = entry["dataFile"]
    name, file_id = df["filename"], df["id"]
    algo = df.get("checksum", {}).get("type", "MD5")
    expected = df.get("checksum", {}).get("value") or df.get("md5")
    target = OUT / name
    if target.exists() and expected and checksum(target, algo) == expected:
        print("present, checksum ok:", name)
    else:
        print("downloading", name, df.get("filesize"), "bytes")
        with requests.get(f"{API}/access/datafile/{file_id}", headers=HEADERS, stream=True,
                          timeout=(10, 300)) as r:
            r.raise_for_status()
            tmp = target.with_name(f".{name}.part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(target)
    actual = checksum(target, algo)
    if expected and actual != expected:
        raise SystemExit(f"{name}: {algo} {actual} != published {expected}")
    records.append({"filename": name, "dataverse_file_id": file_id, "bytes": target.stat().st_size,
                    "checksum_type": algo, "checksum": actual, "verified": bool(expected)})

provenance = {
    "dataset": "MAGFiLO", "doi": DOI,
    "paper": "Ahmadzadeh et al. 2024, Scientific Data 11, 1031, doi:10.1038/s41597-024-03876-y",
    "version": f"{version.get('versionNumber')}.{version.get('versionMinorNumber')}",
    "license": version.get("license"), "retrieved_at": datetime.now(UTC).isoformat(),
    "files": records,
}
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str))
print(json.dumps(provenance, indent=2, default=str))
