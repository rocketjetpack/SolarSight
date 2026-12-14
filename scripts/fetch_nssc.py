"""Download the NSSC coronal-hole masks (the labels of the nssc_v2 cache) from Science Data Bank.

Reads only the zip's directory and the 3,824 masks in "Situation Awareness Dataset/CH/CH_npy/"
(about 21 MB of the 4.72 GB V3 archive; 1.0 GB once written as .npy files), checks each file's
CRC-32, and writes them under --out keeping the archive's paths, which is where
configs/nssc_cache.yaml looks:

    python scripts/fetch_nssc.py         # -> data/raw/nssc/Situation Awareness Dataset/CH/CH_npy/
    python scripts/build_nssc_cache.py   # then the cache (needs data/processed/daily_v2)

A rerun skips files already written. Dataset: Li et al. 2026, Sci. Data 13, 1645,
doi:10.57760/sciencedb.space.03541 (CC BY 4.0).
"""

import argparse
import sys

from solarsight.data.nssc_download import (
    CH_MASK_COUNT,
    CH_MASKS,
    DOI,
    VERSION,
    fetch_members,
    find_archive,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/raw/nssc",
                        help="folder to write into, keeping the archive's paths "
                             "(default: %(default)s)")
    parser.add_argument("--prefix", default=CH_MASKS,
                        help="archive folder to extract (default: the coronal-hole masks)")
    parser.add_argument("--list", action="store_true",
                        help="only show the archive's id, size and MD5")
    args = parser.parse_args()

    source = find_archive()
    print(f"doi:{DOI} {VERSION}: {source.name}, {source.size / 1e9:.2f} GB, md5 {source.md5}, "
          f"file id {source.file_id}")
    if args.list:
        return

    def progress(k: int, n: int) -> None:
        if k % 500 == 0 or k == n:
            print(f"  {k}/{n}", flush=True)

    report = fetch_members(args.out, args.prefix, source=source, progress=progress)
    print(report.summary())
    n = len(report.written) + len(report.skipped)
    if args.prefix == CH_MASKS and n != CH_MASK_COUNT:
        sys.exit(f"expected {CH_MASK_COUNT} coronal-hole masks in {VERSION}, found {n}: the "
                 f"dataset may have changed; check before building the cache")


if __name__ == "__main__":
    main()
