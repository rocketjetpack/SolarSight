"""Archive project data to bulk storage (Ceph): large files copied, small files packed.

    # large files (monthly stacks, caches, checkpoints): copied unchanged, checked by SHA-256
    python scripts/archive_data.py copy data/processed/rotation/30fps-30s \\
        --to /mnt/ceph/users/<me>/solarsight/processed/rotation/30fps-30s

    # trees of small files: packed into zip shards (solarsight.data.shards), one shard per
    # directory group: --depth 4 turns aia/171/2024/05/<file> into shard aia_171_2024_05
    python scripts/archive_data.py pack data/raw/helioviewer \\
        --to /mnt/ceph/users/<me>/solarsight/raw/helioviewer --depth 4
    python scripts/archive_data.py pack data/raw/aia_synoptic \\
        --to /mnt/ceph/users/<me>/solarsight/raw/aia_synoptic --depth 2

    # re-check a store or a copy
    python scripts/archive_data.py verify /mnt/ceph/users/<me>/solarsight/raw/helioviewer

Resumable: copies already present with the same SHA-256 and complete shards are skipped.
Local files are never deleted unless --delete-local is given, and then only files whose copy
(or shard) has been verified. Each copy writes <dest>/ARCHIVE.json (source, files, hashes).
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from solarsight.data.shards import ShardStore, group_by_depth, pack_tree
from solarsight.io import atomic_write

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
sub = parser.add_subparsers(dest="command", required=True)
cp = sub.add_parser("copy", help="copy large files unchanged, verified by SHA-256")
cp.add_argument("src", type=Path)
cp.add_argument("--to", type=Path, required=True)
cp.add_argument("--workers", type=int, default=4)
cp.add_argument("--delete-local", action="store_true")
pk = sub.add_parser("pack", help="pack a tree of small files into zip shards")
pk.add_argument("src", type=Path)
pk.add_argument("--to", type=Path, required=True)
pk.add_argument("--depth", type=int, required=True, help="directories that name a shard")
pk.add_argument("--pattern", default="*")
pk.add_argument("--delete-local", action="store_true")
vf = sub.add_parser("verify", help="re-check a shard store, or a copy against ARCHIVE.json")
vf.add_argument("dest", type=Path)
args = parser.parse_args()

CHUNK = 64 * 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def copy_one(src: Path, dest: Path) -> dict:
    digest = sha256(src)
    if dest.exists() and dest.stat().st_size == src.stat().st_size and sha256(dest) == digest:
        return {"size": src.stat().st_size, "sha256": digest, "copied": False}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    shutil.copyfile(src, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    if sha256(tmp) != digest:
        tmp.unlink()
        raise OSError(f"{src}: copy differs from source")
    os.replace(tmp, dest)
    shutil.copystat(src, dest)
    return {"size": src.stat().st_size, "sha256": digest, "copied": True}


if args.command == "copy":
    files = sorted(p for p in args.src.rglob("*") if p.is_file() and not p.name.startswith("."))
    total = sum(p.stat().st_size for p in files)
    print(f"{len(files)} files, {total / 1e9:.1f} GB -> {args.to}", flush=True)
    started, done, record = time.time(), 0, {}
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {p: pool.submit(copy_one, p, args.to / p.relative_to(args.src)) for p in files}
        for p, future in futures.items():
            record[str(p.relative_to(args.src))] = future.result()
            done += p.stat().st_size
            print(f"  {done / 1e9:.1f}/{total / 1e9:.1f} GB  {p.relative_to(args.src)}", flush=True)
    atomic_write(args.to / "ARCHIVE.json", json.dumps({
        "source": str(args.src.resolve()), "archived": datetime.now(UTC).isoformat(),
        "files": record}, indent=2).encode())
    print(f"copied {sum(r['copied'] for r in record.values())} of {len(files)} files in "
          f"{time.time() - started:.0f} s, all verified", flush=True)
    if args.delete_local:
        for name in record:
            (args.src / name).unlink()
        print(f"deleted {len(record)} local files (verified copies in {args.to})")

elif args.command == "pack":
    store = ShardStore(args.to)
    started = time.time()
    written = pack_tree(args.src, store, group_by_depth(args.depth), args.pattern,
                        progress=lambda s, n: print(f"  {s}: {n} files", flush=True))
    manifest = store.manifest()
    print(f"{len(written)} shards written, {len(manifest)} files in the store "
          f"({manifest['size'].sum() / 1e9:.1f} GB) in {time.time() - started:.0f} s; every "
          "shard checked against its manifest when written", flush=True)
    if args.delete_local:
        sources = manifest["source"].dropna()
        problems = store.verify(manifest["shard"].unique())
        if problems:
            sys.exit(f"not deleting: {problems[:3]}")
        for rel in sources:
            (args.src / rel).unlink(missing_ok=True)
        print(f"deleted {len(sources)} local files (in verified shards)")

elif args.command == "verify":
    if (args.dest / "manifest").is_dir():
        problems = ShardStore(args.dest).verify(progress=lambda s: print(f"  {s} ok?", flush=True))
    else:
        record = json.loads((args.dest / "ARCHIVE.json").read_text())["files"]
        problems = [name for name, r in record.items()
                    if sha256(args.dest / name) != r["sha256"]]
    print("all good" if not problems else f"{len(problems)} problems: {problems[:5]}")
    sys.exit(1 if problems else 0)
