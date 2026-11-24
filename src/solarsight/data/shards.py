"""Many small files packed into a few large zip shards, with a manifest.

Shared filesystems built for bulk data (the cluster's Ceph performs best with files of dozens
of MiB or more) cope badly with hundreds of thousands of 1 MB files. A shard store keeps them
as zip files of ~1-3 GB, members stored uncompressed (JPEG2000 and Rice-compressed FITS are
already compressed, so zip compression would only cost time), and one manifest row per member
so any file can be read directly, without unpacking.

A store is a directory::

    <root>/<shard>.zip                   the files (ZIP_STORED, zip64)
    <root>/manifest/<shard>.parquet      key, shard, member, size, sha256 + caller's columns

A shard is written to a temporary name, checked (every member re-read against its SHA-256),
renamed, and only then is its manifest part written (also atomically): a shard with a manifest
part is complete. A shard without one is unfinished, so writing is resumable.

Reading is safe from threads and from processes (each process opens its own file handles,
so a store opened before a fork is not shared across it)::

    store = ShardStore("/mnt/ceph/users/<me>/solarsight/raw/helioviewer_4096")
    store.write_shard("aia_171_2024-05", [("a.jp2", path_or_bytes), ...], meta=frame)
    data = store.read("aia_171_2024-05/a.jp2")
    table = store.manifest()
"""

from __future__ import annotations

import hashlib
import os
import threading
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from solarsight.io import fsync_directory

MANIFEST = "manifest"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ShardStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._local = threading.local()
        self._manifest: pd.DataFrame | None = None

    # -- writing -----------------------------------------------------------------------------
    def shard_path(self, shard: str) -> Path:
        return self.root / f"{shard}.zip"

    def part_path(self, shard: str) -> Path:
        return self.root / MANIFEST / f"{shard}.parquet"

    def has_shard(self, shard: str) -> bool:
        return self.shard_path(shard).exists() and self.part_path(shard).exists()

    def write_shard(self, shard: str, items: Iterable[tuple[str, Path | bytes]],
                    meta: pd.DataFrame | None = None, overwrite: bool = False) -> pd.DataFrame:
        """Write one shard from (member name, file path or bytes) pairs; returns its manifest
        part. ``meta``: extra columns, one row per member, joined on a ``member`` column. An
        existing complete shard is kept (and its part returned) unless ``overwrite``."""
        if "/" in shard or shard.startswith("."):
            raise ValueError(f"bad shard name {shard!r}")
        if self.has_shard(shard) and not overwrite:
            return pd.read_parquet(self.part_path(shard))
        self.root.mkdir(parents=True, exist_ok=True)
        final = self.shard_path(shard)
        tmp = final.with_name(f".{final.name}.tmp")
        rows = []
        try:
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED,
                                 allowZip64=True) as z:
                for member, source in items:
                    data = source if isinstance(source, bytes) else Path(source).read_bytes()
                    z.writestr(zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0)), data)
                    rows.append({"key": f"{shard}/{member}", "shard": shard, "member": member,
                                 "size": len(data), "sha256": _sha256(data)})
            part = pd.DataFrame(rows, columns=["key", "shard", "member", "size", "sha256"])
            if part["member"].duplicated().any():
                raise ValueError(f"{shard}: duplicate member names")
            self._check(tmp, part)
            with open(tmp, "rb+") as f:
                os.fsync(f.fileno())
            os.replace(tmp, final)
        finally:
            tmp.unlink(missing_ok=True)
        if meta is not None and len(meta):
            part = part.merge(meta, on="member", how="left", validate="one_to_one")
        manifest_dir = self.root / MANIFEST
        manifest_dir.mkdir(exist_ok=True)
        tmp_part = manifest_dir / f".{shard}.parquet.tmp"
        part.to_parquet(tmp_part, index=False)
        os.replace(tmp_part, self.part_path(shard))
        fsync_directory(manifest_dir)
        self._manifest = None
        return part

    @staticmethod
    def _check(path: Path, part: pd.DataFrame) -> None:
        """Re-read every member and compare size and SHA-256 with what was written."""
        expected = part.set_index("member")
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if sorted(names) != sorted(expected.index):
                raise OSError(f"{path.name}: members differ from what was written")
            for name in names:
                data = z.read(name)
                if len(data) != expected.at[name, "size"] or \
                        _sha256(data) != expected.at[name, "sha256"]:
                    raise OSError(f"{path.name}/{name}: content differs from what was written")

    # -- reading -----------------------------------------------------------------------------
    def manifest(self) -> pd.DataFrame:
        """Every complete shard's rows, concatenated (cached until the next write)."""
        if self._manifest is None:
            parts = sorted((self.root / MANIFEST).glob("*.parquet"))
            self._manifest = (pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
                              if parts else pd.DataFrame(columns=["key", "shard", "member",
                                                                  "size", "sha256"]))
        return self._manifest

    def _zip(self, shard: str) -> zipfile.ZipFile:
        # one set of handles per thread and per process: a handle opened before a fork would
        # share its file offset with the child
        cache = getattr(self._local, "zips", None)
        if cache is None or getattr(self._local, "pid", None) != os.getpid():
            cache = self._local.zips = {}
            self._local.pid = os.getpid()
        if shard not in cache:
            cache[shard] = zipfile.ZipFile(self.shard_path(shard))
        return cache[shard]

    def read(self, key: str, verify: bool = False) -> bytes:
        """The bytes of one member, by key ("<shard>/<member>"). ``verify`` checks its
        SHA-256 against the manifest."""
        shard, member = key.split("/", 1)
        data = self._zip(shard).read(member)
        if verify:
            row = self.manifest().set_index("key").loc[key]
            if _sha256(data) != row["sha256"]:
                raise OSError(f"{key}: SHA-256 differs from the manifest")
        return data

    def verify(self, shards: Iterable[str] | None = None,
               progress: Callable[[str], None] | None = None) -> list[str]:
        """Re-read the given (default: all) complete shards against their manifests; returns
        the problems found (empty if all good)."""
        problems = []
        names = list(shards) if shards is not None else sorted(
            p.stem for p in (self.root / MANIFEST).glob("*.parquet"))
        for shard in names:
            try:
                self._check(self.shard_path(shard), pd.read_parquet(self.part_path(shard)))
            except Exception as error:
                problems.append(f"{shard}: {error}")
            if progress is not None:
                progress(shard)
        return problems


def group_by_depth(depth: int) -> Callable[[Path], tuple[str, str]]:
    """A grouping for pack_tree: the first ``depth`` directories of a file's relative path name
    its shard (joined with "_"); the rest of the path is the member name. Files nearer the top
    than ``depth`` (manifests, READMEs) go to the shard "_top" under their relative path."""

    def group(rel: Path) -> tuple[str, str]:
        parts = rel.parts
        if len(parts) <= depth:
            return "_top", "/".join(parts)
        return "_".join(parts[:depth]), "/".join(parts[depth:])

    return group


def pack_tree(src: str | Path, store: ShardStore, group: Callable[[Path], tuple[str, str]],
              pattern: str = "*", progress: Callable[[str, int], None] | None = None
              ) -> list[str]:
    """Pack every file under ``src`` matching ``pattern`` (recursively; hidden and temporary
    files skipped) into shards chosen by ``group(relative path) -> (shard, member)``. Complete
    shards already in the store are skipped. Returns the shards written."""
    src = Path(src)
    groups: dict[str, list[tuple[str, Path]]] = {}
    for path in sorted(src.rglob(pattern)):
        if not path.is_file() or any(p.startswith(".") for p in path.relative_to(src).parts):
            continue
        if path.suffix in (".tmp", ".part", ".partial"):
            continue
        shard, member = group(path.relative_to(src))
        groups.setdefault(shard, []).append((member, path))
    written = []
    for shard, members in groups.items():
        if store.has_shard(shard):
            continue
        meta = pd.DataFrame({"member": [m for m, _ in members],
                             "source": [str(p.relative_to(src)) for _, p in members]})
        store.write_shard(shard, members, meta=meta)
        written.append(shard)
        if progress is not None:
            progress(shard, len(members))
    return written
