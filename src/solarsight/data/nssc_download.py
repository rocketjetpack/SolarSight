"""Download the NSSC coronal-hole masks from Science Data Bank, without the 4.7 GB archive.

The NSSC solar situation-awareness dataset (Li et al. 2026, Sci. Data 13, 1645; data
doi:10.57760/sciencedb.space.03541, CC BY 4.0) is published as one zip, V3: 93,402 files,
4.72 GB. SolarSight uses one folder of it, the 3,824 coronal-hole masks in
``Situation Awareness Dataset/CH/CH_npy/`` (4.1 MB compressed, 1.0 GB as .npy).

Science Data Bank serves the zip anonymously and honours HTTP range requests, so this reads
the zip's central directory from its end (about 17 MB) and then only the members wanted,
in archive order (about 4 MB more). ``zipfile`` checks each member's CRC-32 as it is read;
each file is written to a temporary name and renamed into place, so a file at its final path
is complete and a rerun skips it.

The file is found through the site's public file-tree API (dataset id + version) rather than
a fixed file id, so a re-upload of the same version still resolves. Both endpoints are the
ones the dataset's web page uses; they are not a documented API and may change.

    from solarsight.data.nssc_download import fetch_members
    report = fetch_members("data/raw/nssc")
"""

from __future__ import annotations

import io
import json
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

DOI = "10.57760/sciencedb.space.03541"
DATASET_ID = "df62b0bfc7f847c1bb223a30032c5c88"  # what the DOI resolves to on www.scidb.cn
VERSION = "V3"
ARCHIVE = "Solar Situation Awareness and Flare Forecasting Dataset.zip"
CH_MASKS = "Situation Awareness Dataset/CH/CH_npy/"
CH_MASK_COUNT = 3824  # in V3, 13 May 2010 - 31 May 2024

FILE_TREE_URL = "https://www.scidb.cn/api/gin-sdb-filetree/public/file/childrenFileListByPath"
DOWNLOAD_URL = "https://china.scidb.cn/download?fileId={file_id}"
USER_AGENT = "solarsight (https://github.com/rocketjetpack/SolarSight)"
READ_AHEAD = 1 << 20  # bytes per range request; members sit next to each other in the zip

RangeReader = Callable[[int, int], bytes]  # (start, stop) -> data[start:stop]


@dataclass(frozen=True)
class RemoteFile:
    file_id: str
    name: str
    size: int
    md5: str


@dataclass
class FetchReport:
    source: RemoteFile
    prefix: str
    written: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    requests: int = 0
    bytes_read: int = 0

    def summary(self) -> str:
        total = len(self.written) + len(self.skipped)
        return (f"{total} files under {self.prefix!r} ({len(self.written)} written, "
                f"{len(self.skipped)} already present); {self.requests} range requests, "
                f"{self.bytes_read / 1e6:.1f} MB read of the {self.source.size / 1e9:.2f} GB "
                f"archive")


def _open(request: urllib.request.Request, timeout: float, retries: int) -> bytes:
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except OSError:  # URLError, timeouts and resets are all OSError
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def find_archive(dataset_id: str = DATASET_ID, version: str = VERSION,
                 name: str = ARCHIVE, timeout: float = 30) -> RemoteFile:
    """The archive's file id, size and MD5 from the public file-tree listing of the version's
    folder."""
    body = json.dumps({"dataSetId": dataset_id, "version": version, "path": f"/{version}",
                       "lastIndex": 0, "pageSize": 100}).encode()
    request = urllib.request.Request(
        FILE_TREE_URL, data=body, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
    reply = json.loads(_open(request, timeout, retries=3))
    for item in reply.get("data") or []:
        if item.get("fileName") == name and not item.get("dir"):
            return RemoteFile(item["id"], name, int(item["size"]), item.get("md5", ""))
    names = [item.get("fileName") for item in reply.get("data") or []]
    raise FileNotFoundError(f"{name!r} not in {dataset_id} {version} (found {names}); "
                            f"reply: {reply.get('messageEn') or reply.get('message')}")


def http_range_reader(file_id: str, timeout: float = 120, retries: int = 4) -> RangeReader:
    url = DOWNLOAD_URL.format(file_id=file_id)

    def read(start: int, stop: int) -> bytes:
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{stop - 1}"})
        data = _open(request, timeout, retries)
        if len(data) != stop - start:  # a server ignoring Range would send the whole file
            raise OSError(f"asked for bytes {start}-{stop - 1}, got {len(data)} bytes")
        return data

    return read


class _RemoteZip(io.RawIOBase):
    """A seekable, read-only view of a remote file through range requests."""

    def __init__(self, read_range: RangeReader, size: int):
        self._read, self._size, self._pos = read_range, size, 0
        self.requests = self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self._size - self._pos)
        if n <= 0:
            return 0
        data = self._read(self._pos, self._pos + n)
        buffer[:n] = data
        self._pos += n
        self.requests += 1
        self.bytes_read += n
        return n


def fetch_members(out_dir: str | Path, prefix: str = CH_MASKS, *,
                  source: RemoteFile | None = None, read_range: RangeReader | None = None,
                  progress: Callable[[int, int], None] | None = None) -> FetchReport:
    """Extract the archive's members under ``prefix`` into ``out_dir``, keeping their paths
    (``out_dir / "Situation Awareness Dataset/CH/CH_npy/..."``). A file already there with the
    member's size is skipped. ``source`` and ``read_range`` default to the live archive."""
    source = source or find_archive()
    raw = _RemoteZip(read_range or http_range_reader(source.file_id), source.size)
    out_dir = Path(out_dir)
    report = FetchReport(source, prefix)
    with zipfile.ZipFile(io.BufferedReader(raw, buffer_size=READ_AHEAD)) as archive:
        members = sorted((m for m in archive.infolist()
                          if m.filename.startswith(prefix) and not m.is_dir()),
                         key=lambda m: m.header_offset)  # archive order: few, large reads
        if not members:
            raise FileNotFoundError(f"no members under {prefix!r} in {source.name}")
        for k, member in enumerate(members, 1):
            target = out_dir / member.filename
            if ".." in Path(member.filename).parts:
                raise ValueError(f"unsafe member path {member.filename!r}")
            if target.is_file() and target.stat().st_size == member.file_size:
                report.skipped.append(member.filename)
            else:
                try:
                    data = archive.read(member)  # checks the CRC-32
                except (zipfile.BadZipFile, zlib.error) as error:
                    raise zipfile.BadZipFile(
                        f"corrupt member {member.filename!r}: {error}") from error
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                part.write_bytes(data)
                part.replace(target)
                report.written.append(member.filename)
            if progress:
                progress(k, len(members))
    report.requests, report.bytes_read = raw.requests, raw.bytes_read
    return report
