import io
import zipfile

import numpy as np
import pytest

from solarsight.data.nssc_download import RemoteFile, fetch_members

PREFIX = "Situation Awareness Dataset/CH/CH_npy/"


def _archive() -> tuple[bytes, dict[str, bytes]]:
    rng = np.random.default_rng(0)
    wanted = {}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Situation Awareness Dataset/AR/AR_npy/AIA20100513_1500_0171.npy", b"ar" * 500)
        for k in range(3):
            mask = io.BytesIO()
            np.save(mask, (rng.random((64, 64)) > 0.5).astype(np.uint8))
            name = f"{PREFIX}AIA2010051{k}_1500_0193.npy"
            wanted[name] = mask.getvalue()
            z.writestr(name, wanted[name])
        z.writestr("Standardized Solar Observation Image Dataset/x.jpg", b"\xff" * 4000)
    return buffer.getvalue(), wanted


def _served(blob: bytes):
    calls = []

    def read(start: int, stop: int) -> bytes:
        calls.append((start, stop))
        return blob[start:stop]

    return read, calls


def test_extracts_only_the_folder_keeping_paths_then_skips_on_rerun(tmp_path):
    blob, wanted = _archive()
    source = RemoteFile("id", "a.zip", len(blob), "")
    read, calls = _served(blob)
    report = fetch_members(tmp_path, PREFIX, source=source, read_range=read)
    assert sorted(report.written) == sorted(wanted) and not report.skipped
    for name, data in wanted.items():
        assert (tmp_path / name).read_bytes() == data
        np.load(tmp_path / name)  # a valid .npy
    assert not list(tmp_path.rglob("*.part"))
    assert not (tmp_path / "Situation Awareness Dataset/AR").exists()
    assert calls and all(0 <= a < b <= len(blob) for a, b in calls)

    again = fetch_members(tmp_path, PREFIX, source=source, read_range=_served(blob)[0])
    assert sorted(again.skipped) == sorted(wanted) and not again.written


def test_a_corrupted_member_is_refused(tmp_path):
    blob, wanted = _archive()
    name = sorted(wanted)[1]
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        info = z.getinfo(name)
    # flip a byte inside the member's compressed data (after its local header)
    at = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra) + 5
    bad = bytearray(blob)
    bad[at] ^= 0xFF
    with pytest.raises(zipfile.BadZipFile):
        fetch_members(tmp_path, PREFIX, source=RemoteFile("id", "a.zip", len(bad), ""),
                      read_range=_served(bytes(bad))[0])
    assert not (tmp_path / name).exists()


def test_a_missing_folder_is_an_error(tmp_path):
    blob, _ = _archive()
    with pytest.raises(FileNotFoundError):
        fetch_members(tmp_path, "No Such Folder/", source=RemoteFile("id", "a.zip", len(blob), ""),
                      read_range=_served(blob)[0])
