import multiprocessing as mp
import zipfile

import numpy as np
import pandas as pd
import pytest
from jp2_factory import make_fits, make_jp2

from solarsight.data.shards import ShardStore, group_by_depth, pack_tree
from solarsight.preprocessing.decode import decode_jp2, read_embedded_fits_keywords


def test_write_read_and_manifest(tmp_path):
    src = tmp_path / "b.bin"
    src.write_bytes(b"from a file" * 1000)
    store = ShardStore(tmp_path / "store")
    meta = pd.DataFrame({"member": ["a.bin", "b.bin"], "wavelength": [171, 193]})
    part = store.write_shard("s1", [("a.bin", b"in memory"), ("b.bin", src)], meta=meta)
    assert list(part["key"]) == ["s1/a.bin", "s1/b.bin"]
    assert list(part["wavelength"]) == [171, 193]
    assert store.read("s1/a.bin") == b"in memory"
    assert store.read("s1/b.bin", verify=True) == src.read_bytes()
    with zipfile.ZipFile(store.shard_path("s1")) as z:  # stored, not recompressed
        assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    assert len(store.manifest()) == 2
    assert store.verify() == []
    assert not list(store.root.glob(".*"))  # no temporary files left


def test_complete_shards_are_kept_and_corruption_is_found(tmp_path):
    store = ShardStore(tmp_path)
    store.write_shard("s", [("x", b"one")])
    again = store.write_shard("s", [("x", b"different")])  # resumable: not rewritten
    assert store.read("s/x") == b"one" and len(again) == 1
    data = bytearray(store.shard_path("s").read_bytes())
    i = data.find(b"one")
    data[i:i + 3] = b"ONE"
    store.shard_path("s").write_bytes(bytes(data))
    problems = ShardStore(tmp_path).verify()
    assert problems and ("differs" in problems[0] or "CRC" in problems[0])


def test_unfinished_shard_is_not_complete(tmp_path):
    store = ShardStore(tmp_path)
    store.write_shard("s", [("x", b"1")])
    store.part_path("s").unlink()  # as if interrupted before the manifest part
    assert not store.has_shard("s")
    store.write_shard("s", [("x", b"2")])
    assert store.read("s/x") == b"2"


def _read_in_child(args):
    root, key = args
    return ShardStore(root).read(key)


def test_reads_from_processes(tmp_path):
    store = ShardStore(tmp_path)
    store.write_shard("s", [(f"m{i}", bytes([i]) * 50_000) for i in range(8)])
    store.read("s/m0")  # opened in the parent before the fork
    with mp.get_context("fork").Pool(4) as pool:
        got = pool.map(_read_in_child, [(tmp_path, f"s/m{i}") for i in range(8)] * 4)
    assert got == [bytes([i]) * 50_000 for i in range(8)] * 4


def test_pack_tree_groups_by_depth(tmp_path):
    src = tmp_path / "raw"
    for wl, day in ((171, "05"), (171, "06"), (193, "05")):
        d = src / "aia" / str(wl) / "2024" / day
        d.mkdir(parents=True)
        (d / f"{wl}_{day}.jp2").write_bytes(f"{wl}{day}".encode())
        (d / f".{wl}_{day}.jp2.tmp").write_bytes(b"partial")  # skipped
    (src / "manifest.json").write_text("{}")  # above the grouping depth
    store = ShardStore(tmp_path / "store")
    written = pack_tree(src, store, group_by_depth(4))
    assert sorted(written) == ["_top", "aia_171_2024_05", "aia_171_2024_06", "aia_193_2024_05"]
    m = store.manifest()
    assert len(m) == 4 and set(m["source"]) == {"aia/171/2024/05/171_05.jp2",
                                                "aia/171/2024/06/171_06.jp2",
                                                "aia/193/2024/05/193_05.jp2", "manifest.json"}
    assert store.read("_top/manifest.json") == b"{}"
    assert store.read("aia_193_2024_05/193_05.jp2") == b"19305"
    assert pack_tree(src, store, group_by_depth(4)) == []  # all done already


def test_decode_jp2_from_shard_bytes(tmp_path):
    array = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    data = make_jp2(make_fits(wavelength=304), array=array)
    store = ShardStore(tmp_path)
    store.write_shard("s", [("f.jp2", data)])
    raw = store.read("s/f.jp2")
    assert np.array_equal(decode_jp2(raw), array)
    assert read_embedded_fits_keywords(raw)["WAVELNTH"] == "304"
    with pytest.raises(ValueError):
        read_embedded_fits_keywords(b"no header here")
