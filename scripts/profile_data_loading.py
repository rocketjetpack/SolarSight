"""Where does training time go: data loading or the GPU? Measured for one run's data config.

- ``stages``: page-cache residency of the training and validation samples (mincore); the
  single-thread cost of each step of ``ScssNetDataset.__getitem__`` (read, normalisation LUT,
  1024 -> 512 resize, augmentation warp, the rest) and of pickling a sample for the trip from
  a loader worker to the training process; the read speed of samples not in the page cache.
- ``gpu``: training-step throughput of the U-Net at the run's image size (bf16, channels-last,
  compiled) on synthetic batches: the GPU's ceiling in samples per second.
- ``loader``: DataLoader throughput (samples per second, no GPU) for given worker counts.

Run on an idle machine, from the repository root:

    python scripts/profile_data_loading.py stages
    python scripts/profile_data_loading.py gpu
    python scripts/profile_data_loading.py loader --workers 6 12 24 30
"""

import argparse
import ctypes
import os
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from solarsight.analysis.diagnostics import load_run
from solarsight.data.dataset import build_dataset, limit_opencv_threads
from solarsight.models.unet import build_model

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("what", choices=["stages", "gpu", "loader"])
parser.add_argument("--run", default="scss_nssc_heads_s42", help="whose data config to use")
parser.add_argument("--workers", type=int, nargs="+", default=[6, 12, 24])
args = parser.parse_args()
run = load_run(Path("runs") / args.run)
config = run.data_config
size = config.image_size
PAGE = os.sysconf("SC_PAGE_SIZE")
libc = ctypes.CDLL("libc.so.6", use_errno=True)


def resident(path: Path, offsets: list[int], nbytes: int) -> np.ndarray:
    """Fraction of each byte range [offset, offset + nbytes) of ``path`` in the page cache."""
    whole = np.memmap(path, dtype=np.uint8, mode="r")  # page-aligned mapping of the file
    out = []
    for offset in offsets:
        start = (offset // PAGE) * PAGE
        length = offset + nbytes - start
        vec = (ctypes.c_ubyte * ((length + PAGE - 1) // PAGE))()
        address = ctypes.c_void_p(whole.ctypes.data + start)
        if libc.mincore(address, ctypes.c_size_t(length), vec) != 0:
            raise OSError(ctypes.get_errno())
        out.append(np.frombuffer(vec, np.uint8).astype(bool).mean())
    return np.array(out)


def timed(store: list, fn, *a, **k):
    start = time.perf_counter()
    value = fn(*a, **k)
    store.append(time.perf_counter() - start)
    return value


def stages():
    torch.set_num_threads(1)
    limit_opencv_threads()
    ds = build_dataset(config, "train", train=True)
    parts = getattr(ds, "parts", [ds])
    for part in parts:
        images = part.reader.images
        per = images[0].nbytes
        for split in ("train", "validation"):
            idx = part.reader.samples.index[part.reader.samples["split"] == split].to_numpy()
            frac = resident(part.reader.cache_dir / "images.npy",
                            [images.offset + int(i) * per for i in idx], per)
            print(f"{part.name:12s} {split:10s} {len(idx):5d} samples "
                  f"({len(idx) * per / 1e9:4.1f} GB): {frac.mean():.0%} in the page cache")

    rng = np.random.default_rng(0)
    starts = np.cumsum([0] + [len(p) for p in parts])
    cost = {k: [] for k in ("read", "lut", "resize", "warp", "getitem", "pickle")}
    affine = np.array([[0.98, -0.17, 50.0], [0.17, 0.98, -40.0]])
    for i in rng.choice(len(ds), 64, replace=False):
        j = int(np.searchsorted(starts, i, side="right") - 1)
        part = parts[j]
        sample = int(part.indices[int(i - starts[j])])
        raw = timed(cost["read"], lambda: np.asarray(part.reader.images[sample]).copy())
        lut = part.reader.luts[sample]
        calibrated = timed(cost["lut"], lambda: np.stack(
            [cv2.LUT(raw[c], lut[c]) for c in range(raw.shape[0])]))
        small = timed(cost["resize"], lambda: np.ascontiguousarray(cv2.resize(
            calibrated.transpose(1, 2, 0), (size, size),
            interpolation=cv2.INTER_AREA).transpose(2, 0, 1)))
        timed(cost["warp"], lambda: np.stack(
            [cv2.warpAffine(c, affine, (size, size), flags=cv2.INTER_LINEAR) for c in small]))
        item = timed(cost["getitem"], lambda: ds[int(i)])
        timed(cost["pickle"], lambda: pickle.dumps(item, protocol=5))
    ms = {k: 1000 * float(np.median(v)) for k, v in cost.items()}
    ms["rest of getitem"] = ms["getitem"] - sum(ms[k] for k in ("read", "lut", "resize", "warp"))
    print("median ms per sample, one thread:", {k: round(v, 1) for k, v in ms.items()})
    print("bytes per sample:", {k: f"{v.nbytes / 1e6:.1f} MB" for k, v in item.items()
                                if hasattr(v, "nbytes")})

    # Cold reads: excluded samples of the largest cache that aren't in the page cache.
    reader = max(parts, key=len).reader
    per = reader.images[0].nbytes
    excluded = reader.samples.index[reader.samples["split"] == "excluded"].to_numpy()[:400]
    frac = resident(reader.cache_dir / "images.npy",
                    [reader.images.offset + int(i) * per for i in excluded], per)
    cold = excluded[frac == 0][:40]
    if len(cold):
        start = time.perf_counter()
        for i in cold:
            np.asarray(reader.images[int(i)]).copy()
        dt = time.perf_counter() - start
        print(f"cold reads ({reader.cache_dir.name}): {len(cold) * per / dt / 1e9:.2f} GB/s, "
              f"{1000 * dt / len(cold):.1f} ms per sample")


def gpu():
    model = build_model(in_channels=run.model_config["in_channels"],
                        classes=run.model_config["classes"],
                        encoder_name=run.model_config["encoder_name"], encoder_weights=None)
    model = torch.compile(model.cuda().to(memory_format=torch.channels_last))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    channels, classes = run.model_config["in_channels"], run.model_config["classes"]
    for batch in (16, 32):
        x = torch.randn(batch, channels, size, size, device="cuda").to(
            memory_format=torch.channels_last)
        y = (torch.rand(batch, classes, size, size, device="cuda") > 0.5).float()
        for step in range(70):
            if step == 20:
                torch.cuda.synchronize()
                start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - start) / 50
        print(f"GPU training step, batch {batch}: {1000 * dt:.0f} ms, {batch / dt:.0f} "
              f"samples/s, peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


def loader():
    limit_opencv_threads()
    ds = build_dataset(config, "train", train=True)
    for workers in args.workers:
        batches = iter(DataLoader(ds, batch_size=16, shuffle=True, num_workers=workers,
                                  prefetch_factor=2, drop_last=True))
        for _ in range(max(4, workers)):  # warm-up: every worker started and busy
            next(batches)
        n, start = 0, time.perf_counter()
        for _ in range(40):
            n += len(next(batches)["sample_id"])
        print(f"loader, {workers:2d} workers: {n / (time.perf_counter() - start):.0f} "
              f"samples/s", flush=True)
        del batches


{"stages": stages, "gpu": gpu, "loader": loader}[args.what]()
