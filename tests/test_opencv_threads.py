"""OpenCV threading in DataLoader workers: single-threaded, and no hang after the parent used
OpenCV's thread pool (cv2.setNumThreads in a late-forked worker never returns)."""

import subprocess
import sys

SCRIPT = """
import cv2, numpy as np
from torch.utils.data import DataLoader, Dataset
from solarsight.data.dataset import limit_opencv_threads

big = np.random.default_rng(0).random((2048, 2048), dtype=np.float32)
for _ in range(20):  # the parent uses OpenCV's thread pool, as a training run does
    cv2.resize(big, (1024, 1024), interpolation=cv2.INTER_AREA)
limit_opencv_threads()

class Probe(Dataset):
    def __len__(self):
        return 4
    def __getitem__(self, i):
        cv2.resize(big, (512, 512), interpolation=cv2.INTER_AREA)
        return cv2.getNumThreads()

print(sorted(int(n) for n in DataLoader(Probe(), num_workers=2)))
"""


def test_workers_forked_after_pool_use_are_single_threaded_and_do_not_hang():
    result = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[1, 1, 1, 1]"
