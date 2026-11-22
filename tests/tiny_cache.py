"""A tiny hand-built preprocessing cache (64 px, 3 samples) for dataset-level tests.

Shared through the ``cache`` fixture in ``conftest.py``.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from solarsight.preprocessing.labels import rasterize

WAVELENGTHS = [94, 131, 171, 193, 211, 304, 335]
SIZE = 64
SQUARE = [(-0.3, -0.5), (0.1, -0.5), (0.1, -0.1), (-0.3, -0.1)]  # off-centre, north-east
OVERLAP = [(0.0, -0.3), (0.3, -0.3), (0.3, 0.0), (0.0, 0.0)]


def build_tiny_cache(root: Path) -> Path:
    """Write the tiny cache into ``root`` and return it."""
    n = 3
    images = np.full((n, len(WAVELENGTHS), SIZE, SIZE), 60, dtype=np.uint8)
    inside = rasterize([SQUARE], SIZE) > 0
    images[:, :, inside] = 230  # labelled feature is bright in every channel
    np.save(root / "images.npy", images)

    rows = []
    for i in range(n):
        row = {
            "sample_index": i,
            "sample_id": f"s{i}",
            "time": datetime(2013, 1, 1 + i, tzinfo=UTC),
            "split": "train",
            "has_coronal_hole": i != 1,
            "has_active_region": i != 0,
            "flags_coronal_hole": "",
            "flags_active_region": "",
        }
        for w in WAVELENGTHS:
            row[f"available_{w}"] = not (i == 2 and w == 94)
            row[f"frame_{w}"] = f"f{i}_{w}.jp2"
            row[f"degradation_{w}"] = 0.8
            row[f"level_{w}"] = 1.5
            row[f"median_byte_{w}"] = 60.0
        rows.append(row)
    pd.DataFrame(rows).to_parquet(root / "samples.parquet", index=False)

    labels = {
        "s0": {"coronal_hole": [SQUARE]},
        "s1": {"active_region": [SQUARE]},
        "s2": {"coronal_hole": [SQUARE], "active_region": [OVERLAP]},
    }
    (root / "labels.json").write_text(json.dumps(labels))
    (root / "preprocess_config.json").write_text(
        json.dumps(
            {
                "cache_format_version": 2,
                "wavelengths": WAVELENGTHS,
                "cache_size": SIZE,
                "normalization": {
                    str(w): {"floor": -1.0, "ceil": 1.0, "mean": 0.0, "std": 0.5}
                    for w in WAVELENGTHS
                },
                "harmonization": {str(w): None for w in WAVELENGTHS},
            }
        )
    )
    return root
