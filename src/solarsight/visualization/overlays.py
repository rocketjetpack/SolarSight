"""Label outlines drawn on canonical-grid images."""

import cv2
import numpy as np

from solarsight.preprocessing.geometry import canonical_center, canonical_radius

# Outline colours (RGB): coronal holes cyan, active regions magenta.
LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "coronal_hole": (0, 230, 255),
    "active_region": (255, 60, 230),
}


def draw_label_outlines(
    image: np.ndarray, polygons_by_feature: dict[str, list], thickness: int = 1
) -> np.ndarray:
    """RGB copy of a square canonical-grid image with polygon outlines drawn on it.

    ``image`` is uint8, greyscale (H, W) or RGB (H, W, 3); polygons are in
    disk-normalised coordinates (as stored in a cache's labels.json).
    """
    size = image.shape[0]
    c0, radius = canonical_center(size), canonical_radius(size)
    rgb = image.copy() if image.ndim == 3 else np.repeat(image[:, :, None], 3, axis=2)
    rgb = np.ascontiguousarray(rgb)
    for feature, polygons in polygons_by_feature.items():
        points = [
            np.round((c0 + np.asarray(p) * radius) * 16).astype(np.int32)
            for p in polygons
            if len(p) >= 3
        ]
        if points:
            color = LABEL_COLORS.get(feature, (255, 255, 0))
            cv2.polylines(rgb, points, isClosed=True, color=color, thickness=thickness,
                          lineType=cv2.LINE_AA, shift=4)
    return rgb
