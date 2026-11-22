import numpy as np
import pytest

from solarsight.preprocessing.geometry import canonical_center, canonical_radius
from solarsight.preprocessing.report import limb_fit


@pytest.mark.parametrize("offset", [(0.0, 0.0), (2.5, -1.5)])
def test_limb_fit_recovers_centre_and_radius(offset):
    size = 256
    c0, radius = canonical_center(size), canonical_radius(size)
    cx, cy = c0 + offset[0], c0 + offset[1]
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - cx, yy - cy)
    # Bright disk with limb brightening, falling off smoothly above the limb.
    image = np.where(r <= radius, 120 + 40 * (r / radius) ** 8, 160 * np.exp(-(r - radius) / 3))
    fit = limb_fit(image.astype(np.uint8))
    assert fit is not None
    assert fit[0] == pytest.approx(cx, abs=0.5) and fit[1] == pytest.approx(cy, abs=0.5)
    assert fit[2] == pytest.approx(radius, abs=1.5)
