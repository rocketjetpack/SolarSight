"""GONG limb fitting and MAGFiLO conversion on synthetic data."""

import numpy as np
import pytest

from solarsight.data.gong import fit_limb
from solarsight.data.magfilo import (
    convert_file,
    group_by_file,
    instance_masks,
    pairwise_iou,
)
from solarsight.models.filaments import FilamentObservation

CX, CY, R = 1020.3, 1027.8, 903.0


def synthetic_disk(size=2048, seed=0):
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - CX, yy - CY)
    img = np.where(r <= R, 0.55, 0.05).astype(np.float32)
    img[(r > R - 3) & (r <= R)] = 0.95  # bright limb rim, as in GONG products
    img[20:120, 20:600] = 1.0  # a text block in the corner
    img += np.random.default_rng(seed).normal(0, 0.02, img.shape).astype(np.float32)
    return img


def test_fit_limb_recovers_centre_and_radius():
    fit = fit_limb(synthetic_disk())
    assert abs(fit.cx - CX) < 1.0 and abs(fit.cy - CY) < 1.0 and abs(fit.radius - R) < 2.0
    assert fit.rms < 1.5 and fit.n_points > 0.8 * fit.n_rays
    back = fit.to_pixels(fit.to_disk(np.array([[100.0, 200.0]])))
    np.testing.assert_allclose(back, [[100.0, 200.0]])


def coco():
    def ann(aid, img, cat, x0, y0, side=60):
        poly = [x0, y0, x0 + side, y0, x0 + side, y0 + 10, x0, y0 + 10]
        return {"id": aid, "image_id": img, "category_id": cat, "segmentation": [poly],
                "spine": [x0, y0 + 5, x0 + side, y0 + 5], "area": side * 10.0}

    images = [{"id": f"01010{k}-20140101120000Lh", "file_name": "20140101120000Lh.jpeg",
               "url": "https://example/20140101120000Lh.jpg", "width": 2048, "height": 2048,
               "date_captured": "2014-01-01 12:00:00"} for k in (1, 2, 3)]
    annotations = [ann("a1", images[0]["id"], 1, 1000, 1000),
                   ann("a2", images[1]["id"], 2, 1005, 1000),
                   ann("a3", images[0]["id"], 3, 300, 1500)]
    return {"images": images, "annotations": annotations}


def test_convert_file_normalises_flags_and_keeps_instances():
    entry = group_by_file(coco())["20140101120000Lh.jpeg"]
    fit = fit_limb(synthetic_disk())
    obs = convert_file(entry, fit, {"SOLAR-P": -3.1, "SOLAR-B0": -3.0, "SOLAR-R": 975.0},
                       dataset_version="1.0", doi="doi:x", license_name="CC BY-NC 4.0")
    assert isinstance(obs, FilamentObservation)
    assert obs.site == "Learmonth" and obs.timestamp.year == 2014
    assert [len(i.filaments) for i in obs.instances] == [2, 1, 0]
    assert "empty_instance" in obs.flags
    f = obs.instances[0].filaments[0]
    expected = (np.array([1000.0, 1000.0]) - 0.5 - [fit.cx, fit.cy]) / fit.radius
    np.testing.assert_allclose(f.polygon[0], expected, atol=1e-9)
    assert f.chirality == "left" and len(f.spine) == 2
    FilamentObservation.model_validate_json(obs.model_dump_json())  # round trip


def test_instance_masks_and_agreement():
    entry = group_by_file(coco())["20140101120000Lh.jpeg"]
    obs = convert_file(entry, fit_limb(synthetic_disk()), None, dataset_version="1.0",
                       doi="doi:x", license_name="x")
    masks = instance_masks(obs, 1024)
    assert len(masks) == 3 and masks[obs.instances[2].instance_id].sum() == 0
    ious = pairwise_iou(masks)
    assert len(ious) == 3  # pairs with one empty instance still count (IoU 0)
    assert 0 < max(ious) < 1


def test_beyond_limb_flag():
    data = coco()
    data["annotations"][0]["segmentation"] = [[5, 5, 60, 5, 60, 40, 5, 40]]  # far corner
    entry = group_by_file(data)["20140101120000Lh.jpeg"]
    obs = convert_file(entry, fit_limb(synthetic_disk()), None, dataset_version="1.0",
                       doi="doi:x", license_name="x")
    assert "polygon_beyond_limb" in obs.flags


def test_timestamp_must_be_utc():
    entry = group_by_file(coco())["20140101120000Lh.jpeg"]
    obs = convert_file(entry, fit_limb(synthetic_disk()), None, dataset_version="1.0",
                       doi="doi:x", license_name="x")
    data = obs.model_dump()
    data["timestamp"] = "2014-01-01T12:00:00+02:00"
    with pytest.raises(ValueError):
        FilamentObservation.model_validate(data)
