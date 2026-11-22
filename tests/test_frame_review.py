"""Frame review: decisions file, queue, apply_review and the Streamlit app."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from cache_workspace import TABLE

from solarsight.preprocessing.cache import apply_review, build_cache, exclusion_reasons
from solarsight.preprocessing.review import (
    clear_decision,
    load_reviews,
    record_decision,
    rejected_frames,
    review_queue,
)

APP = Path(__file__).resolve().parents[1] / "app/frame_review.py"


def test_decisions_round_trip(tmp_path):
    path = tmp_path / "review.json"
    assert load_reviews(path).frames == {}
    record_decision(path, "a.jp2", "reject", note="blurred", flags="quality_bit_17")
    record_decision(path, "b.jp2", "accept")
    reviews = load_reviews(path)
    assert rejected_frames(reviews) == {"a.jp2"}
    assert reviews.frames["a.jp2"].note == "blurred"
    clear_decision(path, "a.jp2")
    assert set(load_reviews(path).frames) == {"b.jp2"}


def test_exclusion_reasons_combine_rules_and_reviews(workspace):
    _, config = workspace
    config = config.model_copy(
        update={"qc": config.qc.model_copy(update={"exclude_quality_bits": [17]})}
    )
    assert exclusion_reasons("quality_bit_2;brightness_outlier", "f", config, set()) == ""
    assert exclusion_reasons("quality_bit_17", "f", config, set()) == "quality_bit_17"
    assert exclusion_reasons("missing_pixels", "f", config, set()) == "missing_pixels"
    assert exclusion_reasons("brightness_outlier", "f", config, {"f"}) == "manual_review"


def test_queue_skips_automatic_exclusions_but_keeps_reviewed_ones():
    frames = pd.DataFrame(
        {
            "frame": ["a", "b", "c", "d"],
            "flags": ["brightness_outlier", "quality_bit_17", "", "saturation"],
            "excluded": ["", "quality_bit_17", "", "manual_review"],
            "date_obs": pd.date_range("2013-01-01", periods=4, tz="UTC"),
            "wavelength": 193,
        }
    )
    assert review_queue(frames)["frame"].tolist() == ["a", "d"]


def _flag_one_frame(cache: Path) -> str:
    frames = pd.read_parquet(cache / "frames.parquet")
    frames.loc[2, "flags"] = "brightness_outlier"
    frames.to_parquet(cache / "frames.parquet", index=False)
    return frames.loc[2, "frame"]


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_apply_review_excludes_rejected_frames_without_rebuilding(workspace):
    tmp_path, config = workspace
    config = config.model_copy(
        update={"qc": config.qc.model_copy(update={"review_file": tmp_path / "review.json"})}
    )
    cache = build_cache(config)
    frame = _flag_one_frame(cache)
    frames = pd.read_parquet(cache / "frames.parquet")
    sample_index = int(frames.loc[2, "sample_index"])
    wavelength = int(frames.loc[2, "wavelength"])

    record_decision(config.qc.review_file, frame, "reject")
    result = apply_review(cache, config)
    assert result["newly_excluded"] == [frame]

    samples = pd.read_parquet(cache / "samples.parquet")
    assert not samples.loc[sample_index, f"available_{wavelength}"]
    # The frame was its sample's annotated frame, so that label is now unusable.
    labels = pd.read_parquet(cache / "label_qc.parquet")
    if frame in set(labels["annotated_frame"]):
        assert labels.set_index("annotated_frame").loc[frame, "unusable"]
        assert samples.loc[sample_index, "split"] == "excluded"
    assert json.loads((cache / "report.json").read_text())["review"]["rejected"] == 1

    clear_decision(config.qc.review_file, frame)
    assert apply_review(cache, config)["no_longer_excluded"] == [frame]


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_streamlit_app_records_a_rejection(workspace, monkeypatch):
    from streamlit.testing.v1 import AppTest

    tmp_path, config = workspace
    review = tmp_path / "review.json"
    config = config.model_copy(
        update={"qc": config.qc.model_copy(update={"review_file": review})}
    )
    cache = build_cache(config)
    frame = _flag_one_frame(cache)
    config_path = tmp_path / "preprocess.yaml"
    config_path.write_text(yaml.safe_dump(json.loads(config.model_dump_json())))
    monkeypatch.setenv("SOLARSIGHT_PREPROCESS_CONFIG", str(config_path))

    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert frame in app.markdown[0].value or any(frame in m.value for m in app.markdown)
    reject = next(b for b in app.button if "Reject" in b.label)
    app.text_input[0].input("looks fine but testing")
    reject.click().run()
    assert not app.exception
    assert load_reviews(review).frames[frame].decision == "reject"
    assert any("Nothing left" in s.value for s in app.success)


@pytest.mark.skipif(not TABLE.exists(), reason="pinned aiapy table not present")
def test_apply_review_requalifies_quality_flags_from_config(workspace):
    tmp_path, config = workspace
    cache = build_cache(config)
    frames = pd.read_parquet(cache / "frames.parquet")
    frames["quality"] = 1073741824 | (1 << 2)  # quicklook + bit 2 on every frame
    frames.to_parquet(cache / "frames.parquet", index=False)

    apply_review(cache, config)  # expected bits [30]: bit 2 becomes a flag
    assert (pd.read_parquet(cache / "frames.parquet")["flags"] == "quality_bit_2").all()

    quiet = config.model_copy(
        update={"qc": config.qc.model_copy(update={"expected_quality_bits": [2, 30]})}
    )
    apply_review(cache, quiet)
    assert (pd.read_parquet(cache / "frames.parquet")["flags"] == "").all()


def test_label_outlines_are_drawn_on_the_canonical_grid():
    import numpy as np

    from solarsight.preprocessing.geometry import canonical_center, canonical_radius
    from solarsight.visualization.overlays import LABEL_COLORS, draw_label_outlines

    square = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]
    image = np.zeros((128, 128), dtype=np.uint8)
    rgb = draw_label_outlines(image, {"coronal_hole": [square]})
    assert rgb.shape == (128, 128, 3) and image.max() == 0  # input untouched
    edge = int(round(canonical_center(128) - 0.2 * canonical_radius(128)))
    middle = int(canonical_center(128))
    assert rgb[middle, edge].max() > 0  # on the outline
    assert rgb[middle, middle].tolist() == [0, 0, 0]  # inside is not filled
    assert np.argmax(rgb[middle, edge]) == np.argmax(LABEL_COLORS["coronal_hole"])
