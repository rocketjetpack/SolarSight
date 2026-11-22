"""Manual review of flagged frames.

Frames flagged by QC (brightness outliers, inversion outliers, QUALITY bits that
aren't excluded automatically, ...) are reviewed one by one in the Streamlit
app ``app/frame_review.py``. Each decision is stored in a JSON review file:

    {"frames": {"<frame-store relative path>": {"decision": "reject", ...}, ...}}

A "reject" makes the frame unavailable (exclusion reason ``manual_review``);
an "accept" records that the flagged frame was looked at and kept. Apply
decisions to an existing cache with
``python scripts/preprocess_scss_net.py --apply-review`` (no rebuild needed);
a full build applies them too.

Frames excluded by an automatic rule (config ``qc.exclude_flags`` /
``qc.exclude_quality_bits``) are not in the queue: a review cannot override
an instrument-level problem.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import AwareDatetime, BaseModel, Field

from solarsight.io import atomic_write

Decision = Literal["accept", "reject"]


class FrameReview(BaseModel):
    decision: Decision
    note: str = ""
    flags: str = ""  # the frame's flags when it was reviewed
    reviewed_at: AwareDatetime


class ReviewFile(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    frames: dict[str, FrameReview] = Field(default_factory=dict)


def load_reviews(path: str | Path | None) -> ReviewFile:
    if path is None or not Path(path).exists():
        return ReviewFile()
    return ReviewFile.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_reviews(path: str | Path, reviews: ReviewFile) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, (reviews.model_dump_json(indent=2) + "\n").encode("utf-8"))


def record_decision(
    path: str | Path, frame: str, decision: Decision, *, note: str = "", flags: str = ""
) -> ReviewFile:
    """Add or replace the decision for one frame and save the file atomically."""
    reviews = load_reviews(path)
    reviews.frames[frame] = FrameReview(
        decision=decision, note=note, flags=flags, reviewed_at=datetime.now(UTC)
    )
    save_reviews(path, reviews)
    return reviews


def clear_decision(path: str | Path, frame: str) -> ReviewFile:
    reviews = load_reviews(path)
    if reviews.frames.pop(frame, None) is not None:
        save_reviews(path, reviews)
    return reviews


def rejected_frames(reviews: ReviewFile) -> set[str]:
    return {frame for frame, review in reviews.frames.items() if review.decision == "reject"}


def review_queue(frames: pd.DataFrame) -> pd.DataFrame:
    """Flagged frames that no automatic rule excludes, in time order.

    ``frames`` is a cache's frames table. Frames excluded only by an earlier
    manual review stay in the queue, so a decision can be revisited.
    """
    automatic = frames["excluded"].map(
        lambda reasons: any(r and r != "manual_review" for r in reasons.split(";"))
    )
    queue = frames[(frames["flags"] != "") & ~automatic]
    return queue.sort_values(["date_obs", "wavelength"])
