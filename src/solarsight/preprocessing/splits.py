"""Temporal train/validation/test splits in calendar-month blocks with buffers.

Each year holds out one validation block and one test block of whole calendar
months, rotated between years so every split covers several seasons (the B0
angle, and so polar visibility, varies through the year). This follows the
practice of CHRONNOS (Jarolim et al. 2021: Nov-Dec of each year as test) and
SDOML (Galvez et al. 2019: temporally blocked splits).

Training samples within ``buffer_days`` of a held-out block are dropped
(assigned "buffer"): the same coronal hole or active region stays on the disk
for many days. The buffer width is a project choice, not a published value.
"""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, Field, model_validator

SPLITS = ("train", "validation", "test", "buffer")


class YearBlocks(BaseModel):
    validation: list[int] = Field(min_length=1)  # months 1-12
    test: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def disjoint(self):
        if set(self.validation) & set(self.test):
            raise ValueError("validation and test months overlap")
        if not all(1 <= m <= 12 for m in self.validation + self.test):
            raise ValueError("months must be 1-12")
        return self


class SplitConfig(BaseModel):
    years: dict[int, YearBlocks]
    buffer_days: float = Field(default=7.0, ge=0)


def _month_bounds(year: int, month: int) -> tuple[datetime, datetime]:
    start = datetime(year, month, 1, tzinfo=UTC)
    end = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=UTC)
    return start, end


def held_out_intervals(config: SplitConfig) -> list[tuple[datetime, datetime, str]]:
    intervals = []
    for year, blocks in config.years.items():
        for split, months in (("validation", blocks.validation), ("test", blocks.test)):
            for month in months:
                start, end = _month_bounds(year, month)
                intervals.append((start, end, split))
    return intervals


def assign_splits(times: Sequence[datetime], config: SplitConfig) -> list[str]:
    """Split name for each time: train, validation, test or buffer.

    Years missing from the config raise, so a new year of data cannot silently
    land entirely in training.
    """
    intervals = held_out_intervals(config)
    buffer = timedelta(days=config.buffer_days)
    result = []
    for t in times:
        if t.year not in config.years:
            raise ValueError(f"No split blocks configured for year {t.year} ({t.isoformat()})")
        split = "train"
        for start, end, name in intervals:
            if start <= t < end:
                split = name
                break
        if split == "train" and any(
            start - buffer <= t < end + buffer for start, end, _ in intervals
        ):
            split = "buffer"
        result.append(split)
    return result


def describe(config: SplitConfig) -> list[str]:
    lines = []
    for year, blocks in sorted(config.years.items()):
        lines.append(
            f"{year}: validation months {blocks.validation}, test months {blocks.test}"
        )
    lines.append(f"buffer: {config.buffer_days} days around held-out blocks")
    return lines
