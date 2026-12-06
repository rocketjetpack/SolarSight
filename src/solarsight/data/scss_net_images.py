"""
Bulk retrieval of Helioviewer JP2 frames for SCSS-Net annotations.

Each (annotation, wavelength) pair is one task. The outcome of every attempt is
appended to a JSON Lines manifest of AnnotationFrameRecord; the latest record
for a pair is authoritative. Runs are resumable: completed tasks and
time-offset rejections are skipped, and every other failure is retried.

Frames are stored once in a FrameStore, however many annotations resolve to
them. Failures of the local environment (OSError, such as a full disk) and
runs of consecutive network or server errors abort the run instead of being
recorded as thousands of failed tasks.
"""

import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tqdm import tqdm

from solarsight.data.fetching import (
    MAX_CONSECUTIVE_FAILURES,
    RunAborted,
    drop_incomplete_final_line,
    fetch_frame,
    is_complete,
    load_latest,
    run_lock,
)
from solarsight.data.frame_store import FrameStore
from solarsight.data.helioviewer import HelioviewerClient
from solarsight.models.annotations import SolarAnnotation
from solarsight.models.frames import AnnotationFrameRecord
from solarsight.models.helioviewer import AIA_SOURCE_IDS, HelioviewerRequest

AIA_EUV_WAVELENGTHS = (94, 131, 171, 193, 211, 304, 335)

# An annotation's own-wavelength frame counts as the annotated frame when its
# DATE-OBS is within this of the annotation timestamp (both are centiseconds).
EXACT_MATCH_TOLERANCE = timedelta(milliseconds=5)

# SCSS-Net RADIUS vs header R_SUN was 0.998-1.0008 on sampled frames.
RADIUS_RATIO_RANGE = (0.99, 1.01)

# Failure messages recorded in this manifest (worded as they always have been here).
OFFSET_MESSAGE = ("Nearest frame was observed at {observed}, {offset} from the requested date "
                  "(tolerance {tolerance})")
CONFLICT_MESSAGE = "The stored frame's header differs from the header Helioviewer now serves"

TaskKey = tuple[str, int]


@dataclass
class RunStats:
    downloaded: int = 0
    reused: int = 0  # stored by linking to a frame that was already in the store
    skipped: int = 0  # already complete from an earlier run
    failed: int = 0


def load_manifest(path: str | Path) -> dict[TaskKey, AnnotationFrameRecord]:
    """The latest record for each (annotation_file, wavelength).

    A malformed final line (an interrupted write) is skipped with a warning; any
    other malformed line raises ValueError.
    """
    return load_latest(path, AnnotationFrameRecord,
                       lambda r: (r.annotation_file, r.wavelength), stacklevel=3)


def _fetch_one(
    annotation: SolarAnnotation,
    wavelength: int,
    request: HelioviewerRequest,
    client: HelioviewerClient,
    store: FrameStore,
    stats: RunStats,
) -> AnnotationFrameRecord:
    """Fetch (or reuse) one frame through fetching.fetch_frame and record it against the
    annotation; on the annotated wavelength a stored record also says whether it is the exact
    annotated frame and the annotation's RADIUS over the header's R_SUN."""
    source_id = AIA_SOURCE_IDS[wavelength]
    result = fetch_frame(request, source_id, client, store,
                         offset_message=OFFSET_MESSAGE, conflict_message=CONFLICT_MESSAGE)
    if result.outcome == "downloaded":
        stats.downloaded += 1
    elif result.outcome == "reused":
        stats.reused += 1

    extra = {}
    annotated = wavelength == annotation.observation.wavelength_angstrom
    if result.outcome != "failed" and annotated:
        extra = dict(
            exact_match=abs(request.time_offset(result.header)) < EXACT_MATCH_TOLERANCE,
            radius_ratio=(annotation.image_geometry.solar_radius_pixels
                          / result.header.r_sun_pixels),
        )
    return AnnotationFrameRecord(
        annotation_file=annotation.source.original_file,
        feature_type=annotation.feature_type,
        annotated_wavelength=annotation.observation.wavelength_angstrom,
        wavelength=wavelength,
        source_id=source_id,
        requested_date=request.date,
        recorded_at=datetime.now(UTC),
        **result.record_fields(),
        **extra,
    )


def fetch_annotation_images(
    annotations: Sequence[SolarAnnotation],
    wavelengths: Sequence[int],
    client: HelioviewerClient,
    store: FrameStore,
    manifest_path: str | Path,
    *,
    retry_failed: bool = False,
    progress: bool = False,
) -> RunStats:
    """Fetch and store the frame for every (annotation, wavelength) not already done.

    Raises RunAborted after MAX_CONSECUTIVE_FAILURES network or server errors in a
    row, and lets OSError (local storage failures) propagate. Both leave the
    manifest consistent, so the run can simply be repeated.
    """
    unsupported = [wavelength for wavelength in wavelengths if wavelength not in AIA_SOURCE_IDS]
    if unsupported:
        raise ValueError(f"Unsupported AIA wavelengths: {unsupported}")

    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    stats = RunStats()

    with run_lock(manifest_path.with_suffix(".lock")):
        drop_incomplete_final_line(manifest_path)
        latest = load_manifest(manifest_path)
        consecutive_failures = 0

        with open(manifest_path, "ab") as manifest:
            for annotation in tqdm(annotations, disable=not progress, unit="annotation"):
                request = HelioviewerRequest(
                    date=annotation.observation.timestamp,
                    source_ids=tuple(AIA_SOURCE_IDS[wavelength] for wavelength in wavelengths),
                )

                for wavelength in wavelengths:
                    key = (annotation.source.original_file, wavelength)
                    if is_complete(latest.get(key), store, retry_failed):
                        stats.skipped += 1
                        continue

                    record = _fetch_one(annotation, wavelength, request, client, store, stats)

                    # The frame (if any) is already stored, so a crash before this
                    # line is healed by the next run reusing the stored frame.
                    manifest.write(record.model_dump_json().encode("utf-8") + b"\n")
                    manifest.flush()
                    os.fsync(manifest.fileno())
                    latest[key] = record

                    if record.status == "stored":
                        consecutive_failures = 0
                        continue

                    stats.failed += 1
                    if record.error_type == "network" or (record.status_code or 0) >= 500:
                        consecutive_failures += 1
                    else:
                        consecutive_failures = 0

                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        raise RunAborted(
                            f"{consecutive_failures} consecutive network or server failures; "
                            f"last: {record.error_endpoint}: {record.error_message}"
                        )

    return stats


def summarize_manifest(
    latest: dict[TaskKey, AnnotationFrameRecord],
    annotations: Sequence[SolarAnnotation],
    wavelengths: Sequence[int],
) -> list[str]:
    """Human-readable summary of the manifest for these annotations and wavelengths."""
    tasks = [
        (annotation.source.original_file, wavelength)
        for annotation in annotations
        for wavelength in wavelengths
    ]
    records = [latest[task] for task in tasks if task in latest]
    stored = [record for record in records if record.status == "stored"]
    failed = [record for record in records if record.status == "failed"]

    lines = [
        f"Tasks: {len(tasks)}  stored: {len(stored)}  failed: {len(failed)}  "
        f"not attempted: {len(tasks) - len(records)}"
    ]

    for wavelength in wavelengths:
        counts = Counter(record.status for record in records if record.wavelength == wavelength)
        lines.append(
            f"  {wavelength:>4} Å  stored {counts['stored']:>5}  failed {counts['failed']:>5}"
        )

    lines.append(f"Distinct frames stored: {len({record.frame for record in stored})}")

    if failed:
        by_type = Counter((record.error_type, record.error_endpoint) for record in failed)
        lines.append("Failures by type:")
        for (error_type, endpoint), count in by_type.most_common():
            lines.append(f"  {error_type} at {endpoint}: {count}")

    inexact = [record for record in stored if record.exact_match is False]
    lines.append(
        f"Annotated-wavelength frames that are NOT the exact annotated frame: {len(inexact)}"
    )
    for record in inexact[:10]:
        lines.append(f"  {record.annotation_file}: offset {record.time_offset_seconds:+.2f} s")

    low, high = RADIUS_RATIO_RANGE
    outliers = [
        record
        for record in stored
        if record.radius_ratio is not None and not low <= record.radius_ratio <= high
    ]
    lines.append(f"Annotation RADIUS / R_SUN outside [{low}, {high}]: {len(outliers)}")
    for record in outliers[:10]:
        lines.append(f"  {record.annotation_file}: {record.radius_ratio:.4f}")

    stored_tasks = {(record.annotation_file, record.wavelength) for record in stored}
    incomplete = sorted(
        {file for file, wavelength in tasks if (file, wavelength) not in stored_tasks}
    )
    lines.append(f"Annotations missing at least one wavelength: {len(incomplete)}")

    return lines


def verify_manifest(latest: dict[TaskKey, AnnotationFrameRecord], store: FrameStore) -> list[str]:
    """Check that every stored record still points at the frame it recorded."""
    problems = []
    for record in latest.values():
        if record.status != "stored":
            continue
        frame = store.load(record.frame)
        if frame is None:
            problems.append(
                f"{record.annotation_file} ({record.wavelength} Å): {record.frame} is missing"
            )
        elif frame.sha256 != record.sha256:
            problems.append(
                f"{record.annotation_file} ({record.wavelength} Å): {record.frame} sha256 changed"
            )
    return problems
