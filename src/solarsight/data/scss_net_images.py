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
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tqdm import tqdm

from solarsight.data.frame_store import FrameConflictError, FrameStore
from solarsight.data.helioviewer import HelioviewerClient, HelioviewerFetchError
from solarsight.models.annotations import SolarAnnotation
from solarsight.models.frames import AnnotationFrameRecord
from solarsight.models.helioviewer import AIA_SOURCE_IDS, HelioviewerImage, HelioviewerRequest

AIA_EUV_WAVELENGTHS = (94, 131, 171, 193, 211, 304, 335)

# An annotation's own-wavelength frame counts as the annotated frame when its
# DATE-OBS is within this of the annotation timestamp (both are centiseconds).
EXACT_MATCH_TOLERANCE = timedelta(milliseconds=5)

# SCSS-Net RADIUS vs header R_SUN was 0.998-1.0008 on sampled frames.
RADIUS_RATIO_RANGE = (0.99, 1.01)

MAX_CONSECUTIVE_FAILURES = 10

TaskKey = tuple[str, int]


class RunAborted(Exception):
    """The run stopped because of repeated network or server failures."""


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
    path = Path(path)
    if not path.exists():
        return {}

    lines = path.read_text(encoding="utf-8").splitlines()
    latest: dict[TaskKey, AnnotationFrameRecord] = {}

    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = AnnotationFrameRecord.model_validate_json(line)
        except ValueError as exc:
            if number == len(lines):
                warnings.warn(
                    f"{path}:{number}: ignoring incomplete final line (interrupted write?)",
                    stacklevel=2,
                )
                continue
            raise ValueError(f"{path}:{number}: invalid manifest record: {exc}") from exc
        latest[(record.annotation_file, record.wavelength)] = record

    return latest


def _drop_incomplete_final_line(path: Path) -> None:
    """Truncate a partial final line so the next append starts on a new line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with open(path, "r+b") as file:
            file.truncate(data.rfind(b"\n") + 1)


@contextmanager
def _run_lock(lock_path: Path) -> Iterator[None]:
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(
            f"{lock_path} exists, so another fetch may be running. If none is "
            "(for example after a crash), delete the file and run again."
        ) from None
    try:
        with os.fdopen(fd, "w") as file:
            file.write(f"{os.getpid()}\n")
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def _is_complete(
    previous: AnnotationFrameRecord | None, store: FrameStore, retry_failed: bool
) -> bool:
    if previous is None:
        return False
    if previous.status == "stored":
        frame = store.load(previous.frame)
        return frame is not None and frame.sha256 == previous.sha256
    # A missing frame near the requested time is not transient.
    return previous.error_type == "time_offset" and not retry_failed


def _fetch_one(
    annotation: SolarAnnotation,
    wavelength: int,
    request: HelioviewerRequest,
    client: HelioviewerClient,
    store: FrameStore,
    stats: RunStats,
) -> AnnotationFrameRecord:
    source_id = AIA_SOURCE_IDS[wavelength]
    common = dict(
        annotation_file=annotation.source.original_file,
        feature_type=annotation.feature_type,
        annotated_wavelength=annotation.observation.wavelength_angstrom,
        wavelength=wavelength,
        source_id=source_id,
        requested_date=request.date,
    )
    header = None
    stage = "getClosestImage"

    def failed(error_type, message, status_code=None) -> AnnotationFrameRecord:
        return AnnotationFrameRecord(
            **common,
            status="failed",
            date_obs=header.date_obs if header else None,
            time_offset_seconds=request.time_offset(header).total_seconds() if header else None,
            error_endpoint=stage,
            error_type=error_type,
            error_message=message,
            status_code=status_code,
            recorded_at=datetime.now(UTC),
        )

    try:
        closest = client.closest_image(request, source_id)
        stage = "getJP2Header"
        header = client.jp2_header(closest.id)

        if not request.within_time_tolerance(header):
            return failed(
                "time_offset",
                f"Nearest frame was observed at {header.date_obs.isoformat()}, "
                f"{request.time_offset(header)} from the requested date "
                f"(tolerance {request.max_time_offset})",
            )

        stage = "store"
        frame = store.get(header)
        if frame is not None:
            if frame.header != header:
                return failed(
                    "conflict",
                    "The stored frame's header differs from the header Helioviewer now serves",
                )
            stats.reused += 1
        else:
            stage = "getJP2Image"
            jp2 = client.jp2_image(request, source_id)
            image = HelioviewerImage(
                source_id=source_id, image_id=closest.id, header=header, jp2=jp2
            )
            stage = "store"
            frame = store.save(image, retrieved_with=request.params_for(source_id))
            stats.downloaded += 1

    except HelioviewerFetchError as exc:
        stage = exc.endpoint
        return failed(exc.error_type, exc.message, exc.status_code)
    except FrameConflictError as exc:
        return failed("conflict", str(exc))
    except ValueError as exc:
        # Failed validation or a JP2 that does not decode.
        return failed("invalid_response", str(exc))

    offset = request.time_offset(header)
    annotated = wavelength == annotation.observation.wavelength_angstrom
    return AnnotationFrameRecord(
        **common,
        status="stored",
        frame=store.relative(store.path_for(header)),
        sha256=frame.sha256,
        date_obs=header.date_obs,
        time_offset_seconds=offset.total_seconds(),
        exact_match=abs(offset) < EXACT_MATCH_TOLERANCE if annotated else None,
        radius_ratio=(
            annotation.image_geometry.solar_radius_pixels / header.r_sun_pixels
            if annotated
            else None
        ),
        recorded_at=datetime.now(UTC),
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

    with _run_lock(manifest_path.with_suffix(".lock")):
        _drop_incomplete_final_line(manifest_path)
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
                    if _is_complete(latest.get(key), store, retry_failed):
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
