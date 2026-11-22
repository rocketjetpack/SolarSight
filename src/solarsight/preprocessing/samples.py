"""Group annotations and their per-channel frames into training samples.

A sample is one observation time with up to 7 channel frames and labels for
coronal holes, active regions or both. A CH and an AR annotation within
``merge_window`` of each other (156 pairs in SCSS-Net, almost all within 1 s)
become one sample labelled for both features.
"""

from collections.abc import Sequence
from datetime import UTC, timedelta

from pydantic import AwareDatetime, ConfigDict, Field

from solarsight.data.scss_net_images import AIA_EUV_WAVELENGTHS, TaskKey
from solarsight.models.annotations import SolarAnnotation, SolarSightModel
from solarsight.models.frames import AnnotationFrameRecord

FEATURES = ("coronal_hole", "active_region")


class SampleLabel(SolarSightModel):
    model_config = ConfigDict(frozen=True)

    feature_type: str
    annotation_file: str  # SCSS-Net zip member name, e.g. ch_custom/<stem>.txt
    annotated_wavelength: int
    annotated_frame: str  # frame-store relative path of the exact annotated frame
    timestamp: AwareDatetime


class SampleFrame(SolarSightModel):
    model_config = ConfigDict(frozen=True)

    wavelength: int
    frame: str | None = None  # None when no frame was found within tolerance
    time_offset_seconds: float | None = None


class Sample(SolarSightModel):
    model_config = ConfigDict(frozen=True)

    sample_id: str
    time: AwareDatetime
    frames: list[SampleFrame] = Field(min_length=1)
    labels: list[SampleLabel] = Field(min_length=1)

    def frame_for(self, wavelength: int) -> SampleFrame:
        for frame in self.frames:
            if frame.wavelength == wavelength:
                return frame
        raise KeyError(wavelength)

    def label_for(self, feature_type: str) -> SampleLabel | None:
        for label in self.labels:
            if label.feature_type == feature_type:
                return label
        return None


def sample_id_for(annotation: SolarAnnotation) -> str:
    t = annotation.observation.timestamp.astimezone(UTC)
    return f"{t:%Y_%m_%d__%H_%M_%S}_{t.microsecond // 10000:02d}"


def assemble_samples(
    annotations: Sequence[SolarAnnotation],
    manifest: dict[TaskKey, AnnotationFrameRecord],
    *,
    wavelengths: Sequence[int] = AIA_EUV_WAVELENGTHS,
    merge_window: timedelta = timedelta(seconds=60),
) -> list[Sample]:
    """Build samples, merging CH/AR annotations within ``merge_window``.

    Each label must have its exact annotated frame stored; annotations without
    it are skipped (none in the current data). A labelled channel uses its
    exact annotated frame; other channels use the earliest annotation's frame,
    falling back to the other annotation's frame if the first has none.
    """
    ordered = sorted(
        annotations, key=lambda a: (a.observation.timestamp, a.source.original_file)
    )
    groups: list[list[SolarAnnotation]] = []
    for annotation in ordered:
        if groups:
            group = groups[-1]
            same_time = (
                annotation.observation.timestamp - group[0].observation.timestamp
                <= merge_window
            )
            new_feature = annotation.feature_type not in {a.feature_type for a in group}
            if same_time and new_feature:
                group.append(annotation)
                continue
        groups.append([annotation])

    samples = []
    for group in groups:
        labels = []
        for annotation in group:
            key = (annotation.source.original_file, annotation.observation.wavelength_angstrom)
            record = manifest.get(key)
            if record is None or record.status != "stored" or not record.exact_match:
                continue
            labels.append(
                SampleLabel(
                    feature_type=annotation.feature_type,
                    annotation_file=annotation.source.original_file,
                    annotated_wavelength=annotation.observation.wavelength_angstrom,
                    annotated_frame=record.frame,
                    timestamp=annotation.observation.timestamp,
                )
            )
        if not labels:
            continue

        frames = []
        for wavelength in wavelengths:
            # A label's own channel uses exactly the frame it was drawn on.
            labelled = [
                annotation
                for annotation in group
                if annotation.observation.wavelength_angstrom == wavelength
                and annotation.source.original_file in {label.annotation_file for label in labels}
            ]
            chosen = None
            for annotation in labelled + [a for a in group if a not in labelled]:
                record = manifest.get((annotation.source.original_file, wavelength))
                if record is not None and record.status == "stored":
                    chosen = record
                    break
            frames.append(
                SampleFrame(
                    wavelength=wavelength,
                    frame=chosen.frame if chosen else None,
                    time_offset_seconds=chosen.time_offset_seconds if chosen else None,
                )
            )

        samples.append(
            Sample(
                sample_id=sample_id_for(group[0]),
                time=group[0].observation.timestamp,
                frames=frames,
                labels=labels,
            )
        )
    return samples
