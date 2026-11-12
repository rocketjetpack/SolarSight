"""
Storage of SDO/AIA JPEG2000 frames exactly as Helioviewer served them.

Layout, keyed by the observation (wavelength + DATE-OBS) rather than by request:

    {root}/aia/{wavelength}/{YYYY}/{MM}/{YYYY_MM_DD__HH_MM_SS_cc}__SDO_AIA_AIA_{wavelength}.jp2
    {root}/aia/{wavelength}/{YYYY}/{MM}/{same stem}.json   <- StoredFrame sidecar

The stem follows Helioviewer's and SCSS-Net's own naming, so an annotation's
own-wavelength frame has the same stem as the annotation file. Directory dates
come from DATE-OBS: the frame nearest a midnight request is often on the
previous day.

Guarantees:
- Every file is fully decoded before it is written, so truncated or corrupt
  downloads never enter the store.
- Writes are atomic (temporary file, fsync, rename). The JP2 is written before
  its sidecar, so the sidecar marks a complete write.
- A stored file is never overwritten with different bytes.
"""

import hashlib
import os
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from PIL import Image

from solarsight.models.frames import StoredFrame
from solarsight.models.helioviewer import AIA_SOURCE_IDS, HelioviewerImage, HelioviewerJP2Header

TEMP_SUFFIX = ".tmp"


class FrameConflictError(Exception):
    """Different bytes are already stored for the same observation."""


def frame_stem(header: HelioviewerJP2Header) -> str:
    """Helioviewer-style stem, e.g. 2012_05_14__23_59_55_84__SDO_AIA_AIA_193.

    Centisecond precision is collision-free: frames in one AIA channel are at
    least 12 s apart.
    """
    date = header.date_obs.astimezone(UTC)
    centiseconds = date.microsecond // 10000
    return f"{date:%Y_%m_%d__%H_%M_%S}_{centiseconds:02d}__SDO_AIA_AIA_{header.wavelength_angstrom}"


def check_decodes(jp2: bytes, header: HelioviewerJP2Header) -> None:
    """Fully decode a JP2 and confirm it matches its header.

    A truncated JP2 still starts with a valid signature and XML header, so only
    a full decode catches it. Raises ValueError.
    """
    try:
        with Image.open(BytesIO(jp2)) as image:
            image.load()
            mode, size = image.mode, image.size
    except Exception as exc:
        # Pillow signals bad data with OSError and other exception types.
        # Normalize to ValueError so it is never mistaken for a local I/O failure.
        raise ValueError(f"JP2 does not decode: {exc}") from exc

    expected_size = (header.width, header.height)
    if mode != "L" or size != expected_size:
        raise ValueError(f"Decoded image is {mode} {size}; expected L {expected_size}")


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes) -> None:
    temp = path.with_name(f".{path.name}{TEMP_SUFFIX}")
    try:
        with open(temp, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        _fsync_directory(path.parent)
    except BaseException:
        # Includes KeyboardInterrupt: never leave a partial temporary file behind.
        temp.unlink(missing_ok=True)
        raise


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FrameStore:
    """JP2 frames and their sidecars under one root directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path_for(self, header: HelioviewerJP2Header) -> Path:
        if header.telescope != "SDO" or header.wavelength_angstrom not in AIA_SOURCE_IDS:
            raise ValueError(
                f"Only SDO/AIA frames are supported, got {header.telescope} "
                f"{header.wavelength_angstrom}"
            )
        date = header.date_obs.astimezone(UTC)
        return (
            self.root
            / "aia"
            / str(header.wavelength_angstrom)
            / f"{date:%Y}"
            / f"{date:%m}"
            / f"{frame_stem(header)}.jp2"
        )

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def get(self, header: HelioviewerJP2Header) -> StoredFrame | None:
        """The stored frame for this observation, if completely written."""
        return self._read(self.path_for(header))

    def load(self, relative_path: str) -> StoredFrame | None:
        """The stored frame at a path relative to the root, if completely written."""
        return self._read(self.root / relative_path)

    def _read(self, jp2_path: Path) -> StoredFrame | None:
        sidecar_path = jp2_path.with_suffix(".json")
        if not sidecar_path.exists():
            return None

        frame = StoredFrame.model_validate_json(sidecar_path.read_text(encoding="utf-8"))
        if not jp2_path.exists() or jp2_path.stat().st_size != frame.size_bytes:
            return None

        return frame

    def save(
        self,
        image: HelioviewerImage,
        retrieved_with: dict[str, str | int],
        retrieved_at: datetime | None = None,
    ) -> StoredFrame:
        """Store a validated image. Idempotent for identical bytes.

        Raises ValueError if the image does not decode, and FrameConflictError if
        different bytes are already stored for the same observation.
        """
        jp2_path = self.path_for(image.header)
        sidecar_path = jp2_path.with_suffix(".json")

        check_decodes(image.jp2, image.header)
        sha256 = hashlib.sha256(image.jp2).hexdigest()

        if sidecar_path.exists():
            existing = StoredFrame.model_validate_json(sidecar_path.read_text(encoding="utf-8"))
            if existing.sha256 != sha256:
                raise FrameConflictError(
                    f"{self.relative(jp2_path)} is already stored with sha256 "
                    f"{existing.sha256}; refusing to overwrite it with {sha256}"
                )
            if _file_sha256(jp2_path) != sha256:
                # The committed sidecar vouches for exactly these bytes, so a
                # missing or damaged file can be repaired.
                _atomic_write(jp2_path, image.jp2)
            return existing

        frame = StoredFrame(
            file=jp2_path.name,
            sha256=sha256,
            size_bytes=len(image.jp2),
            source_id=image.source_id,
            image_id=image.image_id,
            header=image.header,
            retrieved_at=retrieved_at or datetime.now(UTC),
            retrieved_with=retrieved_with,
        )

        jp2_path.parent.mkdir(parents=True, exist_ok=True)
        # A JP2 without a sidecar is an uncommitted write, safe to replace.
        _atomic_write(jp2_path, image.jp2)
        sidecar = frame.model_dump_json(by_alias=True, indent=2) + "\n"
        _atomic_write(sidecar_path, sidecar.encode("utf-8"))

        return frame

    def verify(self) -> list[str]:
        """Check every stored frame thoroughly. Returns a list of problems.

        Decodes every file (about 0.5 s each).
        """
        problems: list[str] = []
        if not self.root.exists():
            return problems

        for sidecar_path in sorted(self.root.rglob("*.json")):
            jp2_path = sidecar_path.with_suffix(".jp2")
            name = self.relative(jp2_path)

            try:
                frame = StoredFrame.model_validate_json(sidecar_path.read_text(encoding="utf-8"))
            except ValueError as exc:
                problems.append(f"{self.relative(sidecar_path)}: invalid sidecar: {exc}")
                continue

            if not jp2_path.exists():
                problems.append(f"{name}: JP2 file is missing")
                continue

            data = jp2_path.read_bytes()
            if hashlib.sha256(data).hexdigest() != frame.sha256:
                problems.append(f"{name}: sha256 does not match the sidecar")
                continue

            try:
                check_decodes(data, frame.header)
                if HelioviewerJP2Header.from_xml(data) != frame.header:
                    problems.append(f"{name}: embedded header does not match the sidecar")
                if self.path_for(frame.header) != jp2_path:
                    problems.append(f"{name}: stored at the wrong path for its DATE-OBS")
            except ValueError as exc:
                problems.append(f"{name}: {exc}")

        for jp2_path in sorted(self.root.rglob("*.jp2")):
            if not jp2_path.with_suffix(".json").exists():
                problems.append(
                    f"{self.relative(jp2_path)}: JP2 without sidecar (incomplete write)"
                )

        for temp_path in sorted(self.root.rglob(f"*{TEMP_SUFFIX}")):
            problems.append(f"{self.relative(temp_path)}: leftover temporary file")

        return problems
