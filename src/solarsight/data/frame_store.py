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
import multiprocessing as mp
import os
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from PIL import Image

from solarsight.io import TEMP_SUFFIX
from solarsight.io import atomic_write as _atomic_write
from solarsight.models.frames import StoredFrame
from solarsight.models.helioviewer import AIA_SOURCE_IDS, HelioviewerImage, HelioviewerJP2Header

SDO_TELESCOPES = frozenset({"SDO", "SDO/AIA"})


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


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FrameStore:
    """JP2 frames and their sidecars under one root directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path_for(self, header: HelioviewerJP2Header) -> Path:
        # Helioviewer's 2010 AIA headers say TELESCOP = "SDO/AIA"; later ones say "SDO".
        supported = header.wavelength_angstrom in AIA_SOURCE_IDS
        if header.telescope not in SDO_TELESCOPES or not supported:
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

    def verify(self, workers: int | None = None) -> list[str]:
        """Check every stored frame thoroughly. Returns a list of problems.

        Decodes every file (about 0.35 s each; the decode holds the GIL, so it runs in
        ``workers`` processes, default the CPUs this process may use; 1 runs serially).
        """
        problems: list[str] = []
        if not self.root.exists():
            return problems

        sidecars, jp2s, temps = [], [], []
        for directory, _, names in os.walk(self.root):  # one walk; symlinks not followed
            for name in names:
                path = Path(directory) / name
                if name.endswith(".json"):
                    sidecars.append(path)
                if name.endswith(".jp2"):
                    jp2s.append(path)
                if name.endswith(TEMP_SUFFIX):
                    temps.append(path)
        sidecars.sort()

        workers = workers or len(os.sched_getaffinity(0))
        if workers > 1 and len(sidecars) > 1:
            with mp.get_context("fork").Pool(min(workers, len(sidecars))) as pool:
                results = pool.map(_check_frame, [(self.root, p) for p in sidecars],
                                   chunksize=4)
        else:
            results = [_check_frame((self.root, p)) for p in sidecars]
        for found in results:
            problems.extend(found)

        for jp2_path in sorted(jp2s):
            if not jp2_path.with_suffix(".json").exists():
                problems.append(
                    f"{self.relative(jp2_path)}: JP2 without sidecar (incomplete write)"
                )

        for temp_path in sorted(temps):
            problems.append(f"{self.relative(temp_path)}: leftover temporary file")

        return problems


def _check_frame(task: tuple[Path, Path]) -> list[str]:
    """Problems with one stored frame (``FrameStore.verify``; module level for the pool)."""
    root, sidecar_path = task
    store = FrameStore(root)
    jp2_path = sidecar_path.with_suffix(".jp2")
    name = store.relative(jp2_path)

    try:
        frame = StoredFrame.model_validate_json(sidecar_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{store.relative(sidecar_path)}: invalid sidecar: {exc}"]

    if not jp2_path.exists():
        return [f"{name}: JP2 file is missing"]

    data = jp2_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != frame.sha256:
        return [f"{name}: sha256 does not match the sidecar"]

    problems = []
    try:
        check_decodes(data, frame.header)
        if HelioviewerJP2Header.from_xml(data) != frame.header:
            problems.append(f"{name}: embedded header does not match the sidecar")
        if store.path_for(frame.header) != jp2_path:
            problems.append(f"{name}: stored at the wrong path for its DATE-OBS")
    except ValueError as exc:
        problems.append(f"{name}: {exc}")
    return problems
