"""Small file-system helpers shared across modules."""

import os
import subprocess
from pathlib import Path

TEMP_SUFFIX = ".tmp"


def fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: str | Path, data: bytes) -> None:
    """Write bytes to ``path`` atomically (temporary file, fsync, rename)."""
    path = Path(path)
    temp = path.with_name(f".{path.name}{TEMP_SUFFIX}")
    try:
        with open(temp, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        fsync_directory(path.parent)
    except BaseException:
        # Includes KeyboardInterrupt: never leave a partial temporary file behind.
        temp.unlink(missing_ok=True)
        raise


def _git(args: list[str], repo: str | Path | None) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def git_revision(repo: str | Path | None = None) -> str | None:
    """HEAD commit of the repository containing ``repo`` (default: the working directory).

    None when git is unavailable or ``repo`` is not inside a repository.
    """
    out = _git(["rev-parse", "HEAD"], repo)
    return out.strip() if out is not None else None


def git_dirty(repo: str | Path | None = None) -> bool | None:
    """True if tracked files differ from HEAD (untracked files are ignored); None outside git."""
    out = _git(["status", "--porcelain", "--untracked-files=no"], repo)
    return bool(out.strip()) if out is not None else None
