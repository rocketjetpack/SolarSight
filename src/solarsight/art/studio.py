"""Reproducible art runs: parameters, seed, data, git state, sketch source, honesty ledger.

A piece lives in two places:

- ``art/<piece>/``          tracked: brief.md, journal.md, sketch code
- ``outputs/art/<piece>/``  git-ignored: one directory per run, holding the renders,
                            ``run.json``, a copy of the sketch and ``sources/``: every .py
                            of the piece folder (modules the sketch imports included)

Usage in a sketch::

    from solarsight.art.studio import Studio

    studio = Studio("dark-archive")
    with studio.run("asinh-sweep", params={"softening": 0.02}, seed=7) as run:
        run.data("2014_01_03__00_00_11_34", wavelength=193, unit="dn_per_s")
        toned = asinh_stretch(frame.data, softening=0.02)
        run.ledger.record_toned(toned)
        run.save_png("study.png", rgb)

The ledger records every transform, repair, addition and selection applied to the data.
``Colophon`` turns it into the statement that ships with the piece, and every saved file
carries it in its metadata.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from solarsight.io import atomic_write, git_dirty, git_revision

Mode = Literal["documentary", "interpretive", "generative"]
KINDS = ("transform", "repair", "addition", "selection", "note")
MODES = ("documentary", "interpretive", "generative")


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not s:
        raise ValueError(f"cannot make a slug from {text!r}")
    return s


@dataclass
class LedgerEntry:
    step: str
    kind: str = "transform"
    params: dict = field(default_factory=dict)
    note: str = ""


@dataclass
class Ledger:
    """Everything done to the data between the archive and the final pixels.

    Kinds: ``transform`` (tone curves, colour maps, resampling), ``repair`` (filled gaps,
    removed artefacts), ``addition`` (anything not in the data: texture, noise, glow),
    ``selection`` (which frames, crops or outputs were kept and why), ``note``.
    """

    entries: list[LedgerEntry] = field(default_factory=list)

    def record(self, step: str, *, kind: str = "transform", note: str = "", **params) -> None:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.entries.append(LedgerEntry(step=step, kind=kind, params=params, note=note))

    def record_toned(self, toned, note: str = "") -> None:
        """Record every step of a ``tone.Toned`` result."""
        for p in toned.params:
            p = dict(p)
            self.record(p.pop("step", "tone"), kind="transform", note=note, **p)

    def of_kind(self, kind: str) -> list[LedgerEntry]:
        return [e for e in self.entries if e.kind == kind]

    def to_list(self) -> list[dict]:
        return [asdict(e) for e in self.entries]


@dataclass
class Colophon:
    """The statement that ships with a piece: what it is, what data, what was done to it."""

    title: str
    mode: str  # documentary | interpretive | generative
    statement: str = ""
    data: list[dict] = field(default_factory=list)
    credits: list[str] = field(default_factory=lambda: [
        "SDO/AIA data courtesy of NASA/SDO and the AIA science team.",
        "Images retrieved through the Helioviewer.org API.",
        "Feature labels: SCSS-Net (Mackovjak et al. 2021, MNRAS 508, 3111), GPL-3.0.",
    ])
    ledger: list[dict] = field(default_factory=list)
    run: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

    def to_dict(self) -> dict:
        return asdict(self)

    def data_summary(self) -> dict:
        """Inputs in brief: count, time span, and the values every input shares."""
        if not self.data:
            return {"count": 0}
        shared = {k: v for k, v in self.data[0].items()
                  if all(d.get(k) == v for d in self.data[1:]) and not isinstance(v, (list, dict))}
        ids = [d.get("sample_id") for d in self.data if d.get("sample_id")]
        times = sorted(str(d["time"]) for d in self.data if d.get("time"))
        out = {"count": len(self.data), "shared": shared}
        if ids:
            out["sample_ids"] = ids if len(ids) <= 40 else ids[:3] + ["..."] + ids[-3:]
        if times:
            out["first_time"], out["last_time"] = times[0], times[-1]
        return out

    def compact(self, max_inputs: int = 12) -> dict:
        """``to_dict`` with long input lists summarised (for embedding in image files;
        the full list stays in run.json)."""
        d = self.to_dict()
        if len(self.data) > max_inputs:
            d["data"] = {"summary": self.data_summary(), "full_list": "run.json"}
        return d

    def to_text(self, max_inputs: int = 12) -> str:
        lines = [self.title, "", f"Mode: {self.mode}"]
        if self.statement:
            lines += ["", self.statement]
        if len(self.data) > max_inputs:
            s = self.data_summary()
            lines += ["", f"Data: {s['count']} inputs"
                          + (f", {s.get('first_time')} to {s.get('last_time')}"
                             if s.get("first_time") else "")]
            lines += [f"  shared: {json.dumps(s['shared'], default=str)}"]
            lines += ["  full list: run.json"]
        elif self.data:
            lines += ["", "Data:"]
            lines += [f"  - {json.dumps(d, default=str)}" for d in self.data]
        if self.ledger:
            lines += ["", "What was done to the data:"]
            for e in self.ledger:
                params = ", ".join(f"{k}={v}" for k, v in e.get("params", {}).items())
                note = f" ({e['note']})" if e.get("note") else ""
                detail = f": {params}" if params else ""
                lines.append(f"  - [{e['kind']}] {e['step']}{detail}{note}")
        if self.credits:
            lines += ["", "Credits:"] + [f"  - {c}" for c in self.credits]
        if self.run:
            lines += ["", f"Run: {self.run.get('id', '')}  git {self.run.get('git_revision')}"
                          f"{' (dirty)' if self.run.get('git_dirty') else ''}"]
        return "\n".join(lines) + "\n"


class Run:
    """One execution of a sketch. Use as a context manager; ``run.json`` is written on exit."""

    def __init__(self, studio: Studio, name: str, params: dict, seed: int | None,
                 sketch: Path | None):
        self.studio = studio
        self.name = name
        self.params = dict(params)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.started = datetime.now(UTC)
        self.id = f"{self.started:%Y%m%d-%H%M%S}-{_slug(name)}"
        self.dir = studio.output_root / self.id
        n = 1
        while self.dir.exists():  # two runs in the same second
            n += 1
            self.dir = studio.output_root / f"{self.id}-{n}"
        self.id = self.dir.name
        self.dir.mkdir(parents=True)
        self.ledger = Ledger()
        self.inputs: list[dict] = []
        self.outputs: list[str] = []
        self.git_revision = git_revision(studio.repo)
        self.git_dirty = git_dirty(studio.repo)
        self.sketch = None
        if sketch is not None and Path(sketch).is_file():
            self.sketch = str(sketch)
            shutil.copy2(sketch, self.dir / f"sketch{Path(sketch).suffix}")
        self.sources = self._snapshot_sources(sketch)

    def _snapshot_sources(self, sketch: Path | None) -> dict[str, str]:
        """Copy every .py file of the piece's folder (and the sketch's folder, if elsewhere)
        into <run>/sources/, so modules the sketch imports are kept with the run too; returns
        {path: sha256}."""
        folders = {self.studio.source_dir}
        if sketch is not None and Path(sketch).is_file():
            folders.add(Path(sketch).parent)
        hashes = {}
        for folder in sorted(folders):
            if not folder.is_dir():
                continue
            for src in sorted(folder.glob("*.py")):
                data = src.read_bytes()
                dest = self.dir / "sources" / src.name
                if dest.exists() and dest.read_bytes() != data:  # same name, another folder
                    dest = self.dir / "sources" / f"{folder.name}__{src.name}"
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(data)
                hashes[str(src)] = hashlib.sha256(data).hexdigest()
        return hashes

    # -- context manager
    def __enter__(self) -> Run:
        return self

    def __exit__(self, exc_type, exc, _tb) -> None:
        status = "failed" if exc_type else "ok"
        self.write(status=status, error=None if exc is None else repr(exc))
        latest = self.studio.output_root / "latest"
        try:  # outputs/art/<piece>/latest -> this run, so the newest render has a fixed path
            if latest.is_symlink() or latest.exists():
                latest.unlink()
            latest.symlink_to(self.dir.name, target_is_directory=True)
        except OSError:
            pass
        print(f"[studio] run {status}: {self.dir}")

    # -- recording
    def data(self, sample_id: str, **details) -> None:
        """Record an input (sample id plus wavelength, unit, size, run name, ...)."""
        self.inputs.append({"sample_id": sample_id, **details})

    def data_from(self, frame) -> None:
        """Record a ``sources.Frame`` as an input, with its provenance."""
        self.inputs.append(frame.provenance())

    def path(self, filename: str) -> Path:
        return self.dir / filename

    def note(self, text: str) -> None:
        """Append a timestamped note to this run's notes.md."""
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        with open(self.dir / "notes.md", "a", encoding="utf-8") as f:
            f.write(f"- {stamp}: {text}\n")

    def info(self) -> dict:
        return {
            "id": self.id, "piece": self.studio.piece, "name": self.name,
            "started": self.started.isoformat(), "seed": self.seed, "params": self.params,
            "git_revision": self.git_revision, "git_dirty": self.git_dirty,
            "sketch": self.sketch, "sources": self.sources,
        }

    def colophon(self, title: str = "", mode: str = "interpretive", statement: str = "",
                 **kwargs) -> Colophon:
        return Colophon(title=title or self.studio.piece, mode=mode, statement=statement,
                        data=list(self.inputs), ledger=self.ledger.to_list(), run=self.info(),
                        **kwargs)

    def _metadata(self, colophon: Colophon | None) -> dict:
        c = colophon or self.colophon()
        return {"Title": c.title, "Software": "solarsight.art", "Colophon": c.compact(),
                "Description": c.to_text()}

    def restamp(self, filename: str, colophon: Colophon) -> Path:
        """Rewrite the embedded colophon of a saved PNG or TIFF (e.g. after editing the
        statement) without re-rendering; pixels are untouched."""
        from solarsight.art.export import update_png_text, update_tiff_description

        path = self.path(filename)
        meta = self._metadata(colophon)
        if path.suffix.lower() == ".png":
            return update_png_text(path, meta)
        if path.suffix.lower() in (".tif", ".tiff"):
            return update_tiff_description(path, meta)
        raise ValueError(f"can't restamp {path.suffix} files")

    # -- saving
    def save_png(self, filename: str, image: np.ndarray, *, dpi: float = 300.0,
                 colophon: Colophon | None = None, **kwargs) -> Path:
        from solarsight.art.export import save_png

        out = save_png(self.path(filename), image, dpi=dpi, text=self._metadata(colophon),
                       seed=self.seed or 0, **kwargs)
        self.outputs.append(filename)
        return out

    def save_tiff16(self, filename: str, image: np.ndarray, *, dpi: float = 300.0,
                    colophon: Colophon | None = None, **kwargs) -> Path:
        from solarsight.art.export import save_tiff16

        out = save_tiff16(self.path(filename), image, dpi=dpi,
                          metadata=self._metadata(colophon), seed=self.seed or 0, **kwargs)
        self.outputs.append(filename)
        return out

    def write(self, status: str = "ok", error: str | None = None) -> Path:
        record = {**self.info(), "finished": datetime.now(UTC).isoformat(), "status": status,
                  "error": error, "inputs": self.inputs, "ledger": self.ledger.to_list(),
                  "outputs": self.outputs}
        path = self.dir / "run.json"
        atomic_write(path, json.dumps(record, indent=2, default=str).encode())
        return path


class Studio:
    """Runs and journal for one piece."""

    def __init__(self, piece: str, *, output_root: str | Path = "outputs/art",
                 source_root: str | Path = "art", repo: str | Path | None = None):
        self.piece = _slug(piece)
        self.output_root = Path(output_root) / self.piece
        self.source_dir = Path(source_root) / self.piece
        self.repo = repo

    def run(self, name: str = "run", *, params: dict | None = None, seed: int | None = None,
            sketch: str | Path | None = "auto") -> Run:
        """Start a run. ``sketch="auto"`` copies the calling file into the run directory."""
        if sketch == "auto":
            caller = inspect.stack()[1].filename
            sketch = caller if Path(caller).is_file() else None
        return Run(self, name, params or {}, seed, Path(sketch) if sketch else None)

    def journal(self, text: str, heading: str | None = None) -> Path:
        """Append an entry to ``art/<piece>/journal.md``."""
        self.source_dir.mkdir(parents=True, exist_ok=True)
        path = self.source_dir / "journal.md"
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"\n## {stamp}{' — ' + heading if heading else ''}\n\n{text.strip()}\n")
        return path

    def runs(self) -> list[dict]:
        """All recorded runs of this piece, oldest first."""
        records = []
        for p in sorted(self.output_root.glob("*/run.json")):
            if not p.parent.is_symlink():  # skip the "latest" link
                records.append(json.loads(p.read_text()))
        return records


def sweep(**grid) -> list[dict]:
    """Cartesian product of parameter lists: ``sweep(a=[1, 2], b=["x"])`` -> 2 dicts."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]
