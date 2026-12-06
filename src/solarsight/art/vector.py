"""Vector line art for pen plotters: pages in millimetres, hatching, layers, plain SVG.

Requires the ``art`` extra for hatching and clipping (shapely). Path optimisation is
native (``optimize``); ``vpype_stat`` runs vpype in its own environment via ``uvx`` as an
independent check.

The SVG is deliberately plain so home-built G-code generators can read it:

- size in millimetres (``width="215.9mm"``) with a matching viewBox, so 1 user unit = 1 mm
- only ``<path>`` elements with absolute ``M``/``L`` commands (optionally ``Z``)
- no transforms, no fills, no CSS; ``stroke`` and ``stroke-width`` attributes only
- one top-level ``<g>`` per pen, marked as an Inkscape layer (vpype reads these as layers)
- the colophon as JSON in ``<metadata>``

Check these against the plotter's generator before the first real plot.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

Polyline = np.ndarray  # (N, 2) points in mm, x right, y down


@dataclass(frozen=True)
class Page:
    width: float  # mm
    height: float  # mm
    margin: float = 12.7  # mm, every side

    @property
    def drawable(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) of the area inside the margins, in mm."""
        m = self.margin
        return (m, m, self.width - m, self.height - m)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.width / 2, self.height / 2)


LETTER = Page(215.9, 279.4, 12.7)


def disk_to_page(page: Page, radius_mm: float | None = None,
                 centre: tuple[float, float] | None = None) -> np.ndarray:
    """2x3 affine: disk-normalised (x, y) in solar radii -> page mm.

    Default radius fills the drawable area's shorter side, leaving room for features out
    to ~1.15 R_sun (AR polygons can extend past the limb).
    """
    x0, y0, x1, y1 = page.drawable
    if radius_mm is None:
        radius_mm = min(x1 - x0, y1 - y0) / 2 / 1.15
    cx, cy = centre if centre is not None else page.centre
    return np.array([[radius_mm, 0.0, cx], [0.0, radius_mm, cy]])


def fit_to_page(page: Page, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """2x3 affine mapping source bounds (x0, y0, x1, y1) into the drawable area, centred,
    keeping the aspect ratio. Use for pixel coordinates (x = column, y = row)."""
    sx0, sy0, sx1, sy1 = bounds
    x0, y0, x1, y1 = page.drawable
    s = min((x1 - x0) / (sx1 - sx0), (y1 - y0) / (sy1 - sy0))
    ox = x0 + ((x1 - x0) - s * (sx1 - sx0)) / 2 - s * sx0
    oy = y0 + ((y1 - y0) - s * (sy1 - sy0)) / 2 - s * sy0
    return np.array([[s, 0.0, ox], [0.0, s, oy]])


def transform(affine: np.ndarray, points) -> Polyline:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return p @ affine[:, :2].T + affine[:, 2]


def contour_to_xy(contour: np.ndarray) -> np.ndarray:
    """skimage.measure.find_contours output (row, col) -> (x, y) = (col, row)."""
    return np.asarray(contour)[:, ::-1]


def close(poly) -> Polyline:
    p = np.asarray(poly, dtype=np.float64)
    return p if np.allclose(p[0], p[-1]) else np.vstack([p, p[:1]])


def hatch(polygon, spacing: float, angle: float = 45.0) -> list[Polyline]:
    """Parallel lines ``spacing`` mm apart at ``angle`` degrees, clipped to ``polygon``.

    ``polygon`` is an (N, 2) array or a shapely (Multi)Polygon (holes respected).
    Lines alternate direction (boustrophedon) to cut pen travel.
    """
    from shapely import affinity
    from shapely.geometry import LineString, MultiLineString, Polygon

    shape = polygon if hasattr(polygon, "geom_type") else Polygon(np.asarray(polygon))
    if not shape.is_valid:
        shape = shape.buffer(0)
    if shape.is_empty or spacing <= 0:
        return []
    c = shape.centroid
    rotated = affinity.rotate(shape, -angle, origin=c)
    x0, y0, x1, y1 = rotated.bounds
    lines = []
    for k, y in enumerate(np.arange(y0 + spacing / 2, y1, spacing)):
        seg = LineString([(x0 - 1, y), (x1 + 1, y)]).intersection(rotated)
        if seg.is_empty:
            continue
        parts = seg.geoms if isinstance(seg, MultiLineString) else [seg]
        parts = [p for p in parts if p.geom_type == "LineString" and p.length > 0]
        parts.sort(key=lambda p: p.bounds[0], reverse=bool(k % 2))
        for part in parts:
            coords = np.asarray(affinity.rotate(part, angle, origin=c).coords)
            lines.append(coords[::-1] if k % 2 else coords)
    return lines


def clip(polylines: Iterable[Polyline], region, keep: str = "inside") -> list[Polyline]:
    """Clip polylines to (``keep="inside"``) or away from (``"outside"``) a region."""
    from shapely.geometry import LineString, Polygon

    shape = region if hasattr(region, "geom_type") else Polygon(np.asarray(region))
    out = []
    for pl in polylines:
        if len(pl) < 2:
            continue
        line = LineString(pl)
        piece = line.intersection(shape) if keep == "inside" else line.difference(shape)
        geoms = getattr(piece, "geoms", [piece])
        out += [np.asarray(g.coords) for g in geoms
                if g.geom_type == "LineString" and len(g.coords) >= 2]
    return out


def simplify(polyline: Polyline, tolerance: float) -> Polyline:
    from shapely.geometry import LineString

    return np.asarray(LineString(polyline).simplify(tolerance, preserve_topology=False).coords)


@dataclass
class Layer:
    name: str
    stroke: str = "#000000"
    width: float = 0.3  # mm, the pen's line width (for preview only)
    paths: list[Polyline] = field(default_factory=list)


class Drawing:
    """Polylines in mm, grouped into pen layers, written as plotter-friendly SVG."""

    def __init__(self, page: Page = LETTER):
        self.page = page
        self.layers: dict[str, Layer] = {}

    def layer(self, name: str, stroke: str = "#000000", width: float = 0.3) -> Layer:
        if name not in self.layers:
            self.layers[name] = Layer(name, stroke, width)
        return self.layers[name]

    def add(self, polyline, layer: str = "pen1", closed: bool = False) -> None:
        p = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
        if len(p) < 2:
            return
        self.layer(layer).paths.append(close(p) if closed else p)

    def extend(self, polylines: Iterable, layer: str = "pen1", closed: bool = False) -> None:
        for p in polylines:
            self.add(p, layer, closed)

    def clip_to_page(self) -> int:
        """Clip every path to the drawable area; returns how many paths changed."""
        x0, y0, x1, y1 = self.page.drawable
        box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        changed = 0
        for lay in self.layers.values():
            new = clip(lay.paths, box)
            changed += int(len(new) != len(lay.paths))
            lay.paths = new
        return changed

    def stats(self, draw_speed: float = 40.0, travel_speed: float = 80.0,
              pen_time: float = 0.3) -> dict:
        """Per-layer path count, drawn length, pen-up travel (in current order) and an
        estimated plot time in minutes. Speeds in mm/s; ``pen_time`` seconds per lift+drop."""
        out = {}
        for name, lay in self.layers.items():
            drawn = sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in lay.paths)
            travel, pos = 0.0, np.zeros(2)
            for p in lay.paths:
                travel += float(np.linalg.norm(p[0] - pos))
                pos = p[-1]
            minutes = (drawn / draw_speed + travel / travel_speed + pen_time * len(lay.paths)) / 60
            out[name] = {"paths": len(lay.paths), "drawn_mm": round(drawn, 1),
                         "travel_mm": round(travel, 1), "minutes": round(minutes, 1)}
        return out

    def svg(self, metadata: dict | None = None, precision: int = 3) -> str:
        w, h = self.page.width, self.page.height
        fmt = f"{{:.{precision}f}}"
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
            f'width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">',
        ]
        if metadata:
            lines.append(f"<metadata>{escape(json.dumps(metadata, default=str))}</metadata>")
        for i, lay in enumerate(self.layers.values(), start=1):
            lines.append(f'<g id="layer{i}" inkscape:groupmode="layer" '
                         f'inkscape:label="{i} {escape(lay.name)}">')
            for p in lay.paths:
                pts = " L ".join(f"{fmt.format(x)} {fmt.format(y)}" for x, y in p)
                lines.append(f'<path d="M {pts}" fill="none" stroke="{lay.stroke}" '
                             f'stroke-width="{lay.width}"/>')
            lines.append("</g>")
        lines.append("</svg>")
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path, metadata: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg(metadata), encoding="utf-8")
        return path


def read_svg_metadata(path: str | Path) -> dict:
    from xml.sax.saxutils import unescape

    m = re.search(r"<metadata>(.*?)</metadata>", Path(path).read_text(encoding="utf-8"), re.S)
    return json.loads(unescape(m.group(1))) if m else {}


def _reloop(path: Polyline, pos: np.ndarray) -> Polyline:
    """For a closed path, start at the vertex nearest ``pos``."""
    if len(path) < 4 or not np.allclose(path[0], path[-1]):
        return path
    ring = path[:-1]
    k = int(np.argmin(np.linalg.norm(ring - pos, axis=1)))
    ring = np.vstack([ring[k:], ring[:k]])
    return np.vstack([ring, ring[:1]])


def optimize_paths(paths: Sequence[Polyline], merge_tolerance: float = 0.1,
                   start: tuple[float, float] = (0.0, 0.0)) -> list[Polyline]:
    """Reorder paths to cut pen-up travel (greedy nearest neighbour, paths may be reversed,
    closed paths restart at their nearest vertex) and join consecutive paths whose ends
    are within ``merge_tolerance`` mm, so the pen stays down."""
    paths = [np.asarray(q, dtype=np.float64) for q in paths if len(q) >= 2]
    if not paths:
        return []
    starts = np.array([q[0] for q in paths])
    ends = np.array([q[-1] for q in paths])
    closed = np.array([len(q) >= 4 and np.allclose(q[0], q[-1]) for q in paths])
    used = np.zeros(len(paths), dtype=bool)
    pos = np.asarray(start, dtype=np.float64)
    out: list[Polyline] = []
    current: Polyline | None = None
    # A closed path can be entered at any vertex: the unused closed paths' vertices sit in
    # one array, so each one's nearest vertex is a single reduction (rebuilt as paths get used).
    pool = np.flatnonzero(closed)

    def gather(idx):
        verts = np.concatenate([paths[i] for i in idx]) if len(idx) else np.zeros((0, 2))
        return verts, np.cumsum([0] + [len(paths[i]) for i in idx[:-1]])

    verts, offsets = gather(pool)
    for _ in range(len(paths)):
        d_start = np.linalg.norm(starts - pos, axis=1)
        d_end = np.linalg.norm(ends - pos, axis=1)
        if len(pool):
            unused = pool[~used[pool]]
            if 2 * len(unused) < len(pool):
                pool, (verts, offsets) = unused, gather(unused)
            if len(pool):
                near = np.minimum.reduceat(np.linalg.norm(verts - pos, axis=1), offsets)
                d_start[pool] = near
                d_end[pool] = near
        d = np.where(used, np.inf, np.minimum(d_start, d_end))
        i = int(np.argmin(d))
        used[i] = True
        q = paths[i]
        if closed[i]:
            q = _reloop(q, pos)
        elif d_end[i] < d_start[i]:
            q = q[::-1]
        if current is not None and np.linalg.norm(current[-1] - q[0]) <= merge_tolerance:
            current = np.vstack([current, q[1:]])
        else:
            if current is not None:
                out.append(current)
            current = q
        pos = current[-1]
    out.append(current)
    return out


def optimize(drawing: Drawing, merge_tolerance: float = 0.1,
             simplify_tolerance: float | None = 0.02) -> dict:
    """Optimise every layer in place (simplify, then sort and merge); returns stats
    ``{"before": ..., "after": ...}``. Layers are plotted in order, each from the
    origin. Output stays plain mm paths (vpype's writer would switch to px units and
    <line>/<polyline> elements, which simple G-code generators may not read)."""
    before = drawing.stats()
    for lay in drawing.layers.values():
        paths = lay.paths
        if simplify_tolerance:
            paths = [simplify(q, simplify_tolerance) for q in paths]
        lay.paths = optimize_paths(paths, merge_tolerance)
    return {"before": before, "after": drawing.stats()}


VPYPE = ["uvx", "--from", "vpype==1.15.0", "vpype"]


def vpype_stat(path: str | Path) -> str:
    """vpype's own statistics for an SVG (layers, lengths, pen-up distance)."""
    out = subprocess.run([*VPYPE, "read", str(path), "stat"], check=True,
                         capture_output=True, text=True)
    return out.stdout


def proof_pdf(svg: str | Path, pdf: str | Path | None = None) -> Path:
    """Physical-size PDF proof via Inkscape (installed on this workstation)."""
    svg = Path(svg)
    pdf = Path(pdf) if pdf else svg.with_suffix(".pdf")
    subprocess.run(["inkscape", str(svg), "--export-type=pdf", f"--export-filename={pdf}"],
                   check=True, capture_output=True)
    return pdf


def to_raster_preview(drawing: Drawing, dpi: float = 150, paper: str = "#f4efe4") -> np.ndarray:
    """Quick anti-aliased raster preview (float RGB) for review sets, without Inkscape."""
    import cv2

    from solarsight.art.color import hex_to_rgb

    w = round(drawing.page.width / 25.4 * dpi)
    h = round(drawing.page.height / 25.4 * dpi)
    img = np.ones((h, w, 3), np.float32) * hex_to_rgb(paper).astype(np.float32)
    s = dpi / 25.4
    for lay in drawing.layers.values():
        color = tuple(float(c) for c in hex_to_rgb(lay.stroke))
        thick = max(1, round(lay.width * s))
        pts = [np.round(p * s * 16).astype(np.int32) for p in lay.paths]
        cv2.polylines(img, pts, isClosed=False, color=color, thickness=thick,
                      lineType=cv2.LINE_AA, shift=4)
    return img


def polylines(seq: Sequence) -> list[Polyline]:
    return [np.asarray(p, dtype=np.float64) for p in seq]
