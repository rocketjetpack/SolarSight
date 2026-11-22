"""Make renders reviewable by the agent: contact sheets and multi-scale review sets.

The Read tool shows large images downsampled (a 4096 px render arrives at roughly a third
of its size), so fine detail, banding, halos and grain are invisible at full frame. A
review set holds:

- ``thumb.png``  ~256 px: does the composition hold at a glance? (the squint test)
- ``full.png``   <= 1400 px: the whole image as it reads across a room
- ``crop_*.png`` 1:1 pixel crops at the brightest, darkest-with-detail and most detailed
                 regions (plus the centre): where banding, clipping and halos show up
- ``review.json`` the crop coordinates

Read every file of the set before describing how a render looks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MAX_SHEET = 1500


def _to_uint8(image) -> np.ndarray:
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return np.asarray(im.convert("RGB"))
    a = np.asarray(image)
    if a.dtype != np.uint8:
        a = np.rint(np.clip(np.nan_to_num(a.astype(np.float64)), 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    return a


def _fit(img: Image.Image, max_side: int, max_height: int | None = None,
         upscale: bool = False) -> Image.Image:
    """Resize to fit inside max_side x (max_height or max_side), keeping the aspect ratio."""
    box_h = max_side if max_height is None else max_height
    scale = min(max_side / img.width, box_h / img.height)
    if scale >= 1 and not upscale:
        return img
    return img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                      Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.NEAREST)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def contact_sheet(
    images: list, labels: list[str] | None = None, *, columns: int | None = None,
    max_width: int = MAX_SHEET, background=(24, 24, 24), label_color=(220, 220, 220),
    gap: int = 8,
) -> Image.Image:
    """Tile images (arrays in [0, 1] or uint8, or paths) left to right, top to bottom.

    Each tile gets its label underneath (e.g. the parameters that differ). The sheet is at
    most ``max_width`` wide so the Read tool shows it close to full size.
    """
    if not images:
        raise ValueError("no images")
    labels = labels or [""] * len(images)
    if len(labels) != len(images):
        raise ValueError("one label per image")
    n = len(images)
    columns = columns or int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / columns))
    arrays = [_to_uint8(image) for image in images]
    tile = (max_width - gap * (columns + 1)) // columns
    # Cells follow the tallest aspect ratio, so wide renders aren't letterboxed into squares.
    cell_h = max(1, round(tile * max(a.shape[0] / a.shape[1] for a in arrays)))
    label_h = 18 if any(labels) else 0
    font = _font(12)
    sheet = Image.new("RGB", (max_width, rows * (cell_h + label_h + gap) + gap), background)
    draw = ImageDraw.Draw(sheet)
    for i, (array, label) in enumerate(zip(arrays, labels, strict=True)):
        r, c = divmod(i, columns)
        img = _fit(Image.fromarray(array), tile, cell_h, upscale=True)
        x = gap + c * (tile + gap) + (tile - img.width) // 2
        y = gap + r * (cell_h + label_h + gap) + (cell_h - img.height) // 2
        sheet.paste(img, (x, y))
        if label:
            draw.text((gap + c * (tile + gap), gap + r * (cell_h + label_h + gap) + cell_h + 2),
                      label[:80], fill=label_color, font=font)
    return sheet


def side_by_side(left, right, labels: tuple[str, str] = ("", ""),
                 max_width: int = MAX_SHEET) -> Image.Image:
    """Two images at equal height, e.g. a render next to a reference work or the prior version."""
    return contact_sheet([left, right], list(labels), columns=2, max_width=max_width)


def _windows(lum: np.ndarray, size: int) -> list[tuple[int, int, float, float, float]]:
    """Candidate crop windows on a half-overlapping grid: (y, x, mean, detail, spread)."""
    h, w = lum.shape
    gy, gx = np.gradient(lum)
    grad = np.hypot(gx, gy)
    step = max(1, size // 2)
    out = []
    for y in range(0, max(1, h - size + 1), step):
        for x in range(0, max(1, w - size + 1), step):
            win = lum[y:y + size, x:x + size]
            out.append((y, x, float(win.mean()), float(grad[y:y + size, x:x + size].mean()),
                        float(win.std())))
    return out


def _overlaps(a, b, size) -> bool:
    return abs(a[0] - b[0]) < size and abs(a[1] - b[1]) < size


def _pick(lum: np.ndarray, crop: int, mask: np.ndarray | None) -> dict[str, tuple]:
    """Non-overlapping bright / dark / detail / centre windows of side ``crop``."""
    h, w = lum.shape
    windows = _windows(lum, crop)
    if mask is not None:
        inside = [c for c in windows if mask[c[0]:c[0] + crop, c[1]:c[1] + crop].mean() >= 0.75]
        windows = inside or windows
    detail_floor = np.percentile([win[3] for win in windows], 40)
    picks: dict[str, tuple] = {}

    def take(name, candidates, key, reverse):
        for cand in sorted(candidates, key=key, reverse=reverse):
            if all(not _overlaps(cand, p, crop) for p in picks.values()):
                picks[name] = cand
                return

    take("bright", windows, key=lambda c: c[2], reverse=True)
    take("dark", [c for c in windows if c[3] >= detail_floor] or windows,
         key=lambda c: c[2], reverse=False)
    take("detail", windows, key=lambda c: c[3], reverse=True)
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        target = (ys.mean() - crop / 2, xs.mean() - crop / 2)
    else:
        target = ((h - crop) / 2, (w - crop) / 2)
    take("centre", windows, key=lambda c: (c[0] - target[0]) ** 2 + (c[1] - target[1]) ** 2,
         reverse=False)
    return picks


def default_crop(h: int, w: int) -> int:
    """A quarter of the short side, as a multiple of 32, between 128 and 512 px."""
    return int(np.clip(min(h, w) // 4 // 32 * 32, 128, 512))


def review_set(image, out_dir: str | Path, *, crop: int | None = None, thumb: int = 256,
               full: int = 1400, mask: np.ndarray | None = None,
               crops: str | Path | dict | None = None) -> list[Path]:
    """Write thumb, full and 1:1 crops of ``image`` into ``out_dir``; return the paths.

    Crops: ``bright`` (highest mean), ``dark`` (lowest mean among windows that still have
    detail, so not empty background), ``detail`` (highest gradient energy), ``centre``
    (nearest the mask's centroid, or the image centre). Picks don't overlap; one that can't
    fit is skipped. ``mask`` (bool, image-sized) restricts crops to windows at least 75%
    inside it: pass the disk (``frame.on_disk()``, or ``placement.embed(...)`` for a placed
    print) so the dark crop lands in a coronal hole rather than the off-limb floor.

    ``crop`` is the window side in pixels. By default it is a quarter of the short side
    (128-512 px), shrunk until at least three crops fit; an explicit value is used as is.

    ``crops`` reuses the windows of an earlier review (its ``review.json`` path or dict), so
    iterations can be compared at 1:1 like for like (``side_by_side`` matching crop files).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = _to_uint8(image)
    h, w = rgb.shape[:2]
    pil = Image.fromarray(rgb)
    paths = []
    for name, side in (("thumb", thumb), ("full", full)):
        p = out_dir / f"{name}.png"
        _fit(pil, side).save(p)
        paths.append(p)

    if crops is not None:
        previous = json.loads(Path(crops).read_text()) if not isinstance(crops, dict) else crops
        if previous.get("image_size") != [w, h]:
            raise ValueError(f"earlier review was of a {previous.get('image_size')} image, "
                             f"this one is {[w, h]}")
        size = int(previous["crop"])
        index = {"image_size": [w, h], "crop": size, "crops": {}, "reused_from": str(crops)
                 if not isinstance(crops, dict) else "dict"}
        for name, c in previous["crops"].items():
            p = out_dir / f"crop_{name}.png"
            pil.crop((c["x"], c["y"], c["x"] + size, c["y"] + size)).save(p)
            paths.append(p)
            index["crops"][name] = {"x": c["x"], "y": c["y"], "file": p.name}
        (out_dir / "review.json").write_text(json.dumps(index, indent=2))
        return paths

    m = None
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (h, w):
            raise ValueError(f"mask shape {m.shape} != image shape {(h, w)}")
    lum = rgb.astype(np.float64).mean(axis=-1) / 255.0
    adaptive = crop is None
    size = min(default_crop(h, w) if adaptive else int(crop), h, w)
    picks = _pick(lum, size, m)
    while adaptive and len(picks) < 3 and size > 128:
        size = max(128, int(size * 0.75) // 32 * 32)
        picks = _pick(lum, size, m)

    index = {"image_size": [w, h], "crop": size, "crops": {}}
    for name, (y, x, *_rest) in picks.items():
        p = out_dir / f"crop_{name}.png"
        pil.crop((x, y, x + size, y + size)).save(p)
        paths.append(p)
        index["crops"][name] = {"x": int(x), "y": int(y), "file": p.name}
    (out_dir / "review.json").write_text(json.dumps(index, indent=2))
    return paths
