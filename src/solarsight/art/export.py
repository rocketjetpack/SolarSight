"""Output at physical size: canvases, dithered quantisation, PNG and 16-bit TIFF with metadata.

- Sizes are physical (inches or centimetres) plus a resolution; pixels follow from them.
- ``quantize`` adds triangular dither before rounding. SolarSight's source data is an
  8-bit staircase, so any strong tone curve bands without it.
- ``save_png`` writes 8-bit RGB (or greyscale) with an sRGB ICC profile, the resolution,
  and text chunks (the colophon). Pillow cannot write 16-bit RGB PNG.
- ``save_tiff16`` writes 16-bit RGB with an sRGB ICC profile and the colophon as JSON in
  the ImageDescription tag. Use it for print masters.
- ``read_png_text`` / ``read_tiff_description`` read the metadata back.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MM_PER_INCH = 25.4


@dataclass(frozen=True)
class PrintSpec:
    """A physical output: size, resolution and margin."""

    width: float
    height: float
    unit: str = "in"  # "in" or "cm" or "mm"
    dpi: float = 300.0
    margin: float = 0.0  # same unit as width/height, on every side

    def _inches(self, value: float) -> float:
        return {"in": value, "cm": value / 2.54, "mm": value / MM_PER_INCH}[self.unit]

    @property
    def pixels(self) -> tuple[int, int]:
        """(width, height) in pixels."""
        return (round(self._inches(self.width) * self.dpi),
                round(self._inches(self.height) * self.dpi))

    @property
    def margin_px(self) -> int:
        return round(self._inches(self.margin) * self.dpi)

    @property
    def image_area_px(self) -> tuple[int, int]:
        w, h = self.pixels
        m = self.margin_px
        return (w - 2 * m, h - 2 * m)

    def describe(self) -> dict:
        return {"width": self.width, "height": self.height, "unit": self.unit, "dpi": self.dpi,
                "margin": self.margin, "pixels": list(self.pixels)}


def ppi_for(source_px: int, physical_inches: float) -> float:
    """Effective resolution if ``source_px`` pixels span ``physical_inches``."""
    return source_px / physical_inches


def to_rgb(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image, dtype=np.float32)
    if a.ndim == 2:
        return np.repeat(a[..., None], 3, axis=-1)
    if a.ndim == 3 and a.shape[-1] == 3:
        return a
    raise ValueError(f"expected (H, W) or (H, W, 3), got {a.shape}")


_INTERP = {"area": "INTER_AREA", "cubic": "INTER_CUBIC", "lanczos": "INTER_LANCZOS4",
           "nearest": "INTER_NEAREST", "linear": "INTER_LINEAR"}


@dataclass(frozen=True)
class Placement:
    """Where an image of ``source`` shape (H, W) lands on a canvas of ``canvas`` (H, W)."""

    x0: int
    y0: int
    width: int
    height: int
    scale: float  # canvas pixels per source pixel
    source: tuple[int, int]
    canvas: tuple[int, int]

    def embed(self, array: np.ndarray, fill=0, interpolation: str = "nearest") -> np.ndarray:
        """Resize a source-shaped array (e.g. ``frame.on_disk()``) onto the canvas, so masks
        line up with the placed image (``review.review_set(canvas, ..., mask=...)``)."""
        import cv2

        a = np.asarray(array)
        if a.shape[:2] != self.source:
            raise ValueError(f"array shape {a.shape[:2]} != placed source shape {self.source}")
        work = a.astype(np.float32) if a.dtype == bool else a
        resized = cv2.resize(work, (self.width, self.height),
                             interpolation=getattr(cv2, _INTERP[interpolation]))
        out = np.full(self.canvas + a.shape[2:], fill, dtype=resized.dtype)
        out[self.y0:self.y0 + self.height, self.x0:self.x0 + self.width] = resized
        return out > 0.5 if a.dtype == bool else out


def placement(source_shape: tuple[int, int], spec: PrintSpec,
              anchor: tuple[float, float] = (0.5, 0.5)) -> Placement:
    """Fit a (H, W) source inside the spec's margins, keeping aspect ratio.

    ``anchor`` positions it in the leftover space: (0.5, 0.5) centres; (0.5, 0.42) sits it a
    little above centre, where prints usually look centred (the optical centre).
    """
    sh, sw = source_shape[:2]
    W, H = spec.pixels
    aw, ah = spec.image_area_px
    scale = min(aw / sw, ah / sh)
    w, h = max(1, round(sw * scale)), max(1, round(sh * scale))
    m = spec.margin_px
    x0 = m + round(anchor[0] * (aw - w))
    y0 = m + round(anchor[1] * (ah - h))
    return Placement(x0, y0, w, h, scale, (sh, sw), (H, W))


def place(image: np.ndarray, spec: PrintSpec, background=(0.0, 0.0, 0.0),
          interpolation: str = "area", anchor: tuple[float, float] = (0.5, 0.5),
          return_placement: bool = False):
    """Fit ``image`` (float [0, 1]) inside the spec's margins on a background.

    Keeps the aspect ratio; ``anchor`` as in ``placement``. ``interpolation``: "area" (best
    for downsampling), "cubic" or "lanczos" (upsampling; can ring at hard edges),
    "nearest" (pixel-honest). With ``return_placement=True`` returns ``(canvas, placement)``
    so masks can follow the image (``placement.embed(frame.on_disk())``).
    """
    import cv2

    rgb = to_rgb(image)
    pl = placement(rgb.shape[:2], spec, anchor)
    flags = getattr(cv2, _INTERP[interpolation])
    size = (pl.width, pl.height)
    resized = cv2.resize(rgb, size, interpolation=flags) if size != rgb.shape[1::-1] else rgb
    canvas = np.empty(pl.canvas + (3,), dtype=np.float32)
    canvas[:] = np.asarray(background, dtype=np.float32)
    canvas[pl.y0:pl.y0 + pl.height, pl.x0:pl.x0 + pl.width] = np.clip(resized, 0, 1)
    return (canvas, pl) if return_placement else canvas


def quantize(x01: np.ndarray, bits: int = 8, dither: bool = True, seed: int = 0,
             noise: str = "tpdf") -> np.ndarray:
    """[0, 1] float -> uint8 (bits=8) or uint16 (bits=16), dithered. NaN maps to 0.

    ``noise="tpdf"`` (default): triangular dither, two uniform draws, rounded (float64).
    ``noise="rpdf"``: one uniform draw in [0, 1), then floor (float32, ~3x faster on 4K
    frames): the film renders' per-frame grain (``seed`` = frame number, so it moves).
    """
    if bits not in (8, 16):
        raise ValueError("bits must be 8 or 16")
    if noise not in ("tpdf", "rpdf"):
        raise ValueError("noise must be 'tpdf' or 'rpdf'")
    top = (1 << bits) - 1
    dtype = np.uint8 if bits == 8 else np.uint16
    rpdf = dither and noise == "rpdf"
    x = np.array(x01, dtype=np.float32 if rpdf else np.float64)  # a copy, worked in place
    np.fmax(x, 0, out=x)  # fmax/fmin: NaN -> 0, +-inf -> 1 / 0
    np.fmin(x, 1, out=x)
    x *= top
    rng = np.random.default_rng(seed)
    if rpdf:
        x += rng.random(x.shape, dtype=np.float32)
        np.floor(x, out=x)
        np.minimum(x, top, out=x)  # top + (1 - 2**-24) rounds to top + 1 in float32
    else:
        if dither:
            x += rng.random(x.shape)
            x -= rng.random(x.shape)
        np.rint(x, out=x)
        np.clip(x, 0, top, out=x)
    return x.astype(dtype)


def srgb_icc() -> bytes:
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _jsonable(meta: dict) -> dict[str, str]:
    return {k: v if isinstance(v, str) else json.dumps(v, default=str) for k, v in meta.items()}


def save_png(path: str | Path, image: np.ndarray, *, dpi: float = 300.0,
             text: dict | None = None, dither: bool = True, seed: int = 0) -> Path:
    """8-bit PNG with an sRGB profile, resolution and text chunks.

    ``image`` is float [0, 1] (H, W) or (H, W, 3), or already uint8. Non-string text
    values are stored as JSON. PNG stores resolution as integer pixels per metre, so 300 dpi
    reads back as 299.9994; the TIFF master stores it exactly.
    """
    from PIL import Image, PngImagePlugin

    path = Path(path)
    a = np.asarray(image)
    data = a if a.dtype == np.uint8 else quantize(a, 8, dither=dither, seed=seed)
    mode = "L" if data.ndim == 2 else "RGB"
    info = PngImagePlugin.PngInfo()
    for key, value in _jsonable(text or {}).items():
        info.add_itxt(key, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data, mode=mode).save(path, pnginfo=info, dpi=(dpi, dpi),
                                          icc_profile=srgb_icc())
    return path


def update_png_text(path: str | Path, text: dict) -> Path:
    """Replace a PNG's text chunks (e.g. an edited colophon) without touching its pixels."""
    from PIL import Image, PngImagePlugin

    path = Path(path)
    with Image.open(path) as im:
        im.load()
        info = PngImagePlugin.PngInfo()
        for key, value in _jsonable(text).items():
            info.add_itxt(key, value)
        kwargs = {"pnginfo": info, "icc_profile": im.info.get("icc_profile")}
        if "dpi" in im.info:
            kwargs["dpi"] = im.info["dpi"]
        im.save(path, **kwargs)
    return path


def read_png_text(path: str | Path) -> dict[str, str]:
    from PIL import Image

    with Image.open(path) as im:
        return dict(getattr(im, "text", {}))


def save_tiff16(path: str | Path, image: np.ndarray, *, dpi: float = 300.0,
                metadata: dict | None = None, dither: bool = True, seed: int = 0) -> Path:
    """16-bit RGB TIFF (print master) with an sRGB profile; ``metadata`` stored as JSON."""
    import tifffile

    path = Path(path)
    data = quantize(to_rgb(image), 16, dither=dither, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        path, data, photometric="rgb", compression="zlib",
        resolution=(dpi, dpi), resolutionunit="INCH", iccprofile=srgb_icc(),
        description=json.dumps(metadata or {}, default=str), metadata=None,
    )
    return path


def update_tiff_description(path: str | Path, metadata: dict) -> Path:
    """Replace a TIFF's ImageDescription (the colophon JSON) in place; pixels untouched."""
    import tifffile

    tifffile.tiffcomment(path, comment=json.dumps(metadata, default=str))
    return Path(path)


def read_tiff_description(path: str | Path) -> dict:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        return json.loads(tif.pages[0].description or "{}")
