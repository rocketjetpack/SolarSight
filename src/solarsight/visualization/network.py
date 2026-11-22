"""U-shaped Graphviz diagram of the segmentation network.

Rows are spatial resolutions (full size at the top, the 1/32 bottleneck at the
bottom). The encoder descends the left column, the decoder climbs the right, and
each skip connection runs straight across between stages at the same resolution.
Shapes, channel counts, block counts and parameter counts come from the model
itself, built and traced on the `meta` device so no memory is allocated.

Rendering to a file needs the Graphviz `dot`/`neato` binaries on PATH; building
the graph (and its DOT source) does not.
"""

from dataclasses import dataclass, field, replace
from html import escape
from pathlib import Path

import graphviz
import torch
import yaml

from solarsight.models.unet import build_model

EUV_WAVELENGTHS = (94, 131, 171, 193, 211, 304, 335)
DEFAULT_FEATURES = ("coronal_hole", "active_region")

# Layout in inches (Graphviz neato pins nodes at pos="x,y!"; y grows upwards).
ROW = 1.05
ENCODER_X, DECODER_X = 2.6, 9.4
NODE_W, NODE_H = 2.5, 0.76
LABEL_X = 0.35

FONT = "Helvetica,Arial,sans-serif"
INK, MUTED, RULE = "#1f2328", "#59636e", "#d0d7de"
ENCODER = {"fill": "#ddf4ff", "line": "#0969da"}
DECODER = {"fill": "#fff1e5", "line": "#bc4c00"}
NEUTRAL = {"fill": "#f6f8fa", "line": "#59636e"}
SKIP = "#1a7f37"


@dataclass
class Stage:
    name: str
    detail: str
    channels: int
    size: int


@dataclass
class UnetSummary:
    title: str
    subtitle: str
    input: Stage
    encoder: list[Stage]  # shallow to deep; the last is the bottleneck
    decoder: list[Stage]  # deep to shallow
    output: Stage
    skips: dict[int, int] = field(default_factory=dict)  # decoder index -> skip channels
    encoder_note: str = ""
    decoder_note: str = ""


def model_config_from(path: str | Path) -> tuple[dict, dict | None]:
    """Model settings and (if present) data settings from a run dir or a config file.

    A run's config.yaml nests `model:` and `data:`; configs/model_unet.yaml is the
    model section alone, so data settings come back as None.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "model" in config:
        return config["model"], config.get("data")
    return config, None


def _millions(n: int) -> str:
    return f"{n / 1e6:.1f} M"


def _encoder_details(encoder: torch.nn.Module) -> list[str]:
    """What each encoder stage does, for smp's ResNet encoders; generic otherwise."""
    if type(encoder).__name__ != "ResNetEncoder":
        return [f"stage {i}, stride 2" for i in range(1, 6)]
    stem = "conv 7×7 stride 2 · BN · ReLU"
    stages = []
    for i in range(1, 5):
        layer = getattr(encoder, f"layer{i}")
        blocks = f"{len(layer)} × {type(layer[0]).__name__}"
        stages.append(f"maxpool ÷2 · {blocks}" if i == 1 else f"{blocks}, stride 2")
    return [stem, *stages]


def _input_detail(in_channels: int, data: dict) -> str:
    geometry = int(data.get("geometry_channel", True))
    availability = data.get("availability_planes", True)
    euv = (in_channels - geometry) // (2 if availability else 1)
    parts = [f"{euv} EUV"] + (["μ"] if geometry else []) + (
        [f"{euv} availability"] if availability else []
    )
    detail = " · ".join(parts)
    used = data.get("use_wavelengths")
    if used:
        detail += f"<BR/>using {', '.join(map(str, used))} Å; others zeroed"
    return detail


def describe_unet(model_config: dict, image_size: int = 512, data: dict | None = None,
                  name: str | None = None) -> UnetSummary:
    """Trace the model described by `model_config` into stages for the diagram.

    `data` (a run's `data:` section) names the input channels and output classes;
    without it, the DataConfig defaults are assumed. Weights are never loaded.
    """
    if model_config.get("architecture", "unet") != "unet":
        raise ValueError(f"Unsupported architecture {model_config['architecture']!r}")
    data = data or {}
    in_ch, classes = model_config["in_channels"], model_config["classes"]
    with torch.device("meta"):
        model = build_model(in_channels=in_ch, classes=classes,
                            encoder_name=model_config["encoder_name"], encoder_weights=None)
    model.eval()

    decoder_shapes: list[tuple[int, int]] = []
    hooks = [block.register_forward_hook(
        lambda _m, _i, out: decoder_shapes.append((out.shape[1], out.shape[-1])))
        for block in model.decoder.blocks]
    with torch.no_grad():
        x = torch.zeros(1, in_ch, image_size, image_size, device="meta")
        features = model.encoder(x)
        out = model(x)
    for hook in hooks:
        hook.remove()

    # features[0] is the input itself; features[1:] are the encoder stages.
    encoder_shapes = [(f.shape[1], f.shape[-1]) for f in features[1:]]
    details = _encoder_details(model.encoder)
    stage_names = (["stem", *(f"layer{i}" for i in range(1, len(encoder_shapes)))]
                   if type(model.encoder).__name__ == "ResNetEncoder"
                   else [f"stage {i}" for i in range(1, len(encoder_shapes) + 1)])
    encoder = [Stage(n, d, c, s)
               for n, d, (c, s) in zip(stage_names, details, encoder_shapes, strict=True)]

    # smp's U-Net decoder: block i takes the previous output plus the encoder feature
    # at the same resolution, if there is one (the input itself is never a skip).
    by_size = {s: c for c, s in encoder_shapes[:-1]}
    decoder, skips = [], {}
    for i, (c, s) in enumerate(decoder_shapes):
        skip = by_size.get(s)
        if skip is not None:
            skips[i] = skip
            detail = "upsample ×2 · concat skip · 2 × conv 3×3"
        else:
            detail = "upsample ×2 · 2 × conv 3×3"
        decoder.append(Stage(f"decoder block {i + 1}", detail, c, s))

    features_named = data.get("features") or list(DEFAULT_FEATURES)[:classes]
    output = Stage("segmentation head", "conv 3×3 → logits<BR/>"
                   + escape(", ".join(features_named)), out.shape[1], out.shape[-1])
    input_stage = Stage("input", _input_detail(in_ch, data), in_ch, image_size)

    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_dec = sum(p.numel() for p in model.decoder.parameters())
    n_head = sum(p.numel() for p in model.segmentation_head.parameters())
    weights = model_config.get("encoder_weights")
    encoder_label = model_config["encoder_name"].replace("resnet", "ResNet-")
    title = f"U-Net with {encoder_label} encoder" + (f" · {name}" if name else "")
    subtitle = (f"{in_ch} channels in → {classes} logit map{'s' * (classes != 1)} out · "
                f"{image_size} × {image_size} · {_millions(n_enc + n_dec + n_head)} parameters")
    return UnetSummary(
        title=title, subtitle=subtitle, input=input_stage, encoder=encoder,
        decoder=decoder, output=output, skips=skips,
        encoder_note=f"{_millions(n_enc)} params · "
                     + ({"imagenet": "ImageNet"}.get(weights, weights) + " init"
                        if weights else "from scratch"),
        decoder_note=f"{_millions(n_dec + n_head)} params · trained from scratch",
    )


TABLE_W = int(NODE_W * 72) - 14  # points available inside a node
CHANNEL_W = 52


def _stage_label(stage: Stage, emphasis: str, max_channels: int) -> str:
    """Name and channel count, what the stage does, and a bar whose length is the
    channel count (relative to the widest stage), so depth reads at a glance."""
    track = TABLE_W - 6
    bar = max(3, round(track * stage.channels / max_channels))
    rest = max(1, track - bar)  # empty cell after the bar keeps it left-aligned
    return (
        f'<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="1" WIDTH="{TABLE_W}">'
        f'<TR><TD ALIGN="LEFT" WIDTH="{TABLE_W - CHANNEL_W}"><B>{escape(stage.name)}</B></TD>'
        f'<TD ALIGN="RIGHT" WIDTH="{CHANNEL_W}"><FONT COLOR="{emphasis}"><B>{stage.channels} ch'
        "</B></FONT></TD></TR>"
        f'<TR><TD ALIGN="LEFT" BALIGN="LEFT" COLSPAN="2"><FONT POINT-SIZE="9" COLOR="{MUTED}">'
        f"{stage.detail}</FONT></TD></TR>"
        '<TR><TD COLSPAN="2" ALIGN="LEFT" CELLPADDING="0" HEIGHT="7" VALIGN="BOTTOM">'
        '<TABLE BORDER="0" CELLSPACING="0" CELLPADDING="0"><TR>'
        f'<TD FIXEDSIZE="TRUE" WIDTH="{bar}" HEIGHT="4" BGCOLOR="{emphasis}"></TD>'
        f'<TD FIXEDSIZE="TRUE" WIDTH="{rest}" HEIGHT="4"></TD>'
        "</TR></TABLE></TD></TR></TABLE>>"
    )


def unet_diagram(summary: UnetSummary) -> graphviz.Digraph:
    """Lay the summary out as a U: one row per resolution, skips running across."""
    g = graphviz.Digraph("unet", engine="neato")
    g.attr(
        # layout=neato in the source too, so a saved .dot file keeps the pinned U layout.
        layout="neato", bgcolor="white", pad="0.35", splines="line", outputorder="edgesfirst",
        fontname=FONT, fontcolor=INK, labelloc="t", labeljust="l",
        label=(f'<<FONT POINT-SIZE="17"><B>{escape(summary.title)}</B></FONT><BR ALIGN="LEFT"/>'
               f'<FONT POINT-SIZE="11" COLOR="{MUTED}">{escape(summary.subtitle)}</FONT>'
               '<BR ALIGN="LEFT"/> <BR/>>'),
    )
    g.attr("node", shape="box", style="rounded,filled", penwidth="1.4", fontname=FONT,
           fontsize="11", fontcolor=INK, width=str(NODE_W), height=str(NODE_H), fixedsize="true",
           margin="0.08,0.04")
    g.attr("edge", fontname=FONT, fontsize="9", fontcolor=MUTED, color=MUTED, penwidth="1.2",
           arrowsize="0.7")

    sizes = [summary.input.size] + [s.size for s in summary.encoder]
    row = {size: -i * ROW for i, size in enumerate(sizes)}
    middle_x = (ENCODER_X + DECODER_X) / 2
    max_channels = max(s.channels for s in [summary.input, *summary.encoder, *summary.decoder])

    def pos(x: float, y: float) -> str:
        return f"{x:.3f},{y:.3f}!"

    def node(key: str, stage: Stage, x: float, colors: dict) -> None:
        g.node(key, _stage_label(stage, colors["line"], max_channels),
               pos=pos(x, row[stage.size]), fillcolor=colors["fill"], color=colors["line"])

    def note(key: str, text: str, x: float, y: float, color: str = MUTED, size: int = 9) -> None:
        """Free-standing text, placed by hand so it never sits on a line."""
        g.node(key, f"<{text}>", pos=pos(x, y), shape="plaintext", style="", fixedsize="false",
               width="0", height="0", margin="0", fontsize=str(size), fontcolor=color)

    def between(a: int, b: int) -> float:
        return (row[a] + row[b]) / 2

    # Resolution axis down the left; column headers above.
    header_y = ROW * 0.66
    note("axis", "resolution", LABEL_X, header_y)
    for size, y in row.items():
        note(f"res_{size}", f"<B>{size} × {size}</B>", LABEL_X, y, size=10)
    for key, x, text, sub, colors in (
        ("enc_header", ENCODER_X, "ENCODER", summary.encoder_note, ENCODER),
        ("dec_header", DECODER_X, "DECODER", summary.decoder_note, DECODER),
    ):
        note(key, f'<FONT COLOR="{colors["line"]}" POINT-SIZE="12"><B>{text}</B></FONT><BR/>'
                  f"{escape(sub)}", x, header_y)

    # Encoder: input, then down the left column; the deepest stage sits mid-bottom.
    *descending, deepest = summary.encoder
    node("input", summary.input, ENCODER_X, NEUTRAL)
    previous, previous_size = "input", summary.input.size
    for i, stage in enumerate(descending):
        node(f"enc{i}", stage, ENCODER_X, ENCODER)
        g.edge(previous, f"enc{i}", tailport="s", headport="n")
        note(f"enc{i}_down", "÷2", ENCODER_X + 0.2, between(previous_size, stage.size))
        previous, previous_size = f"enc{i}", stage.size
    node("bottleneck", replace(deepest, name=f"{deepest.name} · bottleneck"), middle_x,
         ENCODER)
    g.edge(previous, "bottleneck", tailport="s", headport="w")
    # Diagonals run from a column box's bottom edge to the bottleneck's side.
    bottom_y = (row[previous_size] - NODE_H / 2 + row[deepest.size]) / 2
    note("bottleneck_down", "÷2", (ENCODER_X + middle_x - NODE_W / 2) / 2 + 0.12, bottom_y + 0.15)

    # Decoder: up the right column, then out through the head.
    previous, previous_size = "bottleneck", deepest.size
    for i, stage in enumerate(summary.decoder):
        key = f"dec{i}"
        node(key, stage, DECODER_X, DECODER)
        g.edge(previous, key, tailport="e" if i == 0 else "n", headport="s")
        if i == 0:
            x = (middle_x + NODE_W / 2 + DECODER_X) / 2 - 0.12
            note(f"{key}_up", "×2", x, (row[stage.size] - NODE_H / 2 + row[deepest.size]) / 2
                 + 0.15)
        else:
            note(f"{key}_up", "×2", DECODER_X + 0.2, between(previous_size, stage.size))
        previous, previous_size = key, stage.size
    output_x = DECODER_X + NODE_W + 0.8
    node("output", summary.output, output_x, NEUTRAL)
    g.edge(previous, "output", tailport="e", headport="w")
    note("key", f"Bar length in each box is its channel count, to scale<BR/>"
                f"(full width = {max_channels} ch). ÷2 and ×2: spatial down/upsampling.",
         output_x, row[deepest.size])

    # Skip connections: straight across between stages at the same resolution.
    encoder_at = {stage.size: f"enc{i}" for i, stage in enumerate(descending)}
    for i, channels in summary.skips.items():
        size = summary.decoder[i].size
        g.edge(encoder_at[size], f"dec{i}", tailport="e", headport="w", color=SKIP,
               style="dashed", penwidth="1.4")
        note(f"skip{i}", f"skip · concat {channels} ch", middle_x, row[size] + 0.13, SKIP)
    return g


def network_graph(model_config: dict, image_size: int = 512, data: dict | None = None,
                  name: str | None = None) -> graphviz.Digraph:
    """Diagram of the model described by `model_config` (see `describe_unet`)."""
    return unet_diagram(describe_unet(model_config, image_size, data, name))


def render_network(graph: graphviz.Digraph, out: str | Path, fmt: str | None = None) -> Path:
    """Write the diagram to `out`, in the format given by its suffix unless `fmt` is set."""
    out = Path(out)
    fmt = fmt or out.suffix.lstrip(".") or "svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    if fmt in ("dot", "gv"):
        out.write_text(graph.source, encoding="utf-8")
        return out
    return Path(graph.render(outfile=out, format=fmt, cleanup=True))
