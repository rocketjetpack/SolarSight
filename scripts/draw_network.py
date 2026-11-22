"""Draw the segmentation network as a U-shaped Graphviz diagram.

    python scripts/draw_network.py                       # configs/model_unet.yaml + data.yaml
    python scripts/draw_network.py --run runs/all7_ch    # the model a run actually trained
    python scripts/draw_network.py --format png

Rows are spatial resolutions; the encoder descends on the left, the decoder climbs
on the right, and skip connections run across between matching resolutions. The
output format follows --format (svg, png, pdf, or dot for the raw Graphviz source).
"""

import argparse
from pathlib import Path

import yaml

from solarsight.visualization.network import model_config_from, network_graph, render_network

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
source = parser.add_mutually_exclusive_group()
source.add_argument("--run", type=Path, help="run directory (uses its config.yaml)")
source.add_argument("--config", type=Path, default=Path("configs/model_unet.yaml"),
                    help="model config (default: %(default)s)")
parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"),
                    help="data config for channel and class names when not using --run "
                         "(default: %(default)s)")
parser.add_argument("--image-size", type=int,
                    help="input side length in pixels (default: from the data config, else 512)")
parser.add_argument("--format", default="svg", choices=["svg", "png", "pdf", "dot"])
parser.add_argument("--out", type=Path,
                    help="output file (default: outputs/network/<name>.<format>)")
args = parser.parse_args()

config_path = args.run or args.config
model_config, data = model_config_from(config_path)
if data is None and args.data_config.exists():
    data = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
image_size = args.image_size or (data or {}).get("image_size") or 512
name = args.run.name if args.run else config_path.stem
out = args.out or Path("outputs/network") / f"{name}.{args.format}"

graph = network_graph(model_config, image_size=image_size, data=data,
                      name=args.run.name if args.run else None)
print(render_network(graph, out, fmt=args.format))
