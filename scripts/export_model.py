"""Write a training run as a self-contained SolarSight model file, for solarsight.load_model.

    python scripts/export_model.py          # runs/scss_nssc_heads_s42 as "coronal-holes"
    python scripts/export_model.py --run runs/unet_7ch_scratch --name ch-ar \\
        --out models/solarsight-ch-ar-v1.pt

By default the file goes where load_model looks for the named model
(~/.cache/solarsight/models/, or $SOLARSIGHT_HOME/models/). It holds the weights, the input
settings, the thresholds and the training cache's normalisation and QC rules. It is a plain
dict of tensors, numbers and strings, so torch.load(weights_only=True) reads it.

Prints the SHA-256 and size. When publishing, put the hash and URL in
solarsight.inference.MODELS.
"""

import argparse
from pathlib import Path

from solarsight.inference import DEFAULT_MODEL, MODELS, Model, home

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--run", type=Path, default=Path("runs/scss_nssc_heads_s42"))
parser.add_argument("--checkpoint", default="best.pt")
parser.add_argument("--name", default=DEFAULT_MODEL, help="the model's name (MODELS key)")
parser.add_argument("--out", type=Path, help="default: where load_model(name) looks")
args = parser.parse_args()

if args.out is None and args.name not in MODELS:
    parser.error(f"--out is required for a name not in MODELS ({sorted(MODELS)})")
out = args.out or home() / "models" / MODELS[args.name].file
model = Model.from_run(args.run, device="cpu", checkpoint=args.checkpoint)
model.name = args.name
sha256 = model.save(out)
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
print(f"name {model.name}, features {model.features}, thresholds {model.thresholds}")
print(f"source {model.source}")
print(f"sha256 {sha256}")
