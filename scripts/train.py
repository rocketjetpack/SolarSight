"""Train a segmentation model on the preprocessed SCSS-Net cache, then evaluate it.

Run from the repository root:

    python scripts/train.py --name unet_7ch_imagenet
    python scripts/train.py --name unet_7ch_scratch --encoder-weights none
    python scripts/train.py --name scssnet_ch_193 --features coronal_hole --wavelengths 193
    python scripts/train.py --name smoke --epochs 2 --limit 32       # quick check
    python scripts/train.py --name unet_7ch_scratch --resume         # continue from last.pt

Each run writes runs/<name>/ (config, TensorBoard events, checkpoints, metrics.json).
Watch training:   tensorboard --logdir runs        (VS Code forwards the port)
Compare runs:     python scripts/compare_runs.py
"""

import argparse
from datetime import datetime
from pathlib import Path

import yaml

from solarsight.config import DataConfig, TrainConfig, load_config
from solarsight.training.trainer import train

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--name", help="run name (default: timestamp)")
parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
parser.add_argument("--model-config", type=Path, default=Path("configs/model_unet.yaml"))
parser.add_argument("--train-config", type=Path, default=Path("configs/train.yaml"))
parser.add_argument("--encoder", help="encoder name, e.g. resnet34")
parser.add_argument("--encoder-weights", help="'imagenet' or 'none'")
parser.add_argument("--features", nargs="+",
                    choices=["coronal_hole", "active_region", "filament"])
parser.add_argument("--wavelengths", type=int, nargs="+", help="input channels to use")
parser.add_argument("--image-size", type=int)
parser.add_argument("--epochs", type=int, help="maximum epochs (training usually stops earlier)")
parser.add_argument("--batch-size", type=int)
parser.add_argument("--grad-accum", type=int,
                    help="batches per optimizer step (effective batch = batch size x this)")
parser.add_argument("--learning-rate", type=float)
parser.add_argument("--seed", type=int, help="random seed (default from the train config)")
parser.add_argument("--grad-clip", type=float, help="clip the gradient norm to this")
parser.add_argument("--num-workers", type=int, help="data-loader workers (fewer for shared runs)")
parser.add_argument("--prefetch", type=int, help="batches prefetched per worker (RAM per batch)")
parser.add_argument("--no-compile", action="store_true", help="don't torch.compile the model")
parser.add_argument("--limit", type=int, help="use only the first N training samples")
parser.add_argument("--no-eval", action="store_true", help="skip the final evaluation")
parser.add_argument("--resume", action="store_true",
                    help="continue runs/<name> from its last.pt with its own config.yaml; only "
                         "--num-workers, --prefetch, --no-compile and --no-eval may be given")
args = parser.parse_args()

if args.resume:
    runtime = {"num_workers", "prefetch", "no_compile", "no_eval", "resume", "name",
               "data_config", "model_config", "train_config"}
    given = [k for k, v in vars(args).items()
             if k not in runtime and v not in (None, False)]
    if not args.name or given:
        parser.error("--resume needs --name and takes no settings other than --num-workers, "
                     f"--prefetch, --no-compile, --no-eval (got {given})")
    runs_dir = load_config(args.train_config, TrainConfig).runs_dir
    saved = yaml.safe_load((runs_dir / args.name / "config.yaml").read_text())
    train_config = TrainConfig.model_validate(saved["train"])
    runtime_updates = {"num_workers": args.num_workers, "prefetch_factor": args.prefetch,
                       "compile_model": False if args.no_compile else None}
    train_config = train_config.model_copy(
        update={k: v for k, v in runtime_updates.items() if v is not None})
    limit = saved.get("limit", (saved.get("overrides") or {}).get("limit"))
    result = train(args.name, DataConfig.model_validate(saved["data"]), saved["model"],
                   train_config, limit=limit, run_final_evaluation=not args.no_eval,
                   overrides=saved.get("overrides"), resume=True)
    print(f"\nRun {result.run_dir}: best epoch {result.best_epoch} "
          f"(validation score {result.best_score:.4f}) after {result.epochs_run} epochs")
    raise SystemExit(0)

data_config = load_config(args.data_config, DataConfig)
train_config = load_config(args.train_config, TrainConfig)
with open(args.model_config, encoding="utf-8") as file:
    model_config = yaml.safe_load(file)

overrides = {}
data_updates = {
    "features": args.features, "use_wavelengths": args.wavelengths, "image_size": args.image_size,
}
train_updates = {
    "max_epochs": args.epochs, "batch_size": args.batch_size,
    "grad_accum_steps": args.grad_accum, "learning_rate": args.learning_rate,
    "compile_model": False if args.no_compile else None,
    "seed": args.seed, "grad_clip_norm": args.grad_clip, "num_workers": args.num_workers,
    "prefetch_factor": args.prefetch,
}
data_updates = {k: v for k, v in data_updates.items() if v is not None}
train_updates = {k: v for k, v in train_updates.items() if v is not None}
data_config = data_config.model_copy(update=data_updates)
train_config = train_config.model_copy(update=train_updates)
if args.encoder:
    model_config["encoder_name"] = args.encoder
if args.encoder_weights:
    weights = None if args.encoder_weights == "none" else args.encoder_weights
    model_config["encoder_weights"] = weights
overrides.update(data_updates, **train_updates)
for key in ("encoder", "encoder_weights", "limit"):
    if getattr(args, key) is not None:
        overrides[key] = getattr(args, key)

name = args.name or datetime.now().strftime("%Y%m%d_%H%M%S")
result = train(
    name, data_config, model_config, train_config,
    limit=args.limit, run_final_evaluation=not args.no_eval, overrides=overrides,
)
print(f"\nRun {result.run_dir}: best epoch {result.best_epoch} "
      f"(validation {train_config.selection_metric} {result.best_score:.4f}) "
      f"after {result.epochs_run} epochs")
if not args.no_eval:
    print(f"Metrics: {result.run_dir / 'metrics.json'}   Compare: python scripts/compare_runs.py")
