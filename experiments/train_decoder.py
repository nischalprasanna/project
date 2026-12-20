"""Train one neural decoder and save its checkpoint and training log.

Usage:
    python experiments/train_decoder.py --kind mlp --distance 3
    python experiments/train_decoder.py --kind cnn --distance 5 --steps 2000   # quick try

Writes:
    checkpoints/<kind>_d<distance>.pt          (weights + config, loaded by the figure scripts)
    results/training_<kind>_d<distance>.csv    (validation curve, plotted by fig2)

The hyperparameters below were picked to fit a 4-core CPU: 4 to 20 minutes per model, except
the d = 5 CNN, which takes about 65 minutes for 60k steps. Its first 20k-step run lost to
matching at high p (archived in results/cnn_d5_20k_steps/). NOTES.md records what was tried and why.
"""

import argparse
import time

import torch

from settings import RESULTS, checkpoint_path

from neural_qec.circuits import make_memory_circuit
from neural_qec.layout import detector_layout
from neural_qec.models import build_model, count_parameters
from neural_qec.neural_decoder import save_checkpoint
from neural_qec.train import TrainConfig, train_decoder

#: Model size and training length per (kind, distance).
PRESETS = {
    ("mlp", 3): dict(model=dict(hidden=256, depth=3), steps=30_000, batch_size=2048),
    ("cnn", 3): dict(model=dict(channels=32, depth=4, hidden=128), steps=20_000, batch_size=1024),
    ("mlp", 5): dict(model=dict(hidden=512, depth=4), steps=40_000, batch_size=2048),
    ("cnn", 5): dict(model=dict(channels=48, depth=5, hidden=256), steps=60_000, batch_size=1024),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["mlp", "cnn"], required=True)
    parser.add_argument("--distance", type=int, choices=[3, 5], required=True)
    parser.add_argument("--steps", type=int, help="override the preset number of training steps")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    preset = PRESETS[(args.kind, args.distance)]
    steps = args.steps or preset["steps"]

    layout = detector_layout(make_memory_circuit(args.distance, 0.0))
    model = build_model(args.kind, layout, **preset["model"])
    print(f"{args.kind} d={args.distance}: {count_parameters(model):,} parameters, {steps} steps "
          f"x {preset['batch_size']} shots", flush=True)

    cfg = TrainConfig(
        distance=args.distance,
        steps=steps,
        batch_size=preset["batch_size"],
        lr=args.lr,
        warmup_steps=min(1000, steps // 10),
        val_every=max(1, min(1000, steps // 20)),
        seed=args.seed,
        log_path=str(RESULTS / f"training_{args.kind}_d{args.distance}.csv"),
    )
    start = time.perf_counter()
    model, history = train_decoder(model, cfg)
    minutes = (time.perf_counter() - start) / 60
    best = min(history, key=lambda r: r["val_errors"])
    print(f"done in {minutes:.1f} min; best val LER {best['val_ler']:.5f} at step {best['step']}")

    save_checkpoint(
        checkpoint_path(args.kind, args.distance), model, args.distance,
        extra=dict(train_ps=list(cfg.train_ps), steps=steps, batch_size=cfg.batch_size, lr=cfg.lr,
                   seed=cfg.seed, minutes=minutes, best_step=best["step"], best_val_ler=best["val_ler"],
                   parameters=count_parameters(model), torch_version=torch.__version__),
    )


if __name__ == "__main__":
    main()
