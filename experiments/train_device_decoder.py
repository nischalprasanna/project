"""Fine-tune a trained neural decoder on shots from a non-uniform noise model.

This is the neural counterpart of recalibrating matching: start from the network trained
on uniform noise (checkpoints/<kind>_d<d>.pt) and keep training it on shots drawn from

* ``--noise device`` (default): the miscalibrated device of Figure 6
  (``noise.device_circuit`` with DEVICE_SIGMA and DEVICE_SEED), or
* ``--noise defect``: the fluctuating-defect mixture of Figure 7
  (``defects.DefectMixture`` with DEFECT_PROB and DEFECT_STRENGTH).

The same recipe was used by Google DeepMind's AlphaQubit: pretrain on generic simulated
noise, then fine-tune on data from the actual device.

Usage:
    python experiments/train_device_decoder.py --kind mlp --distance 3
    python experiments/train_device_decoder.py --kind cnn --distance 5 --noise defect

Writes:
    checkpoints/<kind>_d<distance>_<noise>.pt
    results/training_<kind>_d<distance>_<noise>.csv   (validation on shots from that noise, p = 0.5%)

Fine-tuning uses a lower learning rate than training from scratch (3e-4 vs 1e-3) and a short
warm-up, so the network adapts without forgetting what it learned. NOTES.md has the details.
"""

import argparse
import time

import torch

from settings import (DEFECT_PROB, DEFECT_STRENGTH, DEVICE_SEED, DEVICE_SIGMA, RESULTS, checkpoint_path,
                      defect_checkpoint_path, device_checkpoint_path)

from neural_qec.defects import DefectMixture
from neural_qec.models import count_parameters
from neural_qec.neural_decoder import load_checkpoint, save_checkpoint
from neural_qec.noise import device_circuit, sample_device
from neural_qec.train import TrainConfig, train_decoder

#: Fine-tuning budget per (kind, distance): steps x batch size.
PRESETS = {
    ("mlp", 3): dict(steps=10_000, batch_size=2048),
    ("cnn", 3): dict(steps=10_000, batch_size=1024),
    ("mlp", 5): dict(steps=20_000, batch_size=2048),
    ("cnn", 5): dict(steps=20_000, batch_size=1024),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["mlp", "cnn"], required=True)
    parser.add_argument("--distance", type=int, choices=[3, 5], required=True)
    parser.add_argument("--noise", choices=["device", "defect"], default="device")
    parser.add_argument("--steps", type=int, help="override the preset number of steps")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2, help="training-shot seed (uniform training used 1)")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    preset = PRESETS[(args.kind, args.distance)]
    steps = args.steps or preset["steps"]
    if args.noise == "device":
        device = sample_device(args.distance, DEVICE_SIGMA, DEVICE_SEED)
        make_circuit = lambda p: device_circuit(args.distance, p, device)  # noqa: E731
        noise_info = dict(device_sigma=DEVICE_SIGMA, device_seed=DEVICE_SEED)
        out_path = device_checkpoint_path(args.kind, args.distance)
    else:
        make_circuit = lambda p: DefectMixture(args.distance, p, DEFECT_PROB, DEFECT_STRENGTH)  # noqa: E731
        noise_info = dict(defect_prob=DEFECT_PROB, defect_strength=DEFECT_STRENGTH)
        out_path = defect_checkpoint_path(args.kind, args.distance)

    model, info = load_checkpoint(checkpoint_path(args.kind, args.distance))
    print(f"fine-tuning {args.kind} d={args.distance} ({count_parameters(model):,} parameters) on "
          f"{args.noise} noise {noise_info}: {steps} steps x {preset['batch_size']} shots", flush=True)

    cfg = TrainConfig(
        distance=args.distance,
        steps=steps,
        batch_size=preset["batch_size"],
        lr=args.lr,
        warmup_steps=min(200, steps // 10),
        val_every=max(1, min(500, steps // 20)),
        seed=args.seed,
        log_path=str(RESULTS / f"training_{args.kind}_d{args.distance}_{args.noise}.csv"),
    )
    start = time.perf_counter()
    model, history = train_decoder(model, cfg, make_circuit=make_circuit)
    minutes = (time.perf_counter() - start) / 60
    best = min(history, key=lambda r: r["val_errors"])
    print(f"done in {minutes:.1f} min; best val LER {best['val_ler']:.5f} at step {best['step']}")

    save_checkpoint(
        out_path, model, args.distance,
        extra=dict(fine_tuned_from=str(checkpoint_path(args.kind, args.distance).name), noise=args.noise,
                   **noise_info,
                   train_ps=list(cfg.train_ps), steps=steps, batch_size=cfg.batch_size, lr=cfg.lr,
                   seed=cfg.seed, minutes=minutes, best_step=best["step"], best_val_ler=best["val_ler"],
                   parameters=count_parameters(model), torch_version=torch.__version__),
    )


if __name__ == "__main__":
    main()
