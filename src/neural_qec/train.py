"""Supervised training of a neural decoder on freshly simulated Stim shots.

The learning problem: input = detection events of one shot, label = did the logical
observable flip? This is binary classification, so we minimize binary cross-entropy
(``BCEWithLogitsLoss``). The label comes for free from the simulator, which is the
"why a neural decoder can be trained at all" part of LEARNING.md section 7.

Choices worth knowing about (details and dead ends are in NOTES.md):

* **Fresh data every step** (``sampling.ShotStream``). There is no fixed training set, so
  there is no overfitting to a training set, only underfitting.
* **Mixture of noise strengths.** Each batch comes from one ``p`` drawn from
  ``train_ps``. Batches from higher ``p`` contain more errors and therefore more
  signal. Low-``p`` batches teach the network that small syndromes usually mean
  "no flip".
* **Validation** on a fixed, separately seeded set at one ``p``. We keep the
  checkpoint with the lowest validation logical error rate (LER). The test shots used
  in the figures come from yet another seed, so model selection never sees them.
* **Optimizer**: AdamW, linear warm-up, then cosine decay of the learning rate.
"""

from __future__ import annotations

import copy
import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from typing import Callable

import numpy as np
import stim
import torch
from torch import nn

from neural_qec.circuits import make_memory_circuit
from neural_qec.sampling import ShotStream, sample_shots
from neural_qec.stats import wilson_interval


@dataclass
class TrainConfig:
    """Hyperparameters for :func:`train_decoder`. Defaults are CPU-friendly."""

    distance: int = 3
    train_ps: tuple[float, ...] = (0.002, 0.003, 0.005, 0.007, 0.01)
    steps: int = 20_000
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    val_p: float = 0.005
    val_shots: int = 200_000
    val_every: int = 1000
    seed: int = 1
    val_seed: int = 10_000
    log_path: str | None = None
    extra: dict = field(default_factory=dict)


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Learning rate schedule: linear warm-up, then cosine decay to 5% of ``cfg.lr``."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


@torch.inference_mode()
def logical_error_rate(model: nn.Module, detectors: np.ndarray, observables: np.ndarray, chunk: int = 65_536) -> int:
    """Number of shots where the model's prediction is wrong."""
    model.eval()
    wrong = 0
    for s in range(0, len(detectors), chunk):
        pred = (model(model.prepare(detectors[s : s + chunk])) > 0).numpy()
        wrong += int(np.any(pred != observables[s : s + chunk], axis=1).sum())
    return wrong


def train_decoder(
    model: nn.Module,
    cfg: TrainConfig,
    verbose: bool = True,
    make_circuit: Callable[[float], stim.Circuit] | None = None,
) -> tuple[nn.Module, list[dict]]:
    """Train ``model`` in place and return ``(best_model, history)``.

    ``make_circuit(p)`` builds the circuit that training and validation shots come from.
    The default is the uniform-noise circuit ``make_memory_circuit(cfg.distance, p)``. The
    miscalibrated-noise experiment passes a device circuit instead (``noise.device_circuit``).

    ``history`` holds one dict per validation point: step, samples seen, mean training
    loss since the last validation, validation LER with a Wilson interval, learning rate,
    and wall time. If ``cfg.log_path`` is set it is also written as CSV.
    """
    torch.manual_seed(cfg.seed)
    if make_circuit is None:
        def make_circuit(p: float) -> stim.Circuit:
            return make_memory_circuit(cfg.distance, p)
    circuits = {p: make_circuit(p) for p in cfg.train_ps}
    stream = ShotStream(circuits, seed=cfg.seed)
    val_det, val_obs = sample_shots(make_circuit(cfg.val_p), cfg.val_shots, seed=cfg.val_seed)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    history: list[dict] = []
    best_errors = None
    best_state = copy.deepcopy(model.state_dict())
    running_loss, running_n = 0.0, 0
    start = time.perf_counter()

    for step in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        model.train()
        det, obs, _ = stream.next_batch(cfg.batch_size)
        x = model.prepare(det)
        y = torch.from_numpy(obs.astype(np.float32))
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running_loss += loss.item()
        running_n += 1

        if (step + 1) % cfg.val_every == 0 or step + 1 == cfg.steps:
            errors = logical_error_rate(model, val_det, val_obs)
            lo, hi = wilson_interval(errors, cfg.val_shots)
            row = {
                "step": step + 1,
                "samples": (step + 1) * cfg.batch_size,
                "train_loss": running_loss / running_n,
                "val_p": cfg.val_p,
                "val_errors": errors,
                "val_shots": cfg.val_shots,
                "val_ler": errors / cfg.val_shots,
                "val_ci_low": lo,
                "val_ci_high": hi,
                "lr": lr_at(step, cfg),
                "seconds": time.perf_counter() - start,
            }
            history.append(row)
            running_loss, running_n = 0.0, 0
            if best_errors is None or errors < best_errors:
                best_errors = errors
                best_state = copy.deepcopy(model.state_dict())
            if verbose:
                print(
                    f"step {row['step']:>6}  loss {row['train_loss']:.4f}  "
                    f"val LER {row['val_ler']:.5f} [{lo:.5f}, {hi:.5f}]  "
                    f"lr {row['lr']:.2e}  {row['seconds']:.0f}s",
                    flush=True,
                )
            if cfg.log_path:
                _write_history(cfg.log_path, history)

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def _write_history(path: str | Path, history: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
