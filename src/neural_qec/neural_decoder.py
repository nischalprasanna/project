"""Wrap a trained network so it decodes like ``MatchingDecoder``, and save/load checkpoints."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from neural_qec.circuits import make_memory_circuit
from neural_qec.layout import detector_layout
from neural_qec.models import build_model


class NeuralDecoder:
    """Turn a network's logits into hard predictions, in batches, without gradients.

    Args:
        model: An ``MLPDecoder`` or ``CNNDecoder`` (anything with ``prepare`` and ``forward``).
        name: Label used in result tables and plots.
        chunk: Maximum shots per forward pass (bounds memory use).
    """

    def __init__(self, model: torch.nn.Module, name: str, chunk: int = 65_536):
        self.model = model.eval()
        self.name = name
        self.chunk = chunk

    @torch.inference_mode()
    def decode(self, detectors: np.ndarray) -> np.ndarray:
        """Return bool predictions of shape ``(shots, num_observables)``."""
        out = []
        for start in range(0, len(detectors), self.chunk):
            x = self.model.prepare(detectors[start : start + self.chunk])
            out.append((self.model(x) > 0).numpy())
        if not out:
            return np.zeros((0, self.model.config["num_observables"]), dtype=bool)
        return np.concatenate(out)

    def time_single_shot(self, detectors: np.ndarray, repeats: int = 1) -> float:
        """Average seconds to decode one shot at a time (batch size 1), i.e. latency."""
        start = time.perf_counter()
        for _ in range(repeats):
            for i in range(len(detectors)):
                self.decode(detectors[i : i + 1])
        return (time.perf_counter() - start) / (repeats * len(detectors))


def save_checkpoint(path: str | Path, model: torch.nn.Module, distance: int, extra: dict | None = None) -> None:
    """Save weights plus everything needed to rebuild the model (kind, config, distance)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": model.kind,
            "config": model.config,
            "distance": distance,
            "state_dict": model.state_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(path: str | Path) -> tuple[torch.nn.Module, dict]:
    """Rebuild a model from :func:`save_checkpoint` output. Returns ``(model, checkpoint_dict)``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    # The layout depends only on the distance (not on p), so build it from a noiseless circuit.
    layout = detector_layout(make_memory_circuit(ckpt["distance"], 0.0))
    model = build_model(ckpt["kind"], layout, **ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
