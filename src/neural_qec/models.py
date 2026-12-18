"""Neural network architectures for decoding.

Every model takes a batch of detection events and outputs one *logit* per logical
observable. A positive logit means "the logical observable was flipped".
Training minimizes binary cross-entropy between that logit and the true flip that
Stim reports (see ``train.py``).

Two architectures:

* :class:`MLPDecoder`: a plain fully connected network on the flat detector vector.
  It knows nothing about geometry and has to learn every pattern separately at every
  position. Simple, fast, and a good first baseline.
* :class:`CNNDecoder`: puts the detectors on their (time, row, col) grid
  (see ``layout.py``) and applies 2D convolutions over the spatial lattice, with the
  time slices stacked as input channels. The same small filter slides over the
  whole patch, so a pattern learned in one corner is recognized everywhere. That is
  the inductive bias that lets CNNs scale to larger codes better than MLPs.

Why 2D convolutions with time as channels, and not 3D? A 3D CNN would also be
translation-invariant in time, but in a CPU benchmark a training step was 3x
(d=5) to 4.4x (d=3) slower than the 2D version with the same width (NOTES.md has
the numbers). With only ``d + 1`` time slices, letting the first layer see all of
them at once is a reasonable trade.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from neural_qec.layout import DetectorLayout


class MLPDecoder(nn.Module):
    """Fully connected decoder: detectors -> hidden layers (ReLU) -> logits.

    Args:
        num_detectors: Input size (24 for d=3, 120 for d=5 with rounds = d).
        num_observables: Output size (1 here).
        hidden: Width of each hidden layer.
        depth: Number of hidden layers.
    """

    kind = "mlp"

    def __init__(self, num_detectors: int, num_observables: int = 1, hidden: int = 256, depth: int = 3):
        super().__init__()
        self.config = dict(num_detectors=num_detectors, num_observables=num_observables, hidden=hidden, depth=depth)
        layers: list[nn.Module] = []
        width = num_detectors
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers.append(nn.Linear(width, num_observables))
        self.net = nn.Sequential(*layers)

    def prepare(self, detectors: np.ndarray) -> torch.Tensor:
        """Convert a numpy batch of detection events into this model's input tensor."""
        return torch.from_numpy(detectors.astype(np.float32, copy=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNDecoder(nn.Module):
    """Convolutional decoder on the stabilizer lattice.

    Input tensor: ``(batch, T + 1, H, W)``. Channels ``0..T-1`` are the detection events
    of each time slice, and the last channel is the constant stabilizer-type map
    (+1 Z, -1 X, 0 empty) so the network can tell X and Z stabilizers apart.

    Body: ``depth`` blocks of ``Conv2d(3x3, padding=1) -> ReLU``, with a residual
    connection around each block after the first.
    Head: flatten -> Linear(hidden) -> ReLU -> Linear(num_observables).

    The head is fully connected (not global pooling) on purpose: whether an error
    chain flips the logical observable depends on *where* it ends (which boundary),
    so the head needs to know positions.
    """

    kind = "cnn"

    def __init__(
        self,
        layout: DetectorLayout,
        num_observables: int = 1,
        channels: int = 64,
        depth: int = 4,
        hidden: int = 256,
    ):
        super().__init__()
        self.layout = layout
        self.config = dict(num_observables=num_observables, channels=channels, depth=depth, hidden=hidden)
        t, h, w = layout.shape
        self.stem = nn.Sequential(nn.Conv2d(t + 1, channels, 3, padding=1), nn.ReLU())
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()) for _ in range(depth - 1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * h * w, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_observables),
        )
        self.register_buffer("type_map", torch.from_numpy(layout.type_map)[None, None])

    def prepare(self, detectors: np.ndarray) -> torch.Tensor:
        """Scatter flat detection events into the ``(batch, T, H, W)`` grid."""
        return torch.from_numpy(self.layout.to_grid(detectors))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        type_channel = self.type_map.expand(x.shape[0], 1, *x.shape[2:])
        h = self.stem(torch.cat([x, type_channel], dim=1))
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


def build_model(kind: str, layout: DetectorLayout, num_observables: int = 1, **config) -> nn.Module:
    """Construct a model by name. ``config`` is passed to the constructor."""
    if kind == "mlp":
        config.pop("num_detectors", None)
        config.pop("num_observables", None)
        return MLPDecoder(layout.num_detectors, num_observables, **config)
    if kind == "cnn":
        config.pop("num_observables", None)
        return CNNDecoder(layout, num_observables, **config)
    raise ValueError(f"unknown model kind {kind!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
