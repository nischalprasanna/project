"""Draw shots (detection events + observable flips) from a Stim circuit.

A *shot* is one run of the whole memory experiment. For each shot Stim gives us

* ``detectors``: a boolean vector, one entry per DETECTOR in the circuit. Entry ``i``
  is True when detector ``i`` "fired", meaning two consecutive measurements of the
  same stabilizer disagreed. This is the *syndrome* the decoder sees.
* ``observables``: a boolean vector, one entry per logical observable (we have
  exactly one). True means the noise flipped the logical qubit. This is the
  *label* the decoder has to predict. Real hardware never shows you this label,
  but a simulator does, which is what makes supervised training possible.

Stim's detector sampler does not simulate the quantum state. It propagates Pauli
errors through the Clifford circuit ("Pauli frame simulation"), which is why it
can produce about a million shots per second.
"""

from __future__ import annotations

import numpy as np
import stim


def sample_shots(
    circuit: stim.Circuit, shots: int, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``shots`` runs of ``circuit``.

    Args:
        circuit: A circuit with DETECTOR and OBSERVABLE_INCLUDE annotations.
        shots: Number of shots to draw.
        seed: Seed for Stim's random number generator. Same seed gives the same shots
            (on the same machine and Stim version, see Stim's docs).

    Returns:
        ``(detectors, observables)``: boolean arrays of shape
        ``(shots, circuit.num_detectors)`` and ``(shots, circuit.num_observables)``.
    """
    sampler = circuit.compile_detector_sampler(seed=seed)
    detectors, observables = sampler.sample(shots, separate_observables=True)
    return detectors, observables


class ShotStream:
    """An endless source of fresh training batches drawn from several noise strengths.

    Training on freshly simulated data (instead of a fixed dataset) means the network
    never sees the same shot twice, so it cannot memorize the training set. The
    evaluation code draws its shots with different seeds, so the test shots are
    held out from training.

    Each call to :meth:`next_batch` picks one physical error rate at random from
    ``circuits`` and draws ``batch_size`` shots from it.
    """

    def __init__(self, circuits: dict[float, stim.Circuit], seed: int):
        if not circuits:
            raise ValueError("need at least one circuit")
        self.ps = sorted(circuits)
        self._rng = np.random.default_rng(seed)
        # One compiled sampler per p. Each gets its own seed derived from ``seed``.
        self._samplers = {
            p: circuits[p].compile_detector_sampler(seed=int(self._rng.integers(2**63)))
            for p in self.ps
        }

    def next_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(detectors, observables, p)`` for one batch."""
        p = self.ps[int(self._rng.integers(len(self.ps)))]
        det, obs = self._samplers[p].sample(batch_size, separate_observables=True)
        return det, obs, p
