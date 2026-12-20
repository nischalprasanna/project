"""Non-uniform ("device-like") noise, and the gap between the noise a decoder assumes and the real one.

Every other experiment in this repo uses *uniform* noise: every gate, reset and
measurement fails with the same probability ``p``, and matching is told that ``p``
exactly. Real chips are not like that. Each qubit has its own error rates, a few
qubits are much worse than the rest, and the rates drift between calibrations. A
decoder whose noise model is out of date is *miscalibrated*.

This module builds such a device:

1. :func:`sample_device` gives every qubit an error-rate *multiplier* drawn once from
   a log-normal distribution with spread ``sigma``, then rescaled so the mean
   multiplier is exactly 1. The device then has the same *average* error rate as the
   uniform model, only distributed unevenly. ``sigma = 0.5`` means about 90% of qubits
   fall between 0.44x and 2.3x the average. That spread is an assumption, loosely
   inspired by published error maps of superconducting chips. It is not fitted to
   any real device.
2. :func:`device_circuit` takes the uniform circuit from ``circuits.make_memory_circuit``
   and rescales every noise channel by the multipliers of the qubits it acts on:
   ``p * m[q]`` for single-qubit channels, and ``p * (m[a] + m[b]) / 2`` for the
   two-qubit depolarizing channel after a CNOT on qubits ``a`` and ``b``.

Nothing else changes: same gates, same detectors in the same order, same observable.
So a decoder built for the uniform circuit can be run on shots from the device circuit,
which is exactly the miscalibrated situation we want to study (``experiments/fig6_miscalibrated.py``).

See LEARNING.md section 8.6 and NOTES.md ("Miscalibrated noise") for how this is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim

from neural_qec.circuits import make_memory_circuit

#: Noise channels that act on one qubit per target, and their maximum allowed probability in Stim.
SINGLE_QUBIT_NOISE = {"X_ERROR": 1.0, "Y_ERROR": 1.0, "Z_ERROR": 1.0, "DEPOLARIZE1": 0.75}
#: Noise channels that act on pairs of targets.
TWO_QUBIT_NOISE = {"DEPOLARIZE2": 15 / 16}


@dataclass(frozen=True)
class DeviceNoise:
    """A fixed noise profile: one error-rate multiplier per qubit index.

    Attributes:
        multipliers: ``{qubit index: multiplier}``. The mean over all qubits is 1.
        sigma: Log-normal spread used to draw the multipliers (0 = uniform device).
        seed: Seed used to draw them, so the same device can be rebuilt anywhere.
    """

    multipliers: dict[int, float]
    sigma: float
    seed: int


def sample_device(distance: int, sigma: float, seed: int) -> DeviceNoise:
    """Draw a device: one log-normal multiplier per qubit of the distance-``distance`` patch.

    The multipliers are rescaled to have mean exactly 1, so the device's average error
    rate equals the nominal ``p``. Same ``(distance, sigma, seed)`` gives the same device.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    qubits = sorted(make_memory_circuit(distance, 0.0).get_final_qubit_coordinates())
    rng = np.random.default_rng(seed)
    m = rng.lognormal(mean=0.0, sigma=sigma, size=len(qubits)) if sigma > 0 else np.ones(len(qubits))
    m = m / m.mean()
    return DeviceNoise({q: float(x) for q, x in zip(qubits, m)}, sigma, seed)


def device_circuit(distance: int, p: float, device: DeviceNoise, rounds: int | None = None) -> stim.Circuit:
    """The uniform memory circuit at strength ``p``, with every noise channel rescaled per qubit.

    The result is flattened (no REPEAT blocks), because each round's noise has to be
    written out qubit by qubit. Detectors and observables are unchanged and keep
    their order, so ``detector_layout`` and every decoder built for the uniform
    circuit still apply.
    """
    base = make_memory_circuit(distance, p, rounds).flattened()
    m = device.multipliers
    out = stim.Circuit()
    for inst in base:
        name = inst.name
        if name in SINGLE_QUBIT_NOISE:
            (prob,) = inst.gate_args_copy()
            cap = SINGLE_QUBIT_NOISE[name]
            for t in inst.targets_copy():
                out.append(name, [t.value], min(prob * m[t.value], cap))
        elif name in TWO_QUBIT_NOISE:
            (prob,) = inst.gate_args_copy()
            cap = TWO_QUBIT_NOISE[name]
            targets = inst.targets_copy()
            for a, b in zip(targets[::2], targets[1::2]):
                scale = (m[a.value] + m[b.value]) / 2
                out.append(name, [a.value, b.value], min(prob * scale, cap))
        elif stim.gate_data(name).is_noisy_gate and any(inst.gate_args_copy()):
            # E.g. a noisy measurement M(0.01). The generated circuits put an X_ERROR
            # before each measurement instead, so this never happens here.
            raise ValueError(f"device_circuit does not know how to rescale noisy instruction {inst}")
        else:
            out.append(inst)
    return out
