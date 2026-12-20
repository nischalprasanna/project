"""Fluctuating defects: noise that changes from shot to shot, which matching cannot model.

Matching describes the noise as a fixed list of independent error mechanisms, each with its
own probability (section 6 of LEARNING.md). Figure 6 showed that *static* uneven noise still
fits that description, so recalibrating the weights fixes matching. This module builds noise
that does not fit it, inspired by two-level-system (TLS) defects in superconducting chips.
A TLS defect drifting into resonance with a qubit can make that qubit much noisier for a
while and then leave again:

* In each shot, with probability ``prob``, one qubit chosen uniformly at random is
  *defective* for the whole shot: every noise channel touching it is ``strength`` times
  stronger (``noise.device_circuit`` with a single multiplier of ``strength``).
* Otherwise the shot has the ordinary uniform noise.

Averaged over shots, every qubit is a bit noisier than nominal, and a matcher can be built
from that average (or recalibrated from data, which estimates the same average). But in any
*single* shot the errors cluster around one qubit, so they are correlated across the whole
shot. No fixed set of independent edge weights can describe that. A decoder that looks at the
whole syndrome (a neural network) can, in principle, notice the cluster and adapt.

Real TLS defects usually persist for many consecutive shots (seconds to hours), and a real
decoder could exploit that too. Here the defect is redrawn every shot, which is the hardest
case for any static decoder and the cleanest test of per-shot adaptation.

Classes:

* :class:`DefectMixture` behaves like a ``stim.Circuit`` as far as this repo's samplers care:
  it has ``compile_detector_sampler(seed)``, ``num_detectors`` and ``num_observables``. So
  ``sampling.ShotStream``, ``sampling.sample_shots``, ``evaluate.evaluate_decoders`` and
  ``calibration.calibrated_matching`` all work on it unchanged.
* :class:`DefectAwareMatching` is an *oracle* decoder that is told which qubit (if any) was
  defective in each shot and uses matching built for exactly that noise. Real hardware never
  tells you this. It measures how much there is to gain from knowing the defect.
"""

from __future__ import annotations

import numpy as np
import stim

from neural_qec.circuits import make_memory_circuit
from neural_qec.matching import MatchingDecoder
from neural_qec.noise import DeviceNoise, device_circuit

#: Key used for "no defect in this shot".
NO_DEFECT = -1


class DefectMixture:
    """A mixture of circuits: uniform noise, or uniform noise plus one defective qubit.

    Args:
        distance, p: The uniform memory experiment (``circuits.make_memory_circuit``).
        prob: Probability that a shot has a defect.
        strength: Error-rate multiplier of the defective qubit.

    Attributes:
        circuits: ``{key: stim.Circuit}``. ``NO_DEFECT`` is the uniform circuit, any other key
            is the qubit index that is defective.
        probabilities: ``{key: probability}``. Sums to 1.
        last_sampler: The most recent sampler from :meth:`compile_detector_sampler`, so an
            oracle decoder can read which defect each sampled shot had.
    """

    def __init__(self, distance: int, p: float, prob: float, strength: float):
        if not 0 <= prob <= 1:
            raise ValueError(f"prob must be in [0, 1], got {prob}")
        self.distance, self.p, self.prob, self.strength = distance, p, prob, strength
        uniform = make_memory_circuit(distance, p).flattened()
        qubits = sorted(uniform.get_final_qubit_coordinates())
        self.circuits: dict[int, stim.Circuit] = {NO_DEFECT: uniform}
        self.probabilities: dict[int, float] = {NO_DEFECT: 1.0 - prob}
        for q in qubits:
            multipliers = {k: (strength if k == q else 1.0) for k in qubits}
            self.circuits[q] = device_circuit(distance, p, DeviceNoise(multipliers, 0.0, -1))
            self.probabilities[q] = prob / len(qubits)
        self.num_detectors = uniform.num_detectors
        self.num_observables = uniform.num_observables
        self.last_sampler: MixtureSampler | None = None

    def average_multipliers(self) -> dict[int, float]:
        """Each qubit's error-rate multiplier averaged over shots: 1 + prob * (strength - 1) / n_qubits."""
        qubits = [k for k in self.circuits if k != NO_DEFECT]
        bump = self.prob * (self.strength - 1) / len(qubits)
        return {q: 1.0 + bump for q in qubits}

    def average_circuit(self) -> stim.Circuit:
        """The circuit with every qubit at its *average* noise: the best static model of the mixture."""
        return device_circuit(self.distance, self.p, DeviceNoise(self.average_multipliers(), 0.0, -1))

    def compile_detector_sampler(self, seed: int | None = None) -> "MixtureSampler":
        self.last_sampler = MixtureSampler(self, seed)
        return self.last_sampler


class MixtureSampler:
    """Draw shots from a :class:`DefectMixture`. Mirrors ``stim.CompiledDetectorSampler.sample``.

    Every shot independently picks its key (defect or not, and where) with the mixture's
    probabilities. The shots of one call are returned in random order, and the key of each
    shot is kept in :attr:`last_keys` until the next call.
    """

    def __init__(self, mixture: DefectMixture, seed: int | None):
        self.mixture = mixture
        self._rng = np.random.default_rng(seed)
        self.keys = list(mixture.circuits)
        self._probs = np.array([mixture.probabilities[k] for k in self.keys])
        self._samplers = {
            k: mixture.circuits[k].compile_detector_sampler(seed=int(self._rng.integers(2**63)))
            for k in self.keys
        }
        self.last_keys: np.ndarray | None = None

    def sample(self, shots: int, separate_observables: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if not separate_observables:
            raise ValueError("only separate_observables=True is supported")
        counts = self._rng.multinomial(shots, self._probs)
        dets, obss, keys = [], [], []
        for key, n in zip(self.keys, counts):
            if n:
                det, obs = self._samplers[key].sample(int(n), separate_observables=True)
                dets.append(det)
                obss.append(obs)
                keys.append(np.full(n, key))
        order = self._rng.permutation(shots)
        det = np.concatenate(dets)[order]
        obs = np.concatenate(obss)[order]
        self.last_keys = np.concatenate(keys)[order]
        return det, obs


class DefectAwareMatching:
    """Oracle: decode each shot with matching built for that shot's actual defect.

    It reads the per-shot keys from ``mixture.last_sampler.last_keys``, so it only works
    inside a loop that samples from ``mixture`` and then immediately decodes the same batch,
    which is what ``evaluate.evaluate_decoders`` does.
    """

    def __init__(self, mixture: DefectMixture, correlated: bool = False, name: str | None = None):
        self.mixture = mixture
        self.name = name or ("Corr. MWPM (knows defect)" if correlated else "MWPM (knows defect)")
        self._decoders = {k: MatchingDecoder(c, correlated=correlated) for k, c in mixture.circuits.items()}

    def decode(self, detectors: np.ndarray) -> np.ndarray:
        sampler = self.mixture.last_sampler
        if sampler is None or sampler.last_keys is None or len(sampler.last_keys) != len(detectors):
            raise RuntimeError("DefectAwareMatching must decode the batch just sampled from its mixture")
        keys = sampler.last_keys
        out = np.zeros((len(detectors), self.mixture.num_observables), dtype=bool)
        for key in np.unique(keys):
            rows = keys == key
            out[rows] = self._decoders[int(key)].decode(detectors[rows])
        return out
