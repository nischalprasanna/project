"""Minimum-weight perfect matching (MWPM) decoder, the baseline.

How matching decodes (the short version, LEARNING.md section 6 has the long one):

1. Stim's detector error model (DEM) is turned into a graph. Every detector is a
   node, every error mechanism that flips two detectors is an edge between them, and
   an error that flips only one detector is an edge to a virtual "boundary" node.
   Each edge gets weight ``log((1 - q) / q)``, where ``q`` is that error's
   probability, so likely errors are cheap edges.
2. Given the detectors that fired in a shot, find the set of edges with minimum total
   weight that explains them, meaning every fired detector is the endpoint of an odd
   number of chosen edges. That is a minimum-weight perfect matching problem, which
   the blossom algorithm solves (PyMatching uses a fast "sparse blossom" variant).
3. Each edge in the DEM records whether that error flips the logical observable.
   XOR those flags over the chosen edges and you have the prediction.

Matching is near-optimal for *independent* X and Z errors, but it decodes X-type
and Z-type detectors as two separate graphs, so it misses the correlation that a Y
error (= X and Z at once) creates between them. That gap is one place a neural
decoder can win. PyMatching >= 2.3 has an optional *correlated matching* mode that
partly closes it. We report it as a second, stronger baseline.
"""

from __future__ import annotations

import time

import numpy as np
import pymatching
import stim

from neural_qec.circuits import detector_error_model


class MatchingDecoder:
    """Wrap ``pymatching.Matching`` behind the same ``decode`` interface as the neural decoders.

    Args:
        circuit: The noisy circuit. Its DEM sets the graph *and* the edge weights, so
            matching is told the exact noise model. That is an advantage the neural
            decoder does not get (it is trained on a mix of noise strengths).
        correlated: Use PyMatching's correlated matching (two-pass decoding that
            reweights edges using correlations between X and Z errors).
        name: Label used in results and plots. Defaults to "MWPM" or "Correlated MWPM".
            The miscalibrated-noise experiment uses names such as "MWPM (nominal)" to tell
            apart matchers built from different noise models.
    """

    def __init__(self, circuit: stim.Circuit, correlated: bool = False, name: str | None = None):
        self.correlated = correlated
        self.name = name or ("Correlated MWPM" if correlated else "MWPM")
        dem = detector_error_model(circuit)
        self._matching = pymatching.Matching.from_detector_error_model(
            dem, enable_correlations=correlated
        )

    @classmethod
    def from_matching(cls, matching: pymatching.Matching, name: str) -> "MatchingDecoder":
        """Wrap an already-built ``pymatching.Matching`` (plain, not correlated).

        Used for matching graphs whose weights were not computed from a circuit, such as the
        data-calibrated graph from ``calibration.calibrated_matching``.
        """
        obj = cls.__new__(cls)
        obj.correlated = False
        obj.name = name
        obj._matching = matching
        return obj

    def decode(self, detectors: np.ndarray) -> np.ndarray:
        """Predict observable flips for a batch of shots.

        Args:
            detectors: bool/uint8 array of shape ``(shots, num_detectors)``.

        Returns:
            bool array of shape ``(shots, num_observables)``.
        """
        pred = self._matching.decode_batch(
            detectors.astype(np.uint8, copy=False), enable_correlations=self.correlated
        )
        return pred.astype(bool)

    def time_single_shot(self, detectors: np.ndarray, repeats: int = 1) -> float:
        """Average wall-clock seconds to decode one shot at a time (latency, not throughput)."""
        det = detectors.astype(np.uint8, copy=False)
        start = time.perf_counter()
        for _ in range(repeats):
            for row in det:
                self._matching.decode(row, enable_correlations=self.correlated)
        return (time.perf_counter() - start) / (repeats * len(det))
