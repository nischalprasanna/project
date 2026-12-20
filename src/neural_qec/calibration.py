"""Recalibrate matching from data: estimate every edge's probability from detection events.

The fair question for a neural decoder trained on device data is not "does it beat
matching that uses an out-of-date noise model?" but "does it beat matching that was
*also* allowed to learn from that data?". This module gives matching that chance with
the standard *p_ij* method (used, for example, in Google's surface- and repetition-code
experiments, where edge weights come from measured detector correlations).

The idea. Suppose detectors ``i`` and ``j`` are both flipped by one error mechanism with
probability ``p_ij``, and each is also flipped by other, independent mechanisms. The
mechanism shared by both detectors makes them fire *together* more often than chance.
Working through the algebra for independent binary flips gives

    p_ij = 1/2 - 1/2 * sqrt(1 - 4 (<x_i x_j> - <x_i><x_j>) / (1 - 2<x_i> - 2<x_j> + 4<x_i x_j>))

where ``<x_i>`` is how often detector ``i`` fires and ``<x_i x_j>`` how often ``i`` and ``j``
fire in the same shot. Both are simple averages over shots, so no knowledge of the
true noise is needed, only detection events (which real hardware gives you).

Edges to the boundary flip only one detector, so they leave no pair signature. For those
we use the fact that a detector fires when an odd number of its mechanisms fire:

    1 - 2<x_i> = prod over every mechanism e touching i of (1 - 2 p_e)

Divide out the pair edges of ``i`` and what is left is ``1 - 2 p_iB`` for the boundary edge.

What we keep from the nominal model is only the *shape* of the matching graph: which
pairs of detectors are connected and which edges flip the logical observable. Both are
fixed by the circuit's layout, not by the error rates. Every edge weight is replaced
by ``log((1 - p) / p)`` with the estimated ``p``.

Limitations (see NOTES.md): the formula assumes every error flips at most two detectors.
Circuit-level noise also has errors that flip three or four (a Y error is an X and a Z).
Their pair correlations are absorbed into the graph edges they decompose into, which is
what matching uses anyway, so the bias is small (checked in ``tests/test_calibration.py``
against matching given the true noise). We only recalibrate plain MWPM, not correlated
matching, which would also need the multi-detector error probabilities.
"""

from __future__ import annotations

import numpy as np
import pymatching
import stim

from neural_qec.circuits import detector_error_model
from neural_qec.matching import MatchingDecoder


def detector_statistics(detectors: np.ndarray, chunk: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(<x_i>, <x_i x_j>)`` estimated from a ``(shots, num_detectors)`` bool array.

    Computed in chunks with a float32 matrix product, so millions of shots fit in memory.
    Each chunk's counts are exact in float32 (they are at most ``chunk`` < 2^24).
    """
    shots, n = detectors.shape
    if shots == 0:
        raise ValueError("need at least one shot")
    s1 = np.zeros(n)
    s2 = np.zeros((n, n))
    for start in range(0, shots, chunk):
        x = detectors[start : start + chunk].astype(np.float32)
        s1 += x.sum(axis=0, dtype=np.float64)
        s2 += (x.T @ x).astype(np.float64)
    return s1 / shots, s2 / shots


def pair_probabilities(mean: np.ndarray, mean2: np.ndarray) -> np.ndarray:
    """The p_ij formula above, for every pair at once. Negative estimates (noise) become 0."""
    xi = mean[:, None]
    xj = mean[None, :]
    numerator = mean2 - xi * xj
    denominator = 1 - 2 * xi - 2 * xj + 4 * mean2
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = 1 - 4 * numerator / denominator
    inside = np.clip(np.nan_to_num(inside, nan=1.0), 0.0, 1.0)
    p = 0.5 - 0.5 * np.sqrt(inside)
    np.fill_diagonal(p, 0.0)
    return p


def calibrated_matching(nominal_dem: stim.DetectorErrorModel, detectors: np.ndarray) -> pymatching.Matching:
    """Build a matching graph with the nominal model's edges but data-estimated weights.

    Args:
        nominal_dem: Any DEM with the right *structure*, for example from the uniform circuit.
            Its probabilities are ignored.
        detectors: Detection events from the device, shape ``(shots, num_detectors)``.

    Returns:
        A ``pymatching.Matching`` whose edge weights come only from ``detectors``.
    """
    nominal = pymatching.Matching.from_detector_error_model(nominal_dem)
    if detectors.shape[1] != nominal.num_detectors:
        raise ValueError(f"expected {nominal.num_detectors} detectors, got {detectors.shape[1]}")
    shots = detectors.shape[0]
    mean, mean2 = detector_statistics(detectors)
    p_pair = pair_probabilities(mean, mean2)

    # An edge that never showed up in the data gets the probability of "less than once in
    # 2N shots", a rule-of-thumb floor that keeps every weight finite.
    floor = 0.5 / shots
    edges = nominal.edges()
    neighbors: dict[int, list[int]] = {}
    for u, v, _ in edges:
        if v is not None:
            neighbors.setdefault(u, []).append(v)
            neighbors.setdefault(v, []).append(u)

    calibrated = pymatching.Matching()
    for u, v, data in edges:
        if v is None:
            # Boundary edge: divide the pair edges of u out of the single-detector rate.
            pair_part = np.prod([1 - 2 * p_pair[u, w] for w in neighbors.get(u, [])])
            q = 0.5 - 0.5 * (1 - 2 * mean[u]) / pair_part
        else:
            q = p_pair[u, v]
        q = float(np.clip(q, floor, 0.5 - 1e-9))
        weight = np.log((1 - q) / q)
        if v is None:
            calibrated.add_boundary_edge(u, fault_ids=data["fault_ids"], weight=weight, error_probability=q)
        else:
            calibrated.add_edge(u, v, fault_ids=data["fault_ids"], weight=weight, error_probability=q)
    calibrated.ensure_num_fault_ids(nominal.num_fault_ids)
    return calibrated


def calibrated_matching_decoder(
    nominal_circuit: stim.Circuit, detectors: np.ndarray, name: str = "MWPM (calibrated)"
) -> MatchingDecoder:
    """Convenience wrapper: :func:`calibrated_matching` packaged as a decoder for ``evaluate_decoders``."""
    return MatchingDecoder.from_matching(calibrated_matching(detector_error_model(nominal_circuit), detectors), name)
