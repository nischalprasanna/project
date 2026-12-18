"""Tests for the PyMatching baseline."""

import numpy as np
import pytest
import stim

from neural_qec.circuits import detector_error_model, make_memory_circuit
from neural_qec.matching import MatchingDecoder
from neural_qec.sampling import sample_shots


def single_fault_syndromes(dem: stim.DetectorErrorModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every error mechanism in the DEM: the detectors it fires, whether it flips the
    observable, and whether Stim had to decompose it into graphlike pieces (a "hyperedge")."""
    dets, obs, decomposed = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        d = np.zeros(dem.num_detectors, dtype=bool)
        o = np.zeros(dem.num_observables, dtype=bool)
        targets = inst.targets_copy()
        for t in targets:
            if t.is_relative_detector_id():
                d[t.val] ^= True
            elif t.is_logical_observable_id():
                o[t.val] ^= True
        dets.append(d)
        obs.append(o)
        decomposed.append(any(t.is_separator() for t in targets))
    return np.array(dets), np.array(obs), np.array(decomposed)


@pytest.mark.parametrize("correlated", [False, True])
def test_no_detection_events_means_no_flip(correlated):
    dec = MatchingDecoder(make_memory_circuit(3, 0.001), correlated=correlated)
    pred = dec.decode(np.zeros((10, 24), dtype=bool))
    assert pred.shape == (10, 1) and not pred.any()


@pytest.mark.parametrize("d", [3, 5])
def test_mwpm_corrects_every_single_fault(d):
    # A distance-d code must correct any single fault (d >= 3). Here we feed the decoder
    # the exact syndrome of each of the circuit's error mechanisms one at a time.
    circuit = make_memory_circuit(d, 0.001)
    det, obs, _ = single_fault_syndromes(detector_error_model(circuit))
    pred = MatchingDecoder(circuit).decode(det)
    np.testing.assert_array_equal(pred, obs)


@pytest.mark.parametrize("d", [3, 5])
def test_correlated_mwpm_single_faults(d):
    # Correlated matching does NOT correct every single fault: at d=3, p=0.1% it gets a
    # handful of rare decomposed ("hyperedge") faults wrong (see NOTES.md). This test pins
    # down that behaviour: all graphlike single faults are corrected, and failures, if any,
    # are only on decomposed faults and are a small minority.
    circuit = make_memory_circuit(d, 0.001)
    det, obs, decomposed = single_fault_syndromes(detector_error_model(circuit))
    pred = MatchingDecoder(circuit, correlated=True).decode(det)
    wrong = np.any(pred != obs, axis=1)
    assert not wrong[~decomposed].any()
    assert wrong.sum() <= 0.05 * len(wrong)


def test_matching_beats_no_decoding():
    circuit = make_memory_circuit(3, 0.005)
    det, obs = sample_shots(circuit, 50_000, seed=3)
    pred = MatchingDecoder(circuit).decode(det)
    ler_matching = np.mean(pred != obs)
    ler_nothing = np.mean(obs)  # "decoder" that always predicts no flip
    assert ler_matching < ler_nothing / 5


def test_single_shot_timing_positive():
    circuit = make_memory_circuit(3, 0.005)
    det, _ = sample_shots(circuit, 50, seed=0)
    assert MatchingDecoder(circuit).time_single_shot(det) > 0
