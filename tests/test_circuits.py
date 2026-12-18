"""Tests for the Stim circuit construction and sampling."""

import numpy as np
import pytest

from neural_qec.circuits import detector_error_model, make_memory_circuit
from neural_qec.sampling import ShotStream, sample_shots


@pytest.mark.parametrize("d, expected", [(3, 24), (5, 120)])
def test_detector_count(d, expected):
    # Z memory with rounds = d: (d^2-1)/2 Z detectors in the first and last slice,
    # (d^2-1) detectors in each of the d-1 middle slices.
    c = make_memory_circuit(d, 0.001)
    half = (d * d - 1) // 2
    assert c.num_detectors == expected == 2 * half + (d - 1) * 2 * half
    assert c.num_observables == 1


@pytest.mark.parametrize("d", [3, 5])
def test_noiseless_circuit_has_no_detection_events(d):
    det, obs = sample_shots(make_memory_circuit(d, 0.0), 2000, seed=0)
    assert not det.any()
    assert not obs.any()


@pytest.mark.parametrize("d", [3, 5, 7])
def test_code_distance_matches(d):
    # The smallest set of graphlike errors that flips the logical observable without
    # firing any detector has exactly d elements. That is the definition of distance.
    dem = detector_error_model(make_memory_circuit(d, 0.001))
    assert len(dem.shortest_graphlike_error()) == d


def test_custom_rounds():
    c = make_memory_circuit(3, 0.001, rounds=5)
    assert c.num_detectors == 4 + 8 * 4 + 4


@pytest.mark.parametrize("bad", [dict(distance=2, p=0.01), dict(distance=4, p=0.01), dict(distance=3, p=0.6), dict(distance=3, p=-0.1)])
def test_invalid_arguments(bad):
    with pytest.raises(ValueError):
        make_memory_circuit(**bad)


def test_sampling_shapes_and_seed():
    c = make_memory_circuit(3, 0.01)
    det1, obs1 = sample_shots(c, 500, seed=7)
    det2, obs2 = sample_shots(c, 500, seed=7)
    det3, _ = sample_shots(c, 500, seed=8)
    assert det1.shape == (500, 24) and obs1.shape == (500, 1)
    assert det1.dtype == bool and obs1.dtype == bool
    np.testing.assert_array_equal(det1, det2)
    np.testing.assert_array_equal(obs1, obs2)
    assert not np.array_equal(det1, det3)


def test_more_noise_more_detection_events():
    low = sample_shots(make_memory_circuit(3, 0.001), 20_000, seed=1)[0].mean()
    high = sample_shots(make_memory_circuit(3, 0.01), 20_000, seed=1)[0].mean()
    assert high > 3 * low


def test_shot_stream_mixes_ps():
    circuits = {p: make_memory_circuit(3, p) for p in (0.001, 0.01)}
    stream = ShotStream(circuits, seed=0)
    seen = {stream.next_batch(10)[2] for _ in range(50)}
    assert seen == {0.001, 0.01}
    det, obs, _ = stream.next_batch(32)
    assert det.shape == (32, 24) and obs.shape == (32, 1)
