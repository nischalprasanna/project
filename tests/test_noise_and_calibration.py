"""Tests for the miscalibrated-noise code: device circuits (noise.py) and data-calibrated matching (calibration.py)."""

import numpy as np
import pymatching
import pytest
import stim

from neural_qec.calibration import calibrated_matching, calibrated_matching_decoder, pair_probabilities
from neural_qec.circuits import detector_error_model, make_memory_circuit
from neural_qec.evaluate import evaluate_decoders
from neural_qec.matching import MatchingDecoder
from neural_qec.noise import DeviceNoise, device_circuit, sample_device
from neural_qec.sampling import sample_shots


def dem_probabilities(dem: stim.DetectorErrorModel) -> dict[str, float]:
    """Map each error mechanism (by its targets) to its probability, so two DEMs can be compared."""
    out = {}
    for inst in dem.flattened():
        if inst.type == "error":
            key = " ".join(str(t) for t in inst.targets_copy())
            out[key] = out.get(key, 0.0) + inst.args_copy()[0]
    return out


@pytest.mark.parametrize("distance", [3, 5])
def test_sample_device_mean_one_and_reproducible(distance):
    a = sample_device(distance, 0.5, seed=1)
    b = sample_device(distance, 0.5, seed=1)
    c = sample_device(distance, 0.5, seed=2)
    m = np.array(list(a.multipliers.values()))
    assert len(m) == distance**2 + (distance**2 - 1)  # data + measure qubits
    assert np.isclose(m.mean(), 1.0)
    assert m.std() > 0.2
    assert a == b
    assert a.multipliers != c.multipliers


@pytest.mark.parametrize("distance", [3, 5])
def test_uniform_device_matches_uniform_circuit(distance):
    """With every multiplier equal to 1, the device circuit must have exactly the uniform DEM."""
    device = sample_device(distance, 0.0, seed=1)
    assert set(device.multipliers.values()) == {1.0}
    uniform = dem_probabilities(detector_error_model(make_memory_circuit(distance, 0.004)))
    dev = dem_probabilities(detector_error_model(device_circuit(distance, 0.004, device)))
    assert uniform.keys() == dev.keys()
    for k in uniform:
        assert dev[k] == pytest.approx(uniform[k], rel=1e-9)


def test_device_circuit_keeps_detectors_and_scales_noise():
    d, p = 3, 0.002
    device = sample_device(d, 0.5, seed=1)
    circuit = device_circuit(d, p, device)
    uniform = make_memory_circuit(d, p)
    assert circuit.num_detectors == uniform.num_detectors
    assert circuit.num_observables == uniform.num_observables
    assert circuit.get_detector_coordinates() == uniform.get_detector_coordinates()
    # Every single-qubit noise channel is p times that qubit's multiplier.
    m = device.multipliers
    checked = 0
    for inst in circuit:
        if inst.name in ("X_ERROR", "DEPOLARIZE1"):
            (q,) = [t.value for t in inst.targets_copy()] if len(inst.targets_copy()) == 1 else [None]
            if q is not None:
                assert inst.gate_args_copy()[0] == pytest.approx(p * m[q])
                checked += 1
    assert checked > 10
    assert dem_probabilities(detector_error_model(circuit)) != dem_probabilities(detector_error_model(uniform))


def test_device_circuit_rejects_unknown_noise():
    c = stim.Circuit("R 0\nM(0.1) 0\nDETECTOR rec[-1]")
    device = DeviceNoise({0: 1.0}, 0.0, 0)
    import neural_qec.noise as noise

    original = noise.make_memory_circuit
    noise.make_memory_circuit = lambda *a, **k: c
    try:
        with pytest.raises(ValueError):
            device_circuit(3, 0.1, device)
    finally:
        noise.make_memory_circuit = original


def test_pair_probabilities_formula():
    """Two detectors sharing one mechanism (prob 0.05), each with its own extra flips (0.1, 0.2)."""
    rng = np.random.default_rng(0)
    n = 400_000
    shared = rng.random(n) < 0.05
    x0 = shared ^ (rng.random(n) < 0.1)
    x1 = shared ^ (rng.random(n) < 0.2)
    x = np.stack([x0, x1], axis=1)
    mean = x.mean(axis=0)
    mean2 = (x[:, :, None] & x[:, None, :]).mean(axis=0)
    p = pair_probabilities(mean, mean2)
    assert p[0, 1] == pytest.approx(0.05, rel=0.05)
    assert p[0, 0] == 0.0


def test_calibration_recovers_repetition_code_weights():
    """For a graphlike noise model the p_ij estimates should match the true edge probabilities."""
    c = stim.Circuit.generated(
        "repetition_code:memory", distance=5, rounds=5,
        before_round_data_depolarization=0.02, before_measure_flip_probability=0.02,
    )
    dem = c.detector_error_model(decompose_errors=True)
    det, _ = sample_shots(c, 500_000, seed=1)
    cal = calibrated_matching(dem, det)
    true = pymatching.Matching.from_detector_error_model(dem)
    for u, v, data in true.edges():
        est = (cal.get_boundary_edge_data(u) if v is None else cal.get_edge_data(u, v))["error_probability"]
        assert est == pytest.approx(data["error_probability"], rel=0.08)


def test_calibrated_matching_close_to_true_model_on_uniform_noise():
    """On uniform noise, data-calibrated MWPM should be about as good as MWPM given the exact model."""
    circuit = make_memory_circuit(3, 0.005)
    cal_det, _ = sample_shots(circuit, 500_000, seed=11)
    decoders = [MatchingDecoder(circuit), calibrated_matching_decoder(circuit, cal_det)]
    res = evaluate_decoders(circuit, decoders, distance=3, p=0.005, max_shots=300_000, max_errors=10**9, seed=12)
    assert 0.93 < res[1].errors / res[0].errors < 1.03


def test_calibrated_matching_fixes_miscalibration():
    """On a very uneven device, recalibrated MWPM must beat MWPM that assumes uniform noise."""
    d, p = 3, 0.005
    device = sample_device(d, 1.0, seed=3)
    true = device_circuit(d, p, device)
    nominal = make_memory_circuit(d, p)
    cal_det, _ = sample_shots(true, 500_000, seed=21)
    decoders = [MatchingDecoder(nominal, name="nominal"), calibrated_matching_decoder(nominal, cal_det)]
    res = evaluate_decoders(true, decoders, distance=d, p=p, max_shots=300_000, max_errors=10**9, seed=22)
    assert res[1].errors < 0.85 * res[0].errors
    assert res[1].vs_ref_p_value < 1e-6


def test_pairwise_counts_consistent():
    circuit = make_memory_circuit(3, 0.01)
    decoders = [MatchingDecoder(circuit), MatchingDecoder(circuit, correlated=True)]
    pairs = {}
    res = evaluate_decoders(circuit, decoders, distance=3, p=0.01, max_shots=50_000, max_errors=10**9,
                            seed=3, pairs=pairs)
    assert pairs[("Correlated MWPM", "MWPM")] == (res[1].vs_ref_only_this, res[1].vs_ref_only_ref)
    a, b = pairs[("MWPM", "Correlated MWPM")]
    assert (b, a) == pairs[("Correlated MWPM", "MWPM")]
    assert res[0].errors - a == res[1].errors - b  # both failed on the same shots
