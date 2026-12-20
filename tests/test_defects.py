"""Tests for the fluctuating-defect mixture and the defect-aware oracle decoder (defects.py)."""

import numpy as np
import pytest

from neural_qec.calibration import calibrated_matching_decoder
from neural_qec.circuits import make_memory_circuit
from neural_qec.defects import NO_DEFECT, DefectAwareMatching, DefectMixture
from neural_qec.evaluate import evaluate_decoders
from neural_qec.matching import MatchingDecoder
from neural_qec.sampling import ShotStream, sample_shots


def test_mixture_structure():
    mix = DefectMixture(3, 0.003, prob=0.5, strength=10)
    assert len(mix.circuits) == 1 + 17
    assert sum(mix.probabilities.values()) == pytest.approx(1.0)
    assert mix.probabilities[NO_DEFECT] == pytest.approx(0.5)
    uniform = make_memory_circuit(3, 0.003)
    for c in mix.circuits.values():
        assert c.num_detectors == uniform.num_detectors
        assert c.get_detector_coordinates() == uniform.get_detector_coordinates()
    assert all(m == pytest.approx(1 + 0.5 * 9 / 17) for m in mix.average_multipliers().values())


def test_mixture_sampling_frequencies_and_reproducibility():
    mix = DefectMixture(3, 0.003, prob=0.5, strength=10)
    a = mix.compile_detector_sampler(seed=5)
    det, obs = a.sample(100_000)
    keys = a.last_keys
    assert det.shape == (100_000, 24) and obs.shape == (100_000, 1)
    assert np.mean(keys == NO_DEFECT) == pytest.approx(0.5, abs=0.01)
    counts = np.array([np.sum(keys == q) for q in mix.circuits if q != NO_DEFECT])
    assert counts.min() > 0.8 * 50_000 / 17
    # Defect shots are noisier.
    assert det[keys != NO_DEFECT].mean() > 1.3 * det[keys == NO_DEFECT].mean()
    b = mix.compile_detector_sampler(seed=5)
    det_b, _ = b.sample(100_000)
    assert np.array_equal(det, det_b)


def test_mixture_works_with_existing_samplers():
    mix = DefectMixture(3, 0.005, prob=0.5, strength=10)
    det, obs = sample_shots(mix, 1000, seed=1)
    assert det.shape == (1000, 24)
    stream = ShotStream({0.005: mix}, seed=2)
    det, obs, p = stream.next_batch(256)
    assert det.shape == (256, 24) and p == 0.005


def test_oracle_equals_plain_matching_without_defects():
    """With prob = 0 every shot is uniform, so the oracle must decode exactly like MWPM."""
    mix = DefectMixture(3, 0.005, prob=0.0, strength=10)
    sampler = mix.compile_detector_sampler(seed=3)
    det, _ = sampler.sample(20_000)
    oracle = DefectAwareMatching(mix)
    plain = MatchingDecoder(make_memory_circuit(3, 0.005))
    assert np.array_equal(oracle.decode(det), plain.decode(det))


def test_oracle_refuses_foreign_batches():
    mix = DefectMixture(3, 0.005, prob=0.5, strength=10)
    oracle = DefectAwareMatching(mix)
    with pytest.raises(RuntimeError):
        oracle.decode(np.zeros((5, 24), dtype=bool))


def test_knowing_the_defect_helps_and_calibration_does_not_replace_it():
    """The oracle should beat both the nominal and the recalibrated matcher on defect noise.

    At d = 3 the gain is small (about 4% over recalibrated matching at p = 0.5%, see NOTES.md),
    so the test only asserts that it is real (paired test), not that it is large.
    """
    d, p = 3, 0.005
    mix = DefectMixture(d, p, prob=0.5, strength=10)
    nominal = make_memory_circuit(d, p)
    cal_det, _ = sample_shots(mix, 500_000, seed=31)
    decoders = [MatchingDecoder(nominal, name="nominal"), calibrated_matching_decoder(nominal, cal_det),
                DefectAwareMatching(mix)]
    res = evaluate_decoders(mix, decoders, distance=d, p=p, max_shots=300_000, max_errors=10**9, seed=32,
                            reference="MWPM (knows defect)")
    by_name = {r.decoder: r for r in res}
    for other in ("nominal", "MWPM (calibrated)"):
        r = by_name[other]
        assert r.vs_ref_only_this > r.vs_ref_only_ref  # the other decoder fails alone more often
        assert r.vs_ref_p_value < 1e-3
