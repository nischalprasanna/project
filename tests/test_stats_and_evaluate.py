"""Tests for statistics helpers and the shared-shot evaluation loop."""

import math

import numpy as np
import pytest

from neural_qec.circuits import make_memory_circuit
from neural_qec.evaluate import evaluate_decoders, read_results_csv, write_results_csv
from neural_qec.matching import MatchingDecoder
from neural_qec.stats import (
    mcnemar_p_value,
    paired_comparison,
    paired_ratio_interval,
    per_round_error_rate,
    wilson_interval,
)


# ---------- stats ----------

def test_wilson_zero_failures():
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0
    # Closed form for k = 0: z^2 / (n + z^2)
    assert hi == pytest.approx(1.96**2 / (100 + 1.96**2))


def test_wilson_known_value():
    # 10 / 100 at 95%: textbook value [0.0552, 0.1744]
    lo, hi = wilson_interval(10, 100)
    assert lo == pytest.approx(0.0552, abs=1e-3)
    assert hi == pytest.approx(0.1744, abs=1e-3)


def test_wilson_contains_estimate_and_shrinks():
    lo1, hi1 = wilson_interval(50, 1000)
    lo2, hi2 = wilson_interval(500, 10000)
    assert lo1 < 0.05 < hi1 and lo2 < 0.05 < hi2
    assert hi2 - lo2 < hi1 - lo1


@pytest.mark.parametrize("k, n", [(-1, 10), (11, 10), (0, 0)])
def test_wilson_rejects_bad_input(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)


def test_per_round_round_trip():
    e, r = 0.01, 5
    p_shot = (1 - (1 - 2 * e) ** r) / 2
    assert per_round_error_rate(p_shot, r) == pytest.approx(e)
    assert per_round_error_rate(0.0, 3) == 0.0


def test_paired_comparison_counts():
    a = np.array([1, 1, 0, 0, 1], dtype=bool)
    b = np.array([1, 0, 1, 0, 0], dtype=bool)
    out = paired_comparison(a, b)
    assert out["a_only"] == 2 and out["b_only"] == 1
    assert 0 < out["p_value"] <= 1


def test_paired_ratio_interval():
    # A fails on 100 + 30 shots, B on 100 + 10 shots.
    r, lo, hi = paired_ratio_interval(only_a=30, only_b=10, both=100)
    assert r == pytest.approx(130 / 110)
    assert lo < r < hi
    assert lo > 1.0  # 30 vs 10 disagreements is significant
    # Identical decoders: ratio exactly 1 with zero width.
    assert paired_ratio_interval(0, 0, 50) == (1.0, 1.0, 1.0)
    # Symmetric disagreements: the interval straddles 1.
    r, lo, hi = paired_ratio_interval(20, 20, 100)
    assert r == 1.0 and lo < 1.0 < hi


def test_mcnemar_extremes():
    assert mcnemar_p_value(0, 0) == 1.0
    assert mcnemar_p_value(5, 5) == 1.0
    assert mcnemar_p_value(0, 20) < 1e-5


# ---------- evaluate ----------

class NoFlipDecoder:
    """Always predicts 'no logical flip'. Its LER equals the raw flip rate."""

    name = "no-op"

    def decode(self, detectors):
        return np.zeros((len(detectors), 1), dtype=bool)


class CheatDecoder:
    """Not a real decoder: used only to check that evaluation compares to the right labels."""

    name = "always-wrong"

    def decode(self, detectors):
        return np.ones((len(detectors), 1), dtype=bool)


def test_evaluate_respects_max_shots():
    c = make_memory_circuit(3, 0.001)
    res = evaluate_decoders(c, [MatchingDecoder(c)], distance=3, p=0.001, max_shots=12_345, max_errors=10**9, batch_size=5000, seed=1)
    assert res[0].shots == 12_345


def test_evaluate_stops_on_errors():
    c = make_memory_circuit(3, 0.01)
    res = evaluate_decoders(c, [NoFlipDecoder()], distance=3, p=0.01, max_shots=10**7, max_errors=100, batch_size=1000, seed=1)
    assert res[0].errors >= 100
    assert res[0].shots < 10**7


def test_noop_decoder_ler_equals_flip_rate_and_shared_shots():
    c = make_memory_circuit(3, 0.01)
    noop, wrong = NoFlipDecoder(), CheatDecoder()
    res = evaluate_decoders(c, [noop, wrong], distance=3, p=0.01, max_shots=40_000, max_errors=10**9, batch_size=10_000, seed=2)
    r_noop, r_wrong = res
    # Every shot is a failure for exactly one of the two decoders, so the rates add up to 1.
    # That only holds if both decoders were scored on the *same* shots.
    assert r_noop.errors + r_wrong.errors == r_noop.shots
    # Paired counts versus the reference (first decoder, no-op).
    assert r_wrong.vs_ref_only_this == r_wrong.errors
    assert r_wrong.vs_ref_only_ref == r_noop.errors
    assert r_noop.vs_ref_only_this == 0 and r_noop.vs_ref_p_value == 1.0
    assert r_noop.ci_low <= r_noop.ler <= r_noop.ci_high


def test_evaluate_rejects_duplicate_names():
    c = make_memory_circuit(3, 0.01)
    with pytest.raises(ValueError):
        evaluate_decoders(c, [NoFlipDecoder(), NoFlipDecoder()], distance=3, p=0.01, max_shots=10, max_errors=1)


def test_csv_round_trip(tmp_path):
    c = make_memory_circuit(3, 0.01)
    res = evaluate_decoders(c, [MatchingDecoder(c), NoFlipDecoder()], distance=3, p=0.01, max_shots=2000, max_errors=10**9, seed=0)
    path = tmp_path / "out.csv"
    write_results_csv(path, res)
    rows = read_results_csv(path)
    assert [r["decoder"] for r in rows] == ["MWPM", "no-op"]
    assert rows[0]["shots"] == 2000 and math.isclose(rows[0]["ler"], res[0].ler)
